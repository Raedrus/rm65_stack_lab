"""Lightweight multimodal diffusion model for aligned trajectory windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn

from rm65_stack_lab.models.pointnet import PointNetEncoder


def _linear_beta_schedule(num_steps: int, beta_start: float = 1e-4, beta_end: float = 2e-2) -> torch.Tensor:
    if num_steps <= 0:
        return torch.zeros(1, dtype=torch.float32)
    betas = torch.linspace(beta_start, beta_end, num_steps, dtype=torch.float32)
    return torch.cat([torch.zeros(1, dtype=torch.float32), betas], dim=0)


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass(slots=True)
class MDFLiteConfig:
    modality_dims: dict[str, int]
    window_steps: int
    diffusion_steps: int
    model_dim: int = 192
    encoder_hidden_dim: int = 192
    decoder_hidden_dim: int = 192
    num_layers: int = 4
    num_heads: int = 6
    dropout: float = 0.1


class MDFLite(nn.Module):
    """Token-level multimodal diffusion over time x modality windows."""

    def __init__(self, cfg: MDFLiteConfig):
        super().__init__()
        self.cfg = cfg
        self.modalities = list(cfg.modality_dims.keys())
        self.modality_to_idx = {name: idx for idx, name in enumerate(self.modalities)}
        self.num_modalities = len(self.modalities)
        self.window_steps = cfg.window_steps
        self.diffusion_steps = cfg.diffusion_steps
        self.model_dim = cfg.model_dim

        self.encoders = nn.ModuleDict(
            {
                name: (
                    PointNetEncoder(
                        dim,
                        output_dim=cfg.model_dim,
                        hidden_dim=cfg.encoder_hidden_dim,
                    )
                    if name == "partial_depth_or_point_cloud"
                    else MLP(dim, cfg.encoder_hidden_dim, cfg.model_dim)
                )
                for name, dim in cfg.modality_dims.items()
            }
        )
        self.decoders = nn.ModuleDict(
            {
                name: MLP(cfg.model_dim, cfg.decoder_hidden_dim, dim)
                for name, dim in cfg.modality_dims.items()
            }
        )

        self.modality_embedding = nn.Embedding(self.num_modalities, cfg.model_dim)
        self.time_embedding = nn.Embedding(cfg.window_steps, cfg.model_dim)
        self.diffusion_embedding = nn.Embedding(cfg.diffusion_steps + 1, cfg.model_dim)
        self.input_norm = nn.LayerNorm(cfg.model_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.model_dim,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.model_dim * 4,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=cfg.num_layers)
        self.output_norm = nn.LayerNorm(cfg.model_dim)
        self.eps_head = nn.Linear(cfg.model_dim, cfg.model_dim)

        betas = _linear_beta_schedule(cfg.diffusion_steps)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        alpha_bars[0] = 1.0
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        self.register_buffer("sqrt_one_minus_alpha_bars", torch.sqrt(1.0 - alpha_bars))

        token_mod_ids = torch.arange(self.num_modalities).view(1, 1, self.num_modalities).expand(1, cfg.window_steps, -1)
        token_time_ids = torch.arange(cfg.window_steps).view(1, cfg.window_steps, 1).expand(1, -1, self.num_modalities)
        self.register_buffer("token_mod_ids", token_mod_ids)
        self.register_buffer("token_time_ids", token_time_ids)

    def encode_batch(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode each modality into a clean token grid [B, T, M, D]."""
        encoded = [self.encoders[name](batch[name]) for name in self.modalities]
        return torch.stack(encoded, dim=2)

    def q_sample(
        self,
        clean_tokens: torch.Tensor,
        diffusion_steps: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(clean_tokens)
        sqrt_ab = self.sqrt_alpha_bars[diffusion_steps].unsqueeze(-1)
        sqrt_omb = self.sqrt_one_minus_alpha_bars[diffusion_steps].unsqueeze(-1)
        noised = sqrt_ab * clean_tokens + sqrt_omb * noise
        return noised, noise

    def predict_clean(
        self,
        noised_tokens: torch.Tensor,
        diffusion_steps: torch.Tensor,
        pred_noise: torch.Tensor,
    ) -> torch.Tensor:
        sqrt_ab = self.sqrt_alpha_bars[diffusion_steps].unsqueeze(-1)
        sqrt_omb = self.sqrt_one_minus_alpha_bars[diffusion_steps].unsqueeze(-1)
        safe_sqrt_ab = torch.clamp(sqrt_ab, min=1e-6)
        return (noised_tokens - sqrt_omb * pred_noise) / safe_sqrt_ab

    def forward_tokens(self, noised_tokens: torch.Tensor, diffusion_steps: torch.Tensor) -> torch.Tensor:
        bsz, steps, mods, dim = noised_tokens.shape
        del dim
        
        x = noised_tokens
        x = x + self.modality_embedding(self.token_mod_ids.expand(bsz, -1, -1))
        x = x + self.time_embedding(self.token_time_ids.expand(bsz, -1, -1))
        x = x + self.diffusion_embedding(diffusion_steps)
        x = self.input_norm(x)
        
        # Flatten[Batch, Time, Modalities, Dim] -> [Batch, Time * Modalities, Dim]
        flat = x.reshape(bsz, steps * mods, self.model_dim)
        
        # --- DIFFUSION FORCING TIME-CAUSAL MASK ---
        # We ensure that tokens at timestep T can only attend to tokens at timestep <= T.
        # Within the same timestep T, all modalities can attend to each other.
        # In PyTorch, a True value in the mask means "DO NOT ATTEND".
        indices = torch.arange(steps * mods, device=x.device)
        step_indices = indices // mods
        
        # Mask out future: if token j's step > token i's step, i cannot attend to j.
        causal_mask = step_indices.unsqueeze(0) > step_indices.unsqueeze(1)
        
        # Pass the flattened sequence and the causal mask through the Transformer
        hidden = self.transformer(flat, mask=causal_mask)
        
        hidden = self.output_norm(hidden)
        eps = self.eps_head(hidden).reshape(bsz, steps, mods, self.model_dim)
        return eps

    def decode_tokens(self, clean_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs: dict[str, torch.Tensor] = {}
        for mod_idx, name in enumerate(self.modalities):
            outputs[name] = self.decoders[name](clean_tokens[:, :, mod_idx, :])
        return outputs

    def token_mask(self, diffusion_steps: torch.Tensor) -> torch.Tensor:
        return (diffusion_steps > 0).float()

    @classmethod
    def from_dims(
        cls,
        modality_dims: dict[str, int],
        window_steps: int,
        diffusion_steps: int,
        *,
        model_dim: int,
        encoder_hidden_dim: int,
        decoder_hidden_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
    ) -> "MDFLite":
        cfg = MDFLiteConfig(
            modality_dims=modality_dims,
            window_steps=window_steps,
            diffusion_steps=diffusion_steps,
            model_dim=model_dim,
            encoder_hidden_dim=encoder_hidden_dim,
            decoder_hidden_dim=decoder_hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
        return cls(cfg)

    def modality_names(self) -> Iterable[str]:
        return self.modalities
