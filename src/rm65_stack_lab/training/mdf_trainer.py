"""Training utilities for MDF-lite."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, random_split

from rm65_stack_lab.models.mdf_lite import MDFLite
from rm65_stack_lab.training.mdf_dataset import MDFWindowDataset, build_synthetic_dataset


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _jsonable_stats(stats: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, list[float]]]:
    return {
        modality: {
            "mean": values["mean"].tolist(),
            "std": values["std"].tolist(),
        }
        for modality, values in stats.items()
    }


def _load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _build_dataloaders(
    dataset: MDFWindowDataset,
    *,
    batch_size: int,
    val_split: float,
    num_workers: int,
    seed: int,
) -> tuple[DataLoader, DataLoader]:
    val_split = float(min(max(val_split, 0.0), 0.9))
    val_len = int(len(dataset) * val_split)
    train_len = len(dataset) - val_len
    generator = torch.Generator().manual_seed(seed)
    if val_len == 0:
        train_set = dataset
        val_set = dataset
    else:
        train_set, val_set = random_split(dataset, [train_len, val_len], generator=generator)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return train_loader, val_loader


def _compute_losses(
    model: MDFLite,
    batch: dict[str, torch.Tensor],
    diffusion_steps: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    clean_tokens = model.encode_batch(batch)
    bsz, steps, modalities, _ = clean_tokens.shape
    step_ids = torch.randint(
        low=0,
        high=diffusion_steps + 1,
        size=(bsz, steps, modalities),
        device=clean_tokens.device,
    )
    noised_tokens, noise = model.q_sample(clean_tokens, step_ids)
    pred_noise = model.forward_tokens(noised_tokens, step_ids)
    clean_hat = model.predict_clean(noised_tokens, step_ids, pred_noise)
    recon = model.decode_tokens(clean_hat)

    noise_mask = model.token_mask(step_ids)
    latent_mse = torch.mean((pred_noise - noise) ** 2, dim=-1)
    latent_loss = (latent_mse * noise_mask).sum() / noise_mask.sum().clamp(min=1.0)

    recon_losses = []
    modality_losses: dict[str, float] = {}
    for name in model.modalities:
        rec = recon[name]
        target = batch[name]
        loss = F.mse_loss(rec, target)
        recon_losses.append(loss)
        modality_losses[f"recon_{name}"] = float(loss.detach().item())
    recon_loss = torch.stack(recon_losses).mean() if recon_losses else torch.tensor(0.0, device=clean_tokens.device)
    return latent_loss, recon_loss, modality_losses


def _run_epoch(
    *,
    model: MDFLite,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    diffusion_steps: int,
    latent_weight: float,
    reconstruction_weight: float,
    grad_clip_norm: float,
    log_interval: int,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    totals: dict[str, float] = {}
    steps_seen = 0

    for batch_idx, batch in enumerate(loader, start=1):
        batch = {name: tensor.to(device, non_blocking=True) for name, tensor in batch.items()}
        with torch.set_grad_enabled(is_train):
            latent_loss, recon_loss, modality_losses = _compute_losses(model, batch, diffusion_steps)
            total_loss = latent_weight * latent_loss + reconstruction_weight * recon_loss
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                if grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

        metrics = {
            "loss": float(total_loss.detach().item()),
            "latent_loss": float(latent_loss.detach().item()),
            "recon_loss": float(recon_loss.detach().item()),
            **modality_losses,
        }
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value
        steps_seen += 1

        if log_interval > 0 and batch_idx % log_interval == 0:
            prefix = "train" if is_train else "val"
            print(
                f"[{prefix}] step={batch_idx:04d} "
                f"loss={metrics['loss']:.4f} latent={metrics['latent_loss']:.4f} recon={metrics['recon_loss']:.4f}"
            )

    if steps_seen == 0:
        return {"loss": math.nan}
    return {key: value / steps_seen for key, value in totals.items()}


def train_from_args(args) -> int:
    repo_root = Path(__file__).resolve().parents[3]
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = repo_root / config_path
    cfg = _load_config(config_path)

    data_dir = Path(args.dataset_dir)
    if not data_dir.is_absolute():
        data_dir = repo_root / data_dir

    if args.synthetic_demo:
        print(f"[INFO] Writing synthetic MDF dataset to {data_dir}")
        build_synthetic_dataset(
            data_dir,
            num_episodes=args.synthetic_episodes,
            episode_length=args.synthetic_length,
            seed=int(cfg["training"].get("seed", 7)),
        )

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    _set_seed(int(cfg["training"].get("seed", 7)))
    dataset = MDFWindowDataset(
        data_dir=data_dir,
        modalities=list(cfg["dataset"]["include_modalities"]),
        history_steps=int(cfg["dataset"]["history_steps"]),
        prediction_horizon=int(cfg["dataset"]["prediction_horizon"]),
        episode_glob=str(cfg["dataset"].get("episode_glob", "episode_*")),
        allow_npz_episodes=bool(cfg["dataset"].get("allow_npz_episodes", True)),
        rng_seed=int(cfg["training"].get("seed", 7)),
    )
    # The real diffusion collector records many aligned arrays. MDFWindowDataset is responsible
    # for turning those raw files into the modality tensors used here. In particular,
    # The active config can be fully semantic (robot state + RGB embeddings + aligned
    # point-cloud crops) with no structured box-state channel at all. Legacy
    # datasets/checkpoints may still use ``target_box_observation`` or
    # ``estimated_box_observation``.

    batch_size = int(args.batch_size or cfg["training"]["batch_size"])
    epochs = int(args.epochs or cfg["training"]["epochs"])
    train_loader, val_loader = _build_dataloaders(
        dataset,
        batch_size=batch_size,
        val_split=float(cfg["training"].get("val_split", 0.1)),
        num_workers=int(cfg["training"].get("num_workers", 0)),
        seed=int(cfg["training"].get("seed", 7)),
    )

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = MDFLite.from_dims(
        modality_dims=dataset.modality_dims,
        window_steps=dataset.window_steps,
        diffusion_steps=int(cfg["training"]["diffusion_steps"]),
        model_dim=int(cfg["model"]["model_dim"]),
        encoder_hidden_dim=int(cfg["model"]["encoder_hidden_dim"]),
        decoder_hidden_dim=int(cfg["model"]["decoder_hidden_dim"]),
        num_layers=int(cfg["model"]["num_layers"]),
        num_heads=int(cfg["model"]["num_heads"]),
        dropout=float(cfg["model"]["dropout"]),
    ).to(device)

    optimizer_name = str(cfg["training"].get("optimizer", "adamw")).lower()
    if optimizer_name != "adamw":
        raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Only adamw is implemented.")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"].get("weight_decay", 0.0)),
    )

    output_dir = Path(args.output_dir or cfg["training"].get("save_dir", "checkpoints/mdf"))
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "norm_stats.json", "w", encoding="utf-8") as handle:
        json.dump(_jsonable_stats(dataset.stats), handle, indent=2)
    with open(output_dir / "resolved_config.json", "w", encoding="utf-8") as handle:
        json.dump(cfg, handle, indent=2)

    print(f"[INFO] Device              : {device}")
    print(f"[INFO] Dataset root        : {data_dir}")
    print(f"[INFO] Windows             : {len(dataset)}")
    print(f"[INFO] Modalities          : {dataset.modalities}")
    print(f"[INFO] Window steps        : {dataset.window_steps}")
    print(f"[INFO] Modality dims       : {dataset.modality_dims}")
    print(f"[INFO] Output dir          : {output_dir}")
    if "target_box_observation" in dataset.modality_dims:
        print(
            "[INFO] target_box_observation = "
            "[target_box_pose_est_world, target_box_est_confidence]"
        )
    if "estimated_box_observation" in dataset.modality_dims:
        print(
            "[INFO] estimated_box_observation = "
            "[primary_box_pose_est_world, primary_box_est_confidence, "
            "target_box_pose_est_world, target_box_est_confidence]"
        )


    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    latent_weight = float(cfg["model"].get("latent_loss_weight", 1.0))
    recon_weight = float(cfg["model"].get("reconstruction_loss_weight", 1.0))
    grad_clip_norm = float(cfg["training"].get("gradient_clip_norm", 1.0))
    log_interval = int(cfg["training"].get("log_interval", 20))
    diffusion_steps = int(cfg["training"]["diffusion_steps"])

    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            diffusion_steps=diffusion_steps,
            latent_weight=latent_weight,
            reconstruction_weight=recon_weight,
            grad_clip_norm=grad_clip_norm,
            log_interval=log_interval,
        )
        val_metrics = _run_epoch(
            model=model,
            loader=val_loader,
            optimizer=None,
            device=device,
            diffusion_steps=diffusion_steps,
            latent_weight=latent_weight,
            reconstruction_weight=recon_weight,
            grad_clip_norm=grad_clip_norm,
            log_interval=0,
        )
        entry = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(entry)
        print(
            f"[epoch {epoch:03d}] "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"train_latent={train_metrics['latent_loss']:.4f} "
            f"val_latent={val_metrics['latent_loss']:.4f}"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg,
            "dataset_modalities": dataset.modalities,
            "dataset_modality_dims": dataset.modality_dims,
            "dataset_window_steps": dataset.window_steps,
            "norm_stats": _jsonable_stats(dataset.stats),
        }
        torch.save(checkpoint, output_dir / "last.pt")
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(checkpoint, output_dir / "best.pt")

    with open(output_dir / "history.json", "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    print(f"[INFO] Training finished. Best val loss: {best_val_loss:.4f}")
    return 0
