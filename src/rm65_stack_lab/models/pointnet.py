"""Lightweight PointNet encoder for flattened point-cloud modalities."""

from __future__ import annotations

import torch
import torch.nn as nn


class PointNetEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        *,
        output_dim: int,
        hidden_dim: int = 192,
        point_dim: int | None = None,
    ):
        super().__init__()
        if point_dim is None:
            if input_dim % 4 == 0:
                point_dim = 4
            elif input_dim % 3 == 0:
                point_dim = 3
            else:
                raise ValueError(f"Cannot infer point dimension from flattened size {input_dim}.")
        if input_dim % point_dim != 0:
            raise ValueError(f"Input dim {input_dim} is not divisible by point_dim {point_dim}.")
        self.input_dim = int(input_dim)
        self.point_dim = int(point_dim)
        self.num_points = int(input_dim // point_dim)
        self.point_mlp = nn.Sequential(
            nn.Linear(self.point_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.output = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape[:-1]
        points = x.reshape(-1, self.num_points, self.point_dim)
        features = self.point_mlp(points)
        pooled = features.max(dim=1).values
        encoded = self.output(pooled)
        return encoded.reshape(*original_shape, encoded.shape[-1])
