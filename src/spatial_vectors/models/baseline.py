"""Matched non-graph tabular masked autoencoder baseline on `hex` features only."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from spatial_vectors.models.hetero_gnn import (
    hypersphere_uniformity_loss,
    scaled_cosine_error,
    vicreg_variance_covariance_loss,
)


class TabularHexAutoencoder(nn.Module):
    """Non-graph baseline: embeds each H3 hex strictly from its own local feature vector."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        embed_dim: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dim),
        )

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return F.normalize(self.encoder(x), p=2, dim=-1)

    def forward_loss(
        self,
        x: torch.Tensor,
        is_core: torch.Tensor,
        feature_drop_rate: float = 0.25,
        cosine_gamma: float = 2.0,
        vicreg_var_weight: float = 0.35,
        vicreg_cov_weight: float = 0.15,
        uniformity_weight: float = 0.20,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Feature-level denoising dropout (standard tabular self-supervision)
        keep = (torch.rand_like(x) >= feature_drop_rate).float()
        x_noisy = x * keep
        z = F.normalize(self.encoder(x_noisy), p=2, dim=-1)
        recon = self.decoder(z)

        loss_recon = scaled_cosine_error(recon, x, gamma=cosine_gamma)
        z_core = z[is_core] if is_core.any() else z
        loss_vicreg = vicreg_variance_covariance_loss(
            z_core,
            var_weight=vicreg_var_weight,
            cov_weight=vicreg_cov_weight,
        )
        loss_unif = uniformity_weight * hypersphere_uniformity_loss(z_core)
        total = loss_recon + loss_vicreg + loss_unif
        return total, {
            "total": float(total.detach().cpu()),
            "recon": float(loss_recon.detach().cpu()),
            "vicreg": float(loss_vicreg.detach().cpu()),
            "unif": float(loss_unif.detach().cpu()),
        }
