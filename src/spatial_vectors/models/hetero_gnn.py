"""3-layer Hybrid HeteroGNN with GraphMAE masked reconstruction and uniformity regularization."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATv2Conv, HeteroConv, SAGEConv


def scaled_cosine_error(pred: torch.Tensor, target: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    """GraphMAE scaled cosine reconstruction error: mean((1 - cos(pred, target))^gamma)."""
    pred_n = F.normalize(pred, p=2, dim=-1)
    target_n = F.normalize(target, p=2, dim=-1)
    return ((1.0 - (pred_n * target_n).sum(dim=-1)).clamp(min=0.0)).pow(gamma).mean()


def vicreg_variance_covariance_loss(
    z: torch.Tensor,
    var_weight: float = 1.0,
    cov_weight: float = 0.5,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Encourage non-collapsed, decorrelated embedding dimensions (VICReg var + cov terms)."""
    n, d = z.shape
    if n < 4:
        return z.new_tensor(0.0)
    z_centered = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_centered.var(dim=0, unbiased=False) + eps)
    # Target std ~ 1/sqrt(d) for L2-normalized vectors on unit hypersphere
    target_std = 1.0 / (d**0.5)
    var_loss = F.relu(target_std - std).mean()

    cov = (z_centered.T @ z_centered) / max(n - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag.pow(2).sum()) / d
    return var_weight * var_loss + cov_weight * cov_loss


def hypersphere_uniformity_loss(
    z_norm: torch.Tensor,
    sample_size: int = 512,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Wang & Isola (2020) uniformity loss on the unit hypersphere via random minibatch sampling."""
    n = z_norm.shape[0]
    if n < 8:
        return z_norm.new_tensor(0.0)
    if n > sample_size:
        idx = torch.randperm(n, device=z_norm.device)[:sample_size]
        sub = z_norm[idx]
    else:
        sub = z_norm
    sq_pdist = torch.cdist(sub, sub, p=2).pow(2)
    mask = ~torch.eye(sub.shape[0], dtype=torch.bool, device=z_norm.device)
    return torch.log(torch.exp(-temperature * sq_pdist[mask]).mean() + 1e-8)


def _build_hetero_conv(
    edge_types: list[tuple[str, str, str]],
    hidden_dim: int,
    dropout: float,
    hex_edge_dim: int = 5,
    heads: int = 4,
) -> HeteroConv:
    """Create a HeteroConv using edge-aware GATv2 on hex-hex edges and SAGE on entity relations."""
    convs: dict[tuple[str, str, str], nn.Module] = {}
    for et in edge_types:
        if et == ("hex", "adjacent", "hex"):
            convs[et] = GATv2Conv(
                in_channels=(hidden_dim, hidden_dim),
                out_channels=hidden_dim // heads,
                heads=heads,
                edge_dim=hex_edge_dim,
                add_self_loops=False,
                dropout=dropout,
            )
        else:
            convs[et] = SAGEConv(
                in_channels=(hidden_dim, hidden_dim),
                out_channels=hidden_dim,
                aggr="mean",
            )
    return HeteroConv(convs, aggr="sum")


class SpatialHeteroGraphMAE(nn.Module):
    """3-layer Hybrid HeteroGNN trained via GraphMAE + uniformity/VICReg regularization.

    Uses Jumping Knowledge concatenation across hops [0, 1, 2, 3] so `hex` embeddings
    preserve both local land-use/built-form composition and multi-hop heterogeneous context.
    """

    def __init__(
        self,
        in_dims: dict[str, int],
        edge_types: list[tuple[str, str, str]],
        hidden_dim: int = 128,
        embed_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.15,
        hex_edge_dim: int = 5,
    ) -> None:
        super().__init__()
        self.node_types = list(in_dims.keys())
        self.edge_types = list(edge_types)
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.dropout = dropout

        # Per-type input projections and learnable encoder mask tokens
        self.in_proj = nn.ModuleDict()
        self.in_norm = nn.ModuleDict()
        self.enc_mask_tokens = nn.ParameterDict()
        for nt, dim in in_dims.items():
            self.in_proj[nt] = nn.Linear(dim, hidden_dim)
            self.in_norm[nt] = nn.LayerNorm(hidden_dim)
            self.enc_mask_tokens[nt] = nn.Parameter(torch.zeros(1, dim))
            nn.init.normal_(self.enc_mask_tokens[nt], std=0.02)

        # 3-layer HeteroConv encoder with per-layer LayerNorms & residual connections
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                _build_hetero_conv(
                    edge_types=self.edge_types,
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                    hex_edge_dim=hex_edge_dim,
                )
            )
            self.norms.append(nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in self.node_types}))

        # Multi-scale Jumping Knowledge projection for `hex` embeddings (hops 0..num_layers)
        jk_dim = hidden_dim * (num_layers + 1)
        self.hex_embed_head = nn.Sequential(
            nn.Linear(jk_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

        # GraphMAE re-mask decoder: projects embedding back to hidden_dim + 1-hop HeteroConv
        self.dec_in_proj = nn.Linear(embed_dim, hidden_dim)
        self.dec_mask_token = nn.Parameter(torch.zeros(1, hidden_dim))
        nn.init.normal_(self.dec_mask_token, std=0.02)
        self.dec_conv = _build_hetero_conv(
            edge_types=self.edge_types,
            hidden_dim=hidden_dim,
            dropout=0.0,
            hex_edge_dim=hex_edge_dim,
        )
        self.dec_out_hex = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dims["hex"]),
        )

        # Auxiliary multi-hop context decoder from unmasked `hex` embedding (predicts 1-hop mean hex features)
        self.ctx_head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dims["hex"]),
        )

        # Lightweight entity reconstruction heads so entity representations stay grounded
        self.entity_dec_heads = nn.ModuleDict(
            {
                nt: nn.Linear(hidden_dim, dim)
                for nt, dim in in_dims.items()
                if nt != "hex"
            }
        )

    def _active_edges(
        self, data: HeteroData
    ) -> tuple[dict[tuple[str, str, str], torch.Tensor], dict[tuple[str, str, str], torch.Tensor]]:
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor] = {}
        edge_attr_dict: dict[tuple[str, str, str], torch.Tensor] = {}
        for et in self.edge_types:
            if et not in data.edge_types:
                continue
            ei = data[et].edge_index
            if ei.numel() == 0:
                continue
            edge_index_dict[et] = ei
            if et == ("hex", "adjacent", "hex") and "edge_attr" in data[et]:
                edge_attr_dict[et] = data[et].edge_attr
        return edge_index_dict, edge_attr_dict

    def _encode_dict(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        edge_attr_dict: dict[tuple[str, str, str], torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h_dict: dict[str, torch.Tensor] = {}
        for nt in self.node_types:
            h = self.in_proj[nt](x_dict[nt])
            h = F.gelu(self.in_norm[nt](h))
            h_dict[nt] = h

        hex_hops = [h_dict["hex"]]
        for layer_idx in range(self.num_layers):
            conv = self.convs[layer_idx]
            norm_dict = self.norms[layer_idx]
            out_dict = conv(h_dict, edge_index_dict, edge_attr_dict=edge_attr_dict)
            next_h: dict[str, torch.Tensor] = {}
            for nt in self.node_types:
                if nt in out_dict:
                    updated = h_dict[nt] + F.dropout(out_dict[nt], p=self.dropout, training=self.training)
                else:
                    updated = h_dict[nt]
                next_h[nt] = F.gelu(norm_dict[nt](updated))
            h_dict = next_h
            hex_hops.append(h_dict["hex"])

        hex_jk = torch.cat(hex_hops, dim=-1)
        z_hex_raw = self.hex_embed_head(hex_jk)
        z_hex = F.normalize(z_hex_raw, p=2, dim=-1)
        return z_hex, h_dict

    @torch.no_grad()
    def encode(self, data: HeteroData) -> torch.Tensor:
        """Compute L2-normalized 64-dim embeddings for all `hex` nodes without masking."""
        self.eval()
        x_dict = {nt: data[nt].x for nt in self.node_types}
        edge_index_dict, edge_attr_dict = self._active_edges(data)
        z_hex, _ = self._encode_dict(x_dict, edge_index_dict, edge_attr_dict)
        return z_hex

    def forward_loss(
        self,
        data: HeteroData,
        hex_neighbor_target: torch.Tensor,
        mask_rate: float = 0.45,
        cosine_gamma: float = 2.0,
        vicreg_var_weight: float = 0.35,
        vicreg_cov_weight: float = 0.15,
        uniformity_weight: float = 0.20,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Run one GraphMAE + context + uniformity self-supervised training step."""
        device = data["hex"].x.device
        edge_index_dict, edge_attr_dict = self._active_edges(data)

        # 1. Sample random masks for `hex` and entity nodes
        x_masked: dict[str, torch.Tensor] = {}
        masks: dict[str, torch.Tensor] = {}
        for nt in self.node_types:
            x = data[nt].x
            n = x.shape[0]
            if n == 0:
                x_masked[nt] = x
                masks[nt] = torch.zeros(0, dtype=torch.bool, device=device)
                continue
            rate = mask_rate if nt == "hex" else mask_rate * 0.5
            mask = torch.rand(n, device=device) < rate
            if not mask.any() and n > 0:
                mask[0] = True
            masks[nt] = mask
            xm = x.clone()
            xm[mask] = self.enc_mask_tokens[nt].expand(int(mask.sum()), -1)
            x_masked[nt] = xm

        # 2. Encode masked heterogeneous graph
        z_hex, h_dict = self._encode_dict(x_masked, edge_index_dict, edge_attr_dict)

        # 3. GraphMAE re-masking decoder on `hex` nodes
        dec_h_dict = dict(h_dict)
        dec_hex_in = self.dec_in_proj(z_hex)
        hex_mask = masks["hex"]
        dec_hex_in = dec_hex_in.clone()
        dec_hex_in[hex_mask] = self.dec_mask_token.expand(int(hex_mask.sum()), -1)
        dec_h_dict["hex"] = dec_hex_in

        dec_out = self.dec_conv(dec_h_dict, edge_index_dict, edge_attr_dict=edge_attr_dict)
        pred_hex = self.dec_out_hex(dec_out["hex"])
        loss_mae_hex = scaled_cosine_error(
            pred_hex[hex_mask], data["hex"].x[hex_mask], gamma=cosine_gamma
        )

        # 4. Auxiliary entity feature reconstruction (keeps entity messages informative)
        ent_losses = []
        for nt in self.node_types:
            if nt == "hex" or data[nt].num_nodes == 0 or not masks[nt].any():
                continue
            pred_ent = self.entity_dec_heads[nt](h_dict[nt][masks[nt]])
            ent_losses.append(scaled_cosine_error(pred_ent, data[nt].x[masks[nt]], gamma=cosine_gamma))
        loss_mae_ent = torch.stack(ent_losses).mean() if ent_losses else loss_mae_hex.new_tensor(0.0)

        # 5. Unmasked context fidelity on non-masked hexes (ensures z_hex retains neighborhood profile)
        unmasked = ~hex_mask
        if unmasked.any():
            pred_ctx = self.ctx_head(z_hex[unmasked])
            loss_ctx = scaled_cosine_error(pred_ctx, hex_neighbor_target[unmasked], gamma=cosine_gamma)
        else:
            loss_ctx = loss_mae_hex.new_tensor(0.0)

        # 6. Regularize embedding geometry on core hexes to avoid collapse / clumping
        core_mask = data["hex"].is_core
        z_core = z_hex[core_mask] if core_mask.any() else z_hex
        loss_vicreg = vicreg_variance_covariance_loss(
            z_core,
            var_weight=vicreg_var_weight,
            cov_weight=vicreg_cov_weight,
        )
        loss_unif = uniformity_weight * hypersphere_uniformity_loss(z_core)

        total_loss = (
            loss_mae_hex
            + 0.25 * loss_mae_ent
            + 0.35 * loss_ctx
            + loss_vicreg
            + loss_unif
        )
        metrics = {
            "total": float(total_loss.detach().cpu()),
            "mae_hex": float(loss_mae_hex.detach().cpu()),
            "mae_ent": float(loss_mae_ent.detach().cpu()),
            "ctx": float(loss_ctx.detach().cpu()),
            "vicreg": float(loss_vicreg.detach().cpu()),
            "unif": float(loss_unif.detach().cpu()),
        }
        return total_loss, metrics
