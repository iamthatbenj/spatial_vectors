"""Modality-gated Multi-Scale Hetero-GraphMAE for integrating coarse & orthogonal spatial data."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv

from spatial_vectors.models.hetero_gnn import (
    _build_hetero_conv,
    hypersphere_uniformity_loss,
    scaled_cosine_error,
    vicreg_variance_covariance_loss,
)

CensusMode = Literal["none", "hierarchical", "naive_flat"]

OSM_NODE_TYPES: tuple[str, ...] = ("hex", "transit", "road", "water", "poi")


class MultiScaleGatedHeteroGraphMAE(nn.Module):
    """Multi-scale, modality-gated Hetero-GraphMAE.

    Separates OSM built-environment message passing from orthogonal modalities (`terrain`,
    coarse `census` tracts, and optional `null_control`), fusing them per-hex via a learned
    attention gate with NO hand-coded weights in the similarity math.

    Supports two Census integration modes to benchmark multi-scale handling:
      - `hierarchical`: coarse `tract` parent nodes with independent tract-level masking
        and `tract <-> tract` -> `tract -> hex` message passing (prevents local copy leakage).
      - `naive_flat`: pastes area-weighted tract features directly onto every `hex` node
        (ablation baseline demonstrating coarse-scale spatial-proxy shortcutting).
    """

    def __init__(
        self,
        in_dims: dict[str, int],
        osm_edge_types: list[tuple[str, str, str]],
        terrain_dim: int = 0,
        census_dim: int = 0,
        null_dim: int = 0,
        use_terrain: bool = True,
        census_mode: CensusMode = "hierarchical",
        use_null_control: bool = False,
        hidden_dim: int = 128,
        embed_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.15,
        hex_edge_dim: int = 5,
    ) -> None:
        super().__init__()
        self.osm_node_types = [nt for nt in OSM_NODE_TYPES if nt in in_dims]
        self.osm_edge_types = [
            et for et in osm_edge_types if et[0] in self.osm_node_types and et[2] in self.osm_node_types
        ]
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_terrain = use_terrain and terrain_dim > 0
        self.census_mode: CensusMode = census_mode if census_dim > 0 else "none"
        self.use_null_control = use_null_control and null_dim > 0

        self.modalities: list[str] = ["osm"]
        if self.use_terrain:
            self.modalities.append("terrain")
        if self.census_mode != "none":
            self.modalities.append("census")
        if self.use_null_control:
            self.modalities.append("null_control")

        # 1. OSM built-environment 3-hop HeteroGNN stream (identical backbone to SpatialHeteroGraphMAE)
        self.in_proj = nn.ModuleDict()
        self.in_norm = nn.ModuleDict()
        self.enc_mask_tokens = nn.ParameterDict()
        for nt in self.osm_node_types:
            dim = in_dims[nt]
            self.in_proj[nt] = nn.Linear(dim, hidden_dim)
            self.in_norm[nt] = nn.LayerNorm(hidden_dim)
            self.enc_mask_tokens[nt] = nn.Parameter(torch.zeros(1, dim))
            nn.init.normal_(self.enc_mask_tokens[nt], std=0.02)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                _build_hetero_conv(
                    edge_types=self.osm_edge_types,
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                    hex_edge_dim=hex_edge_dim,
                )
            )
            self.norms.append(nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in self.osm_node_types}))

        self.osm_jk_proj = nn.Sequential(
            nn.Linear(hidden_dim * (num_layers + 1), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.osm_stream_norm = nn.LayerNorm(hidden_dim)

        # 2. Orthogonal Physical Terrain stream (1-hop spatial context over hex DEM features)
        if self.use_terrain:
            self.terrain_mask_token = nn.Parameter(torch.zeros(1, terrain_dim))
            nn.init.normal_(self.terrain_mask_token, std=0.02)
            self.terrain_in = nn.Sequential(
                nn.Linear(terrain_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.terrain_conv = SAGEConv((hidden_dim, hidden_dim), hidden_dim, aggr="mean")
            self.terrain_norm = nn.LayerNorm(hidden_dim)
            self.terrain_dec_from_z = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, terrain_dim),
            )

        # 3. Multi-scale Census stream (`hierarchical` tract parent nodes OR `naive_flat` per-hex)
        if self.census_mode == "hierarchical":
            self.tract_mask_token = nn.Parameter(torch.zeros(1, census_dim))
            nn.init.normal_(self.tract_mask_token, std=0.02)
            self.tract_in = nn.Sequential(
                nn.Linear(census_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.tract_self_conv = SAGEConv((hidden_dim, hidden_dim), hidden_dim, aggr="mean")
            self.tract_self_norm = nn.LayerNorm(hidden_dim)
            # Downward projection from coarse `tract` nodes to `hex` nodes
            self.tract_to_hex = SAGEConv((hidden_dim, hidden_dim), hidden_dim, aggr="mean")
            self.census_norm = nn.LayerNorm(hidden_dim)
            self.tract_dec_head = nn.Linear(hidden_dim, census_dim)
            self.census_dec_from_z = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, census_dim),
            )
        elif self.census_mode == "naive_flat":
            self.census_flat_mask_token = nn.Parameter(torch.zeros(1, census_dim))
            nn.init.normal_(self.census_flat_mask_token, std=0.02)
            self.census_flat_in = nn.Sequential(
                nn.Linear(census_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.census_flat_conv = SAGEConv((hidden_dim, hidden_dim), hidden_dim, aggr="mean")
            self.census_norm = nn.LayerNorm(hidden_dim)
            self.census_dec_from_z = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, census_dim),
            )

        # 4. Optional Spatially-Smooth Random Null Control stream (negative control)
        if self.use_null_control:
            self.null_mask_token = nn.Parameter(torch.zeros(1, null_dim))
            nn.init.normal_(self.null_mask_token, std=0.02)
            self.null_in = nn.Sequential(
                nn.Linear(null_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.null_conv = SAGEConv((hidden_dim, hidden_dim), hidden_dim, aggr="mean")
            self.null_norm = nn.LayerNorm(hidden_dim)
            # Deliberately NO forced reconstruction weight on null_control so gate reflects
            # whether it actually helps predict real geography (OSM + real modalities).

        # 5. Learned per-hex Modality Attention Gate (no hardcoded similarity weights)
        n_mod = len(self.modalities)
        if n_mod > 1:
            self.gate_net = nn.Sequential(
                nn.Linear(hidden_dim * n_mod, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, n_mod),
            )

        self.embed_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

        # 6. GraphMAE re-mask decoder for OSM `hex` features + entity & context decoders
        self.dec_in_proj = nn.Linear(embed_dim, hidden_dim)
        self.dec_mask_token = nn.Parameter(torch.zeros(1, hidden_dim))
        nn.init.normal_(self.dec_mask_token, std=0.02)
        self.dec_conv = _build_hetero_conv(
            edge_types=self.osm_edge_types,
            hidden_dim=hidden_dim,
            dropout=0.0,
            hex_edge_dim=hex_edge_dim,
        )
        self.dec_out_hex = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dims["hex"]),
        )
        self.ctx_head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dims["hex"]),
        )
        self.entity_dec_heads = nn.ModuleDict(
            {nt: nn.Linear(hidden_dim, in_dims[nt]) for nt in self.osm_node_types if nt != "hex"}
        )

    def _active_osm_edges(
        self, data: HeteroData
    ) -> tuple[dict[tuple[str, str, str], torch.Tensor], dict[tuple[str, str, str], torch.Tensor]]:
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor] = {}
        edge_attr_dict: dict[tuple[str, str, str], torch.Tensor] = {}
        for et in self.osm_edge_types:
            if et not in data.edge_types:
                continue
            ei = data[et].edge_index
            if ei.numel() == 0:
                continue
            edge_index_dict[et] = ei
            if et == ("hex", "adjacent", "hex") and "edge_attr" in data[et]:
                edge_attr_dict[et] = data[et].edge_attr
        return edge_index_dict, edge_attr_dict

    def _encode_all(
        self,
        data: HeteroData,
        x_osm_dict: dict[str, torch.Tensor],
        x_terrain: torch.Tensor | None = None,
        x_tract: torch.Tensor | None = None,
        x_census_flat: torch.Tensor | None = None,
        x_null: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor | None]:
        edge_index_dict, edge_attr_dict = self._active_osm_edges(data)
        hex_adj = data["hex", "adjacent", "hex"].edge_index

        # Stream A: OSM 3-hop HeteroGNN
        h_dict: dict[str, torch.Tensor] = {}
        for nt in self.osm_node_types:
            h_dict[nt] = F.gelu(self.in_norm[nt](self.in_proj[nt](x_osm_dict[nt])))

        hex_hops = [h_dict["hex"]]
        for layer_idx in range(self.num_layers):
            out_dict = self.convs[layer_idx](h_dict, edge_index_dict, edge_attr_dict=edge_attr_dict)
            next_h: dict[str, torch.Tensor] = {}
            for nt in self.osm_node_types:
                if nt in out_dict:
                    updated = h_dict[nt] + F.dropout(out_dict[nt], p=self.dropout, training=self.training)
                else:
                    updated = h_dict[nt]
                next_h[nt] = F.gelu(self.norms[layer_idx][nt](updated))
            h_dict = next_h
            hex_hops.append(h_dict["hex"])

        h_osm = self.osm_stream_norm(self.osm_jk_proj(torch.cat(hex_hops, dim=-1)))
        streams: list[torch.Tensor] = [h_osm]

        # Stream B: Physical Terrain
        if self.use_terrain:
            xt = x_terrain if x_terrain is not None else data["hex"].x_terrain
            ht0 = self.terrain_in(xt)
            ht1 = self.terrain_conv((ht0, ht0), hex_adj)
            h_terr = self.terrain_norm(ht0 + F.dropout(ht1, p=self.dropout, training=self.training))
            streams.append(h_terr)

        # Stream C: Multi-scale Census (Hierarchical Tract Parent Nodes vs. Naive Flat)
        h_tract_out: torch.Tensor | None = None
        if self.census_mode == "hierarchical":
            xtr = x_tract if x_tract is not None else data["tract"].x
            htr0 = self.tract_in(xtr)
            tr_adj = data["tract", "adjacent_tract", "tract"].edge_index
            if tr_adj.numel() > 0:
                htr1 = self.tract_self_conv((htr0, htr0), tr_adj)
                h_tract_out = F.gelu(
                    self.tract_self_norm(htr0 + F.dropout(htr1, p=self.dropout, training=self.training))
                )
            else:
                h_tract_out = htr0

            tr_to_hex_ei = data["tract", "contains", "hex"].edge_index
            # Project coarse tract representations down to each hex via ~5% halo membership
            hex_zeros = torch.zeros_like(h_osm)
            h_c = self.tract_to_hex((h_tract_out, hex_zeros), tr_to_hex_ei)
            h_census = self.census_norm(F.gelu(h_c))
            streams.append(h_census)
        elif self.census_mode == "naive_flat":
            xcf = x_census_flat if x_census_flat is not None else data["hex"].x_census_flat
            hc0 = self.census_flat_in(xcf)
            hc1 = self.census_flat_conv((hc0, hc0), hex_adj)
            h_census = self.census_norm(hc0 + F.dropout(hc1, p=self.dropout, training=self.training))
            streams.append(h_census)

        # Stream D: Optional Spatially-Smooth Random Null Control
        if self.use_null_control:
            xn = x_null if x_null is not None else data["hex"].x_null_smooth
            hn0 = self.null_in(xn)
            hn1 = self.null_conv((hn0, hn0), hex_adj)
            h_null = self.null_norm(hn0 + F.dropout(hn1, p=self.dropout, training=self.training))
            streams.append(h_null)

        # Learned per-hex Modality Gate fusion
        if len(streams) == 1:
            h_fused = streams[0]
            gates = torch.ones((h_osm.shape[0], 1), dtype=h_osm.dtype, device=h_osm.device)
        else:
            stacked = torch.stack(streams, dim=1)  # [N_hex, M, hidden_dim]
            gate_logits = self.gate_net(torch.cat(streams, dim=-1))  # [N_hex, M]
            gates = F.softmax(gate_logits, dim=-1)
            h_fused = (stacked * gates.unsqueeze(-1)).sum(dim=1)

        z_hex = F.normalize(self.embed_head(h_fused), p=2, dim=-1)
        return z_hex, gates, h_dict, h_tract_out

    @torch.no_grad()
    def encode_with_gates(self, data: HeteroData) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute L2-normalized 64-dim hex embeddings and learned per-hex modality weights."""
        self.eval()
        x_osm_dict = {nt: data[nt].x for nt in self.osm_node_types}
        z_hex, gates, _, _ = self._encode_all(data, x_osm_dict)
        return z_hex, gates

    @torch.no_grad()
    def encode(self, data: HeteroData) -> torch.Tensor:
        z_hex, _ = self.encode_with_gates(data)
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
        """Run one multi-scale GraphMAE training step with independent coarse-tract masking."""
        device = data["hex"].x.device
        edge_index_dict, edge_attr_dict = self._active_osm_edges(data)

        # 1. Mask OSM nodes
        x_osm_masked: dict[str, torch.Tensor] = {}
        masks: dict[str, torch.Tensor] = {}
        for nt in self.osm_node_types:
            x = data[nt].x
            n = x.shape[0]
            if n == 0:
                x_osm_masked[nt] = x
                masks[nt] = torch.zeros(0, dtype=torch.bool, device=device)
                continue
            rate = mask_rate if nt == "hex" else mask_rate * 0.5
            mask = torch.rand(n, device=device) < rate
            if not mask.any() and n > 0:
                mask[0] = True
            masks[nt] = mask
            xm = x.clone()
            xm[mask] = self.enc_mask_tokens[nt].expand(int(mask.sum()), -1)
            x_osm_masked[nt] = xm

        # 2. Mask Terrain independently (different random mask than OSM so cross-modal prediction helps!)
        x_terr_masked = None
        terr_mask = None
        if self.use_terrain:
            xt = data["hex"].x_terrain
            terr_mask = torch.rand(xt.shape[0], device=device) < mask_rate
            if not terr_mask.any():
                terr_mask[0] = True
            x_terr_masked = xt.clone()
            x_terr_masked[terr_mask] = self.terrain_mask_token.expand(int(terr_mask.sum()), -1)

        # 3. Mask Census (INDEPENDENT TRACT-LEVEL MASKING in hierarchical mode!)
        x_tract_masked = None
        tract_mask = None
        x_census_flat_masked = None
        census_flat_mask = None
        if self.census_mode == "hierarchical":
            xtr = data["tract"].x
            tract_mask = torch.rand(xtr.shape[0], device=device) < mask_rate
            if not tract_mask.any():
                tract_mask[0] = True
            x_tract_masked = xtr.clone()
            x_tract_masked[tract_mask] = self.tract_mask_token.expand(int(tract_mask.sum()), -1)
        elif self.census_mode == "naive_flat":
            xcf = data["hex"].x_census_flat
            census_flat_mask = torch.rand(xcf.shape[0], device=device) < mask_rate
            if not census_flat_mask.any():
                census_flat_mask[0] = True
            x_census_flat_masked = xcf.clone()
            x_census_flat_masked[census_flat_mask] = self.census_flat_mask_token.expand(
                int(census_flat_mask.sum()), -1
            )

        # 4. Mask Null Control if enabled
        x_null_masked = None
        if self.use_null_control:
            xn = data["hex"].x_null_smooth
            n_mask = torch.rand(xn.shape[0], device=device) < mask_rate
            if not n_mask.any():
                n_mask[0] = True
            x_null_masked = xn.clone()
            x_null_masked[n_mask] = self.null_mask_token.expand(int(n_mask.sum()), -1)

        # 5. Encode multi-modal graph
        z_hex, gates, h_dict, h_tract_out = self._encode_all(
            data,
            x_osm_dict=x_osm_masked,
            x_terrain=x_terr_masked,
            x_tract=x_tract_masked,
            x_census_flat=x_census_flat_masked,
            x_null=x_null_masked,
        )

        # 6. GraphMAE re-mask decoder on OSM `hex` features
        dec_h_dict = dict(h_dict)
        dec_hex_in = self.dec_in_proj(z_hex).clone()
        hex_mask = masks["hex"]
        dec_hex_in[hex_mask] = self.dec_mask_token.expand(int(hex_mask.sum()), -1)
        dec_h_dict["hex"] = dec_hex_in

        dec_out = self.dec_conv(dec_h_dict, edge_index_dict, edge_attr_dict=edge_attr_dict)
        pred_hex = self.dec_out_hex(dec_out["hex"])
        loss_mae_osm = scaled_cosine_error(pred_hex[hex_mask], data["hex"].x[hex_mask], gamma=cosine_gamma)

        # Entity reconstruction
        ent_losses = []
        for nt in self.osm_node_types:
            if nt == "hex" or data[nt].num_nodes == 0 or not masks[nt].any():
                continue
            pred_ent = self.entity_dec_heads[nt](h_dict[nt][masks[nt]])
            ent_losses.append(scaled_cosine_error(pred_ent, data[nt].x[masks[nt]], gamma=cosine_gamma))
        loss_mae_ent = torch.stack(ent_losses).mean() if ent_losses else loss_mae_osm.new_tensor(0.0)

        # Unmasked OSM neighbor context fidelity
        unmasked = ~hex_mask
        if unmasked.any():
            pred_ctx = self.ctx_head(z_hex[unmasked])
            loss_ctx = scaled_cosine_error(pred_ctx, hex_neighbor_target[unmasked], gamma=cosine_gamma)
        else:
            loss_ctx = loss_mae_osm.new_tensor(0.0)

        # Auxiliary orthogonal modality fidelity (lightweight so OSM remains the spatial anchor,
        # while allowing genuine terrain / demographic signal into z_hex without hand-tuned weights)
        loss_terr = loss_mae_osm.new_tensor(0.0)
        if self.use_terrain and terr_mask is not None:
            pred_terr = self.terrain_dec_from_z(z_hex[terr_mask])
            loss_terr = scaled_cosine_error(pred_terr, data["hex"].x_terrain[terr_mask], gamma=cosine_gamma)

        loss_census = loss_mae_osm.new_tensor(0.0)
        if self.census_mode == "hierarchical" and tract_mask is not None and h_tract_out is not None:
            pred_tr = self.tract_dec_head(h_tract_out[tract_mask])
            loss_tr_node = scaled_cosine_error(pred_tr, data["tract"].x[tract_mask], gamma=cosine_gamma)
            # Also reconstruct hex's area-weighted census from z_hex on hexes belonging to masked tracts
            hex_in_masked_tr = tract_mask[data["hex"].primary_tract_idx.clamp(min=0)]
            if hex_in_masked_tr.any():
                pred_hc = self.census_dec_from_z(z_hex[hex_in_masked_tr])
                loss_hc = scaled_cosine_error(
                    pred_hc, data["hex"].x_census_flat[hex_in_masked_tr], gamma=cosine_gamma
                )
            else:
                loss_hc = loss_mae_osm.new_tensor(0.0)
            loss_census = 0.5 * loss_tr_node + 0.5 * loss_hc
        elif self.census_mode == "naive_flat" and census_flat_mask is not None:
            pred_hc = self.census_dec_from_z(z_hex[census_flat_mask])
            loss_census = scaled_cosine_error(
                pred_hc, data["hex"].x_census_flat[census_flat_mask], gamma=cosine_gamma
            )

        # Geometry regularizers on core hexes
        core_mask = data["hex"].is_core
        z_core = z_hex[core_mask] if core_mask.any() else z_hex
        loss_vicreg = vicreg_variance_covariance_loss(
            z_core,
            var_weight=vicreg_var_weight,
            cov_weight=vicreg_cov_weight,
        )
        loss_unif = uniformity_weight * hypersphere_uniformity_loss(z_core)

        total_loss = (
            loss_mae_osm
            + 0.25 * loss_mae_ent
            + 0.35 * loss_ctx
            + 0.20 * loss_terr
            + 0.20 * loss_census
            + loss_vicreg
            + loss_unif
        )

        mean_gates = gates[core_mask].mean(dim=0).detach().cpu().tolist() if core_mask.any() else gates.mean(dim=0).detach().cpu().tolist()
        metrics: dict[str, float] = {
            "total": float(total_loss.detach().cpu()),
            "mae_osm": float(loss_mae_osm.detach().cpu()),
            "ctx": float(loss_ctx.detach().cpu()),
            "terr": float(loss_terr.detach().cpu()),
            "census": float(loss_census.detach().cpu()),
            "vicreg": float(loss_vicreg.detach().cpu()),
            "unif": float(loss_unif.detach().cpu()),
        }
        for idx_m, m_name in enumerate(self.modalities):
            metrics[f"gate_{m_name}"] = float(mean_gates[idx_m])
        return total_loss, metrics
