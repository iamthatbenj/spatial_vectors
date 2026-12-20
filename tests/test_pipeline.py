"""Unit tests for H3 halo geometry, Hetero-GraphMAE forward/loss, and tabular baseline."""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import HeteroData

from spatial_vectors.config import StudyAreaConfig
from spatial_vectors.data.grid import build_h3_adjacency_pairs, build_h3_grid
from spatial_vectors.models.baseline import TabularHexAutoencoder
from spatial_vectors.models.hetero_gnn import SpatialHeteroGraphMAE
from spatial_vectors.models.multimodal_gnn import MultiScaleGatedHeteroGraphMAE
from spatial_vectors.train import _compute_hex_neighbor_target


def test_h3_grid_and_halo_geometry() -> None:
    tiny = StudyAreaConfig(
        min_lon=-77.06,
        max_lon=-77.01,
        min_lat=38.88,
        max_lat=38.92,
        h3_res=8,
        outer_halo_rings=3,
        cell_halo_fraction=0.05,
    )
    grid, halo = build_h3_grid(tiny)
    assert len(grid) == len(halo)
    assert grid["is_core"].sum() > 0
    assert (~grid["is_core"]).sum() > 0

    # Verify ~5% radial scaling yields ~(1.05^2 = 1.1025) area expansion
    grid_m = grid.to_crs(tiny.metric_crs)
    ratios = halo.geometry.area.values / grid_m.geometry.area.values
    assert np.allclose(ratios, 1.05**2, rtol=1e-3)

    # Verify every core cell has all 6 H3 neighbors present in the grid (intact 3-hop halo)
    adj = build_h3_adjacency_pairs(grid)
    deg = adj.groupby("src_idx").size()
    core_ids = grid.loc[grid["is_core"], "node_idx"].values
    for cid in core_ids:
        assert int(deg[cid]) == 6


def _make_synthetic_hetero_graph() -> HeteroData:
    torch.manual_seed(0)
    data = HeteroData()
    n_hex = 32
    data["hex"].x = torch.randn(n_hex, 20)
    data["hex"].is_core = torch.tensor([i < 20 for i in range(n_hex)], dtype=torch.bool)
    data["hex"].num_nodes = n_hex

    data["transit"].x = torch.randn(6, 6)
    data["transit"].num_nodes = 6
    data["road"].x = torch.randn(10, 10)
    data["road"].num_nodes = 10
    data["water"].x = torch.randn(5, 7)
    data["water"].num_nodes = 5
    data["poi"].x = torch.randn(8, 13)
    data["poi"].num_nodes = 8

    # Ring adjacency on hexes
    src = torch.arange(n_hex)
    dst = (src + 1) % n_hex
    h_u = torch.cat([src, dst])
    h_v = torch.cat([dst, src])
    data["hex", "adjacent", "hex"].edge_index = torch.stack([h_u, h_v], dim=0)
    data["hex", "adjacent", "hex"].edge_attr = torch.rand(h_u.numel(), 5)

    # Entity <-> hex links
    data["transit", "in_hex", "hex"].edge_index = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 3, 6, 9, 12, 15]])
    data["hex", "has_transit", "transit"].edge_index = torch.tensor([[0, 3, 6, 9, 12, 15], [0, 1, 2, 3, 4, 5]])
    data["transit", "rail_link", "transit"].edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])

    data["road", "crosses", "hex"].edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 4, 5, 7]])
    data["hex", "has_road", "road"].edge_index = torch.tensor([[1, 2, 4, 5, 7], [0, 1, 2, 3, 4]])
    data["road", "connects", "road"].edge_index = torch.tensor([[0, 1], [1, 0]])

    data["water", "borders", "hex"].edge_index = torch.tensor([[0, 1, 2], [2, 3, 8]])
    data["hex", "has_water", "water"].edge_index = torch.tensor([[2, 3, 8], [0, 1, 2]])
    data["water", "flows_to", "water"].edge_index = torch.tensor([[0, 1], [1, 0]])

    data["poi", "located_in", "hex"].edge_index = torch.tensor([[0, 1, 2, 3], [0, 1, 5, 10]])
    data["hex", "has_poi", "poi"].edge_index = torch.tensor([[0, 1, 5, 10], [0, 1, 2, 3]])
    return data


def test_hetero_graphmae_forward_and_encode() -> None:
    data = _make_synthetic_hetero_graph()
    in_dims = {nt: int(data[nt].x.shape[1]) for nt in data.node_types}
    edge_types = list(data.edge_types)
    model = SpatialHeteroGraphMAE(
        in_dims=in_dims,
        edge_types=edge_types,
        hidden_dim=32,
        embed_dim=16,
        num_layers=3,
        dropout=0.1,
        hex_edge_dim=5,
    )
    nbr_target = _compute_hex_neighbor_target(data)
    loss, metrics = model.forward_loss(data, hex_neighbor_target=nbr_target)
    assert torch.isfinite(loss)
    assert metrics["mae_hex"] >= 0.0
    loss.backward()

    z = model.encode(data)
    assert z.shape == (data["hex"].num_nodes, 16)
    norms = torch.norm(z, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_tabular_baseline_forward_and_encode() -> None:
    data = _make_synthetic_hetero_graph()
    model = TabularHexAutoencoder(in_dim=20, hidden_dim=32, embed_dim=16)
    loss, _ = model.forward_loss(data["hex"].x, data["hex"].is_core)
    assert torch.isfinite(loss)
    loss.backward()
    z = model.encode(data["hex"].x)
    assert z.shape == (data["hex"].num_nodes, 16)


def test_multiscale_gated_hetero_gnn_modes() -> None:
    data = _make_synthetic_hetero_graph()
    n_hex = data["hex"].num_nodes
    data["hex"].x_terrain = torch.randn(n_hex, 8)
    data["hex"].x_census_flat = torch.randn(n_hex, 14)
    data["hex"].x_null_smooth = torch.randn(n_hex, 6)
    data["hex"].primary_tract_idx = torch.arange(n_hex) % 4
    data["tract"].x = torch.randn(4, 14)
    data["tract"].num_nodes = 4
    tr_src = torch.arange(n_hex) % 4
    hx_dst = torch.arange(n_hex)
    data["tract", "contains", "hex"].edge_index = torch.stack([tr_src, hx_dst], dim=0)
    data["hex", "in_tract", "tract"].edge_index = torch.stack([hx_dst, tr_src], dim=0)
    data["tract", "adjacent_tract", "tract"].edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])

    in_dims = {nt: int(data[nt].x.shape[1]) for nt in data.node_types if nt != "tract"}
    osm_edge_types = [et for et in data.edge_types if et[0] != "tract" and et[2] != "tract"]
    nbr_target = _compute_hex_neighbor_target(data)

    for census_mode, use_null in [("hierarchical", False), ("naive_flat", False), ("hierarchical", True)]:
        model = MultiScaleGatedHeteroGraphMAE(
            in_dims=in_dims,
            osm_edge_types=osm_edge_types,
            terrain_dim=8,
            census_dim=14,
            null_dim=6,
            use_terrain=True,
            census_mode=census_mode,
            use_null_control=use_null,
            hidden_dim=32,
            embed_dim=16,
            num_layers=3,
        )
        loss, _metrics = model.forward_loss(data, hex_neighbor_target=nbr_target)
        assert torch.isfinite(loss)
        loss.backward()
        z, gates = model.encode_with_gates(data)
        assert z.shape == (n_hex, 16)
        assert gates.shape == (n_hex, len(model.modalities))
        assert torch.allclose(gates.sum(dim=-1), torch.ones(n_hex), atol=1e-4)
