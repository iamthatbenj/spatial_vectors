"""Assemble the Hybrid PyTorch Geometric HeteroData graph using ~5% H3 halo joins."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import torch
from shapely.geometry import LineString
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import HeteroData

from spatial_vectors.config import DEFAULT_STUDY_AREA, PROCESSED_DIR, StudyAreaConfig
from spatial_vectors.data.census import CENSUS_FEATURE_COLS
from spatial_vectors.data.features import MAJOR_ROAD_CLASSES, POI_CATEGORIES
from spatial_vectors.data.grid import build_h3_adjacency_pairs, load_h3_grid
from spatial_vectors.data.terrain import TERRAIN_FEATURE_COLS

logger = logging.getLogger(__name__)


def _standardize_matrix(mat: np.ndarray) -> np.ndarray:
    """Robustly standardize features and clip extreme outliers for stable GNN training."""
    if mat.shape[0] == 0:
        return mat.astype(np.float32)
    mat = np.nan_to_num(mat.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    # Use StandardScaler after mild winsorization for smooth cosine reconstruction targets
    if mat.shape[0] > 5:
        scaler = StandardScaler()
        out = scaler.fit_transform(mat)
    else:
        out = mat - mat.mean(axis=0, keepdims=True)
    return np.clip(out, -5.0, 5.0).astype(np.float32)


def _spatial_join_edges(
    entities_gdf: gpd.GeoDataFrame,
    halo_metric: gpd.GeoDataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (entity_idx, hex_idx) pairs where entity intersects the ~5%-halo H3 polygon."""
    if entities_gdf.empty:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    sj = gpd.sjoin(
        entities_gdf[["entity_idx", "geometry"]],
        halo_metric[["node_idx", "geometry"]],
        how="inner",
        predicate="intersects",
    )
    if sj.empty:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    pairs = sj[["entity_idx", "node_idx"]].drop_duplicates()
    return pairs["entity_idx"].values.astype(np.int64), pairs["node_idx"].values.astype(np.int64)


def _proximity_self_edges(
    entities_gdf: gpd.GeoDataFrame,
    tolerance_m: float = 35.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build symmetric intra-entity edges between geometries within `tolerance_m` meters."""
    if len(entities_gdf) < 2:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    buffered = gpd.GeoDataFrame(
        {"entity_idx": entities_gdf["entity_idx"].values},
        geometry=entities_gdf.geometry.buffer(tolerance_m),
        crs=entities_gdf.crs,
    )
    sj = gpd.sjoin(
        buffered,
        entities_gdf[["entity_idx", "geometry"]],
        how="inner",
        predicate="intersects",
    )
    sj = sj[sj["entity_idx_left"] != sj["entity_idx_right"]]
    if sj.empty:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    pairs = sj[["entity_idx_left", "entity_idx_right"]].drop_duplicates()
    # Symmetrize
    u = pairs["entity_idx_left"].values.astype(np.int64)
    v = pairs["entity_idx_right"].values.astype(np.int64)
    src = np.concatenate([u, v])
    dst = np.concatenate([v, u])
    uniq = np.unique(np.stack([src, dst], axis=1), axis=0)
    return uniq[:, 0], uniq[:, 1]


def _build_transit_rail_edges(
    transit_gdf: gpd.GeoDataFrame,
    rail_gdf: gpd.GeoDataFrame,
    max_station_hop_m: float = 7500.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Connect consecutive transit stations along the actual OSM rail network."""
    if len(transit_gdf) < 2 or rail_gdf.empty:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    # Build a snapped rail topology graph (round coordinates to 25 m grid to weld ways)
    rail_graph = nx.Graph()
    node_coords: dict[tuple[int, int], tuple[float, float]] = {}

    def _snap(x: float, y: float) -> tuple[int, int]:
        return (round(x / 25.0), round(y / 25.0))

    for geom in rail_gdf.geometry:
        if not isinstance(geom, LineString) or geom.length < 1.0:
            continue
        coords = list(geom.coords)
        # Sample along long straight tracks every ~400 m so stations snap cleanly
        for i in range(len(coords) - 1):
            x0, y0 = coords[i][0], coords[i][1]
            x1, y1 = coords[i + 1][0], coords[i + 1][1]
            dist = float(np.hypot(x1 - x0, y1 - y0))
            if dist < 1.0:
                continue
            n_sub = max(1, int(dist // 400.0) + 1)
            prev_key = _snap(x0, y0)
            node_coords[prev_key] = (x0, y0)
            for s in range(1, n_sub + 1):
                t = s / n_sub
                xm = x0 + t * (x1 - x0)
                ym = y0 + t * (y1 - y0)
                cur_key = _snap(xm, ym)
                node_coords[cur_key] = (xm, ym)
                if cur_key != prev_key:
                    seg_len = dist / n_sub
                    if rail_graph.has_edge(prev_key, cur_key):
                        rail_graph[prev_key][cur_key]["weight"] = min(
                            rail_graph[prev_key][cur_key]["weight"], seg_len
                        )
                    else:
                        rail_graph.add_edge(prev_key, cur_key, weight=seg_len)
                prev_key = cur_key

    if rail_graph.number_of_nodes() == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    rail_keys = list(node_coords.keys())
    rail_xy = np.array([node_coords[k] for k in rail_keys], dtype=np.float64)

    # Map each station to its nearest rail graph vertex within 450 m
    station_to_vertex: dict[int, tuple[int, int]] = {}
    vertex_to_stations: dict[tuple[int, int], list[int]] = {}
    for _, row in transit_gdf.iterrows():
        sx, sy = row.geometry.x, row.geometry.y
        dists = np.hypot(rail_xy[:, 0] - sx, rail_xy[:, 1] - sy)
        best_i = int(np.argmin(dists))
        if dists[best_i] <= 450.0:
            vkey = rail_keys[best_i]
            s_idx = int(row["entity_idx"])
            station_to_vertex[s_idx] = vkey
            vertex_to_stations.setdefault(vkey, []).append(s_idx)

    # Run bounded Dijkstra from each station, stopping at the first other station reached
    # along each branch (so consecutive stations on a line link directly without skipping stops)
    edges: set[tuple[int, int]] = set()
    station_vertices = set(vertex_to_stations.keys())

    for s_idx, start_v in station_to_vertex.items():
        # Connect stations snapped to the exact same vertex
        for other_s in vertex_to_stations.get(start_v, []):
            if other_s != s_idx:
                edges.add((s_idx, other_s))
                edges.add((other_s, s_idx))

        # Bounded shortest paths with stop-at-station pruning
        import heapq

        pq: list[tuple[float, tuple[int, int]]] = [(0.0, start_v)]
        visited: dict[tuple[int, int], float] = {start_v: 0.0}
        while pq:
            cur_d, u = heapq.heappop(pq)
            if cur_d > visited.get(u, float("inf")):
                continue
            if u != start_v and u in station_vertices:
                for target_s in vertex_to_stations[u]:
                    if target_s != s_idx:
                        edges.add((s_idx, target_s))
                        edges.add((target_s, s_idx))
                # Don't continue past another station along this track branch
                continue
            for v, edata in rail_graph[u].items():
                nd = cur_d + edata["weight"]
                if nd <= max_station_hop_m and nd < visited.get(v, float("inf")):
                    visited[v] = nd
                    heapq.heappush(pq, (nd, v))

    if not edges:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    arr = np.array(sorted(edges), dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def _build_hex_adjacency_with_attrs(
    grid_wgs84: gpd.GeoDataFrame,
    halo_metric: gpd.GeoDataFrame,
    all_roads: gpd.GeoDataFrame,
    rail_lines: gpd.GeoDataFrame,
    water_entities: gpd.GeoDataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute hex-hex adjacency edges with connectivity vs. physical barrier attributes.

    Edge attributes (5 dims):
      0: spatial_adj (1.0)
      1: log1p(road_crossings) — roads intersecting both neighboring ~5%-halo hexes
      2: has_major_road_crossing (0/1)
      3: has_rail_crossing (0/1)
      4: is_unbridged_water_barrier (0/1) — both hexes border a major river/wide water body
         and have zero road/bridge crossings connecting them
    """
    adj_df = build_h3_adjacency_pairs(grid_wgs84)
    src = adj_df["src_idx"].values.astype(np.int64)
    dst = adj_df["dst_idx"].values.astype(np.int64)

    # Map each hex -> set of crossing road IDs, major road IDs, rail IDs, major water IDs
    def _hex_feature_sets(gdf: gpd.GeoDataFrame) -> list[set[int]]:
        sets: list[set[int]] = [set() for _ in range(len(grid_wgs84))]
        if gdf.empty:
            return sets
        tmp = gdf[["geometry"]].copy().reset_index(drop=True)
        tmp["fid"] = np.arange(len(tmp), dtype=np.int64)
        sj = gpd.sjoin(
            halo_metric[["node_idx", "geometry"]],
            tmp[["fid", "geometry"]],
            how="inner",
            predicate="intersects",
        )
        for h_idx, f_idx in zip(sj["node_idx"].values, sj["fid"].values, strict=True):
            sets[int(h_idx)].add(int(f_idx))
        return sets

    road_sets = _hex_feature_sets(all_roads)
    major_roads = all_roads[all_roads["highway"].isin(MAJOR_ROAD_CLASSES)] if not all_roads.empty else all_roads
    major_road_sets = _hex_feature_sets(major_roads)
    rail_sets = _hex_feature_sets(rail_lines)

    major_water = (
        water_entities[water_entities["water_type"].isin({"major_river", "river_poly", "lake_pond"})]
        if not water_entities.empty
        else water_entities
    )
    major_water_sets = _hex_feature_sets(major_water)

    n_edges = len(src)
    attrs = np.zeros((n_edges, 5), dtype=np.float32)
    attrs[:, 0] = 1.0  # spatial adjacency baseline

    for i in range(n_edges):
        u, v = int(src[i]), int(dst[i])
        n_road_cross = len(road_sets[u] & road_sets[v])
        has_major = 1.0 if (major_road_sets[u] & major_road_sets[v]) else 0.0
        has_rail = 1.0 if (rail_sets[u] & rail_sets[v]) else 0.0
        shared_water = bool(major_water_sets[u] & major_water_sets[v])
        is_barrier = 1.0 if (shared_water and n_road_cross == 0 and has_rail == 0.0) else 0.0

        attrs[i, 1] = float(np.log1p(n_road_cross))
        attrs[i, 2] = has_major
        attrs[i, 3] = has_rail
        attrs[i, 4] = is_barrier

    # Normalize log road crossings gently
    if attrs[:, 1].max() > 0:
        attrs[:, 1] = attrs[:, 1] / float(attrs[:, 1].max())

    return src, dst, attrs


def build_hetero_graph(
    study_area: StudyAreaConfig = DEFAULT_STUDY_AREA,
    processed_dir: Path = PROCESSED_DIR,
) -> tuple[HeteroData, dict]:
    """Build and persist the PyTorch Geometric HeteroData graph and metadata bundle."""
    grid_wgs84, halo_metric = load_h3_grid(processed_dir)
    hex_features_df = pd.read_parquet(processed_dir / "hex_features.parquet").sort_values("node_idx")
    transit_gdf = gpd.read_parquet(processed_dir / "entities_transit.parquet")
    road_gdf = gpd.read_parquet(processed_dir / "entities_road.parquet")
    water_gdf = gpd.read_parquet(processed_dir / "entities_water.parquet")
    poi_gdf = gpd.read_parquet(processed_dir / "entities_poi.parquet")
    rail_lines = gpd.read_parquet(processed_dir / "raw_rail_lines.parquet")
    all_roads = gpd.read_parquet(processed_dir / "raw_roads_metric.parquet")

    data = HeteroData()

    # 1. Hex node features
    hex_feat_cols = [c for c in hex_features_df.columns if c != "node_idx"]
    hex_raw = hex_features_df[hex_feat_cols].values.astype(np.float32)
    data["hex"].x = torch.from_numpy(_standardize_matrix(hex_raw))
    data["hex"].is_core = torch.from_numpy(grid_wgs84["is_core"].values.astype(bool))
    data["hex"].num_nodes = len(grid_wgs84)

    # 2. Transit node features + rail topology edges
    t_rail_u, t_rail_v = _build_transit_rail_edges(transit_gdf, rail_lines)
    t_deg = np.zeros(len(transit_gdf), dtype=np.float32)
    if len(t_rail_u) > 0:
        np.add.at(t_deg, t_rail_u, 1.0)
    if len(transit_gdf) > 0:
        t_mat = np.column_stack(
            [
                (transit_gdf["transit_type"] == "subway").astype(np.float32).values,
                (transit_gdf["transit_type"] == "commuter_rail").astype(np.float32).values,
                (transit_gdf["transit_type"] == "light_rail").astype(np.float32).values,
                np.log1p(transit_gdf["n_merged"].values.astype(np.float32)),
                np.log1p(t_deg),
                (t_deg >= 3).astype(np.float32),
            ]
        )
    else:
        t_mat = np.zeros((0, 6), dtype=np.float32)
    data["transit"].x = torch.from_numpy(_standardize_matrix(t_mat))
    data["transit"].num_nodes = len(transit_gdf)

    # 3. Road corridor node features
    if len(road_gdf) > 0:
        r_mat = np.column_stack(
            [
                (road_gdf["road_class"] == "motorway").astype(np.float32).values,
                (road_gdf["road_class"] == "trunk").astype(np.float32).values,
                (road_gdf["road_class"] == "primary").astype(np.float32).values,
                (road_gdf["road_class"] == "secondary").astype(np.float32).values,
                road_gdf["is_bridge"].values.astype(np.float32),
                road_gdf["is_tunnel"].values.astype(np.float32),
                road_gdf["is_oneway"].values.astype(np.float32),
                np.log1p(road_gdf["length_m"].values.astype(np.float32) / 1000.0),
                np.clip(road_gdf["lanes"].values.astype(np.float32) / 6.0, 0.0, 2.0),
                road_gdf["sinuosity"].values.astype(np.float32),
            ]
        )
    else:
        r_mat = np.zeros((0, 10), dtype=np.float32)
    data["road"].x = torch.from_numpy(_standardize_matrix(r_mat))
    data["road"].num_nodes = len(road_gdf)

    # 4. Water entity node features
    if len(water_gdf) > 0:
        w_mat = np.column_stack(
            [
                water_gdf["water_type"].isin({"major_river", "river_poly"}).astype(np.float32).values,
                (water_gdf["water_type"] == "stream").astype(np.float32).values,
                (water_gdf["water_type"] == "lake_pond").astype(np.float32).values,
                (water_gdf["water_type"] == "wetland").astype(np.float32).values,
                np.log1p(water_gdf["area_m2"].values.astype(np.float32)),
                np.log1p(water_gdf["length_m"].values.astype(np.float32)),
                np.log1p(water_gdf["perimeter_m"].values.astype(np.float32)),
            ]
        )
    else:
        w_mat = np.zeros((0, 7), dtype=np.float32)
    data["water"].x = torch.from_numpy(_standardize_matrix(w_mat))
    data["water"].num_nodes = len(water_gdf)

    # 5. POI activity hub node features
    if len(poi_gdf) > 0:
        share_cols = [f"share_{cat}" for cat in POI_CATEGORIES]
        p_mat = np.column_stack(
            [
                np.log1p(poi_gdf["poi_count"].values.astype(np.float32)),
                poi_gdf["poi_entropy"].values.astype(np.float32),
                poi_gdf["is_major_anchor"].values.astype(np.float32),
                *[poi_gdf[c].values.astype(np.float32) for c in share_cols],
            ]
        )
    else:
        p_mat = np.zeros((0, 3 + len(POI_CATEGORIES)), dtype=np.float32)
    data["poi"].x = torch.from_numpy(_standardize_matrix(p_mat))
    data["poi"].num_nodes = len(poi_gdf)

    # 6. Edges: hex <-> hex with barrier/crossing attributes
    logger.info("Computing hex-hex adjacency edges with crossing & water barrier attributes...")
    h_u, h_v, h_attr = _build_hex_adjacency_with_attrs(
        grid_wgs84, halo_metric, all_roads, rail_lines, water_gdf
    )
    data["hex", "adjacent", "hex"].edge_index = torch.from_numpy(np.stack([h_u, h_v], axis=0))
    data["hex", "adjacent", "hex"].edge_attr = torch.from_numpy(h_attr)

    # 7. Edges: discrete entities <-> ~5%-halo hexes (bidirectional)
    logger.info("Joining discrete vector entities to ~5%%-halo H3 cells...")
    t_e, t_h = _spatial_join_edges(transit_gdf, halo_metric)
    data["transit", "in_hex", "hex"].edge_index = torch.from_numpy(np.stack([t_e, t_h], axis=0))
    data["hex", "has_transit", "transit"].edge_index = torch.from_numpy(np.stack([t_h, t_e], axis=0))

    r_e, r_h = _spatial_join_edges(road_gdf, halo_metric)
    data["road", "crosses", "hex"].edge_index = torch.from_numpy(np.stack([r_e, r_h], axis=0))
    data["hex", "has_road", "road"].edge_index = torch.from_numpy(np.stack([r_h, r_e], axis=0))

    w_e, w_h = _spatial_join_edges(water_gdf, halo_metric)
    data["water", "borders", "hex"].edge_index = torch.from_numpy(np.stack([w_e, w_h], axis=0))
    data["hex", "has_water", "water"].edge_index = torch.from_numpy(np.stack([w_h, w_e], axis=0))

    p_e, p_h = _spatial_join_edges(poi_gdf, halo_metric)
    data["poi", "located_in", "hex"].edge_index = torch.from_numpy(np.stack([p_e, p_h], axis=0))
    data["hex", "has_poi", "poi"].edge_index = torch.from_numpy(np.stack([p_h, p_e], axis=0))

    # 8. Intra-entity structural edges (rail lines, road corridors, waterways)
    logger.info("Building intra-entity topology edges (rail, road corridors, waterways)...")
    data["transit", "rail_link", "transit"].edge_index = torch.from_numpy(
        np.stack([t_rail_u, t_rail_v], axis=0)
        if len(t_rail_u) > 0
        else np.empty((2, 0), dtype=np.int64)
    )
    r_su, r_sv = _proximity_self_edges(road_gdf, tolerance_m=30.0)
    data["road", "connects", "road"].edge_index = torch.from_numpy(
        np.stack([r_su, r_sv], axis=0) if len(r_su) > 0 else np.empty((2, 0), dtype=np.int64)
    )
    w_su, w_sv = _proximity_self_edges(water_gdf, tolerance_m=30.0)
    data["water", "flows_to", "water"].edge_index = torch.from_numpy(
        np.stack([w_su, w_sv], axis=0) if len(w_su) > 0 else np.empty((2, 0), dtype=np.int64)
    )

    # 8b. Optional multi-scale & orthogonal modalities (Terrain DEM + Census ACS Tracts + Smooth Null Control)
    terrain_path = processed_dir / "hex_terrain.parquet"
    tract_path = processed_dir / "entities_tract.parquet"
    hex_census_path = processed_dir / "hex_census.parquet"

    terrain_df = pd.read_parquet(terrain_path).sort_values("node_idx") if terrain_path.exists() else None
    tract_gdf = gpd.read_parquet(tract_path) if tract_path.exists() else None
    hex_census_df = pd.read_parquet(hex_census_path).sort_values("node_idx") if hex_census_path.exists() else None

    if terrain_df is not None:
        terr_raw = terrain_df[list(TERRAIN_FEATURE_COLS)].values.astype(np.float32)
        data["hex"].x_terrain = torch.from_numpy(_standardize_matrix(terr_raw))
        logger.info("Attached orthogonal terrain features to `hex`: shape %s", tuple(data["hex"].x_terrain.shape))

    if tract_gdf is not None and hex_census_df is not None:
        # Hierarchical 6th node type: coarse Census Tract parent nodes
        tr_raw = tract_gdf[list(CENSUS_FEATURE_COLS)].values.astype(np.float32)
        data["tract"].x = torch.from_numpy(_standardize_matrix(tr_raw))
        data["tract"].num_nodes = len(tract_gdf)
        data["tract"].hex_span = torch.from_numpy(tract_gdf["hex_span"].values.astype(np.int64))

        tr_e, tr_h = _spatial_join_edges(tract_gdf, halo_metric)
        data["tract", "contains", "hex"].edge_index = torch.from_numpy(np.stack([tr_e, tr_h], axis=0))
        data["hex", "in_tract", "tract"].edge_index = torch.from_numpy(np.stack([tr_h, tr_e], axis=0))

        tr_su, tr_sv = _proximity_self_edges(tract_gdf, tolerance_m=25.0)
        data["tract", "adjacent_tract", "tract"].edge_index = torch.from_numpy(
            np.stack([tr_su, tr_sv], axis=0) if len(tr_su) > 0 else np.empty((2, 0), dtype=np.int64)
        )

        # Flat area-weighted tract projection on `hex` (used for naive-concat scale ablation & diagnostics)
        hc_raw = hex_census_df[list(CENSUS_FEATURE_COLS)].values.astype(np.float32)
        data["hex"].x_census_flat = torch.from_numpy(_standardize_matrix(hc_raw))
        data["hex"].primary_tract_idx = torch.from_numpy(hex_census_df["primary_tract_idx"].values.astype(np.int64))
        data["hex"].primary_tract_hex_span = torch.from_numpy(
            hex_census_df["primary_tract_hex_span"].values.astype(np.int64)
        )
        logger.info(
            "Attached hierarchical `tract` nodes (%d tracts, %d tract->hex edges, %d tract<->tract edges)",
            len(tract_gdf),
            len(tr_e),
            len(tr_su),
        )

    # Spatially-smooth random Gaussian null control (6 channels, diffused 5 hops on H3 grid):
    # Matches coarse spatial autocorrelation of Census/elevation with zero true urban semantics,
    # serving as a negative control for our importance-discovery diagnostics.
    rng = np.random.default_rng(12345)
    null_field = rng.standard_normal((len(grid_wgs84), 6)).astype(np.float32)
    adj_src, adj_dst = h_u, h_v
    deg_hex = np.bincount(adj_dst, minlength=len(grid_wgs84)).astype(np.float32)
    deg_hex = np.maximum(deg_hex, 1.0)
    for _ in range(5):
        acc = np.zeros_like(null_field)
        np.add.at(acc, adj_dst, null_field[adj_src])
        null_field = 0.5 * null_field + 0.5 * (acc / deg_hex[:, None])
    data["hex"].x_null_smooth = torch.from_numpy(_standardize_matrix(null_field))

    # 9. Build human-readable per-hex graph context summary for the explorer UI
    n_hex = len(grid_wgs84)
    hex_transit_names: list[list[str]] = [[] for _ in range(n_hex)]
    if len(t_e) > 0:
        t_names = transit_gdf["name"].tolist()
        for ei, hi in zip(t_e, t_h, strict=True):
            nm = t_names[int(ei)]
            if nm and nm not in hex_transit_names[int(hi)]:
                hex_transit_names[int(hi)].append(nm)

    hex_road_names: list[list[str]] = [[] for _ in range(n_hex)]
    if len(r_e) > 0:
        r_names = road_gdf["name"].tolist()
        for ei, hi in zip(r_e, r_h, strict=True):
            nm = r_names[int(ei)]
            if nm and nm != "unnamed" and nm not in hex_road_names[int(hi)]:
                hex_road_names[int(hi)].append(nm)

    hex_water_names: list[list[str]] = [[] for _ in range(n_hex)]
    if len(w_e) > 0:
        w_names = water_gdf["name"].tolist()
        for ei, hi in zip(w_e, w_h, strict=True):
            nm = w_names[int(ei)]
            if (
                nm
                and nm not in {"lake_pond", "stream", "wetland", "river_poly", "major_river"}
                and nm not in hex_water_names[int(hi)]
            ):
                hex_water_names[int(hi)].append(nm)

    hex_poi_hubs = np.zeros(n_hex, dtype=np.int32)
    if len(p_h) > 0:
        np.add.at(hex_poi_hubs, p_h, 1)

    hex_barriers = np.zeros(n_hex, dtype=np.int32)
    barrier_mask = h_attr[:, 4] > 0.5
    if np.any(barrier_mask):
        np.add.at(hex_barriers, h_u[barrier_mask], 1)

    context_cols = {
        "node_idx": np.arange(n_hex, dtype=np.int64),
        "transit_count": [len(x) for x in hex_transit_names],
        "transit_names": [", ".join(x[:3]) for x in hex_transit_names],
        "road_count": np.bincount(r_h, minlength=n_hex) if len(r_h) > 0 else np.zeros(n_hex, dtype=np.int64),
        "road_names": [", ".join(x[:3]) for x in hex_road_names],
        "water_count": np.bincount(w_h, minlength=n_hex) if len(w_h) > 0 else np.zeros(n_hex, dtype=np.int64),
        "water_names": [", ".join(x[:3]) for x in hex_water_names],
        "poi_hub_count": hex_poi_hubs,
        "unbridged_water_barriers": hex_barriers,
    }
    if terrain_df is not None:
        context_cols["elev_mean_m"] = terrain_df["elev_mean_m"].values
        context_cols["slope_mean_deg"] = terrain_df["slope_mean_deg"].values
        context_cols["tpi_macro_m"] = terrain_df["tpi_macro_m"].values
    if hex_census_df is not None:
        context_cols["median_income_k"] = np.expm1(hex_census_df["median_income_log"].values) / 1000.0
        context_cols["building_age_yrs"] = hex_census_df["building_age_yrs"].values
        context_cols["renter_share"] = hex_census_df["renter_share"].values
        context_cols["transit_commute_share"] = hex_census_df["transit_commute_share"].values
        context_cols["rowhouse_share"] = hex_census_df["rowhouse_share"].values
        context_cols["primary_tract_hex_span"] = hex_census_df["primary_tract_hex_span"].values

    context_df = pd.DataFrame(context_cols)

    graph_path = processed_dir / "hetero_graph.pt"
    context_path = processed_dir / "hex_graph_context.parquet"
    meta_path = processed_dir / "graph_meta.json"

    torch.save(data, graph_path)
    context_df.to_parquet(context_path, index=False)

    meta = {
        "hex_feature_cols": hex_feat_cols,
        "terrain_feature_cols": list(TERRAIN_FEATURE_COLS) if terrain_df is not None else [],
        "census_feature_cols": list(CENSUS_FEATURE_COLS) if hex_census_df is not None else [],
        "node_counts": {nt: int(data[nt].num_nodes) for nt in data.node_types},
        "edge_counts": {
            "__".join(et): int(data[et].edge_index.shape[1]) for et in data.edge_types
        },
        "core_hex_count": int(grid_wgs84["is_core"].sum()),
        "halo_hex_count": int((~grid_wgs84["is_core"]).sum()),
        "unbridged_barrier_edges": int(barrier_mask.sum()),
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    logger.info("Saved HeteroData graph -> %s", graph_path)
    logger.info("Nodes: %s", meta["node_counts"])
    logger.info("Edges: %s", meta["edge_counts"])
    return data, meta
