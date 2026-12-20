"""Export compact GeoJSON + embeddings bundle for the static MapLibre GL web explorer."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import umap
from sklearn.cluster import KMeans

from spatial_vectors.config import (
    DC_LANDMARKS,
    DEFAULT_MODEL_CONFIG,
    DEFAULT_STUDY_AREA,
    MODELS_DIR,
    PROCESSED_DIR,
    WEB_DATA_DIR,
    ModelConfig,
    StudyAreaConfig,
)
from spatial_vectors.data.grid import load_h3_grid

logger = logging.getLogger(__name__)


def _umap_to_rgb_hex(z: np.ndarray, seed: int = 42) -> list[str]:
    """Project L2-normalized embeddings to 3D UMAP and map cleanly to hex RGB colors."""
    reducer = umap.UMAP(
        n_components=3,
        n_neighbors=25,
        min_dist=0.25,
        metric="cosine",
        random_state=seed,
        n_jobs=1,
        compatibility_layout=False,
    )
    coords = reducer.fit_transform(z)
    # Percentile stretch to avoid single outliers washing out color contrast
    lo = np.percentile(coords, 3, axis=0)
    hi = np.percentile(coords, 97, axis=0)
    normed = np.clip((coords - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0)
    # Keep colors vivid and legible over a dark/light basemap (range 35..235)
    rgb = (35.0 + normed * 200.0).astype(int)
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgb]


def _auto_label_cluster(df_cluster: pd.DataFrame, cluster_id: int) -> dict:
    """Generate a concise human-readable urban-to-rural archetype label for each cluster."""
    mean_bldg = float(df_cluster["bldg_footprint_ratio"].mean())
    mean_poi = float(df_cluster["poi_total_log"].mean())
    mean_transit = float(df_cluster["transit_count"].mean())
    mean_lu_res = float(df_cluster["lu_residential"].mean())
    mean_lu_comm = float(df_cluster["lu_commercial"].mean() + df_cluster["lu_retail"].mean())
    mean_lu_ind = float(df_cluster["lu_industrial"].mean())
    mean_lu_park = float(df_cluster["lu_park"].mean())
    mean_lu_forest = float(df_cluster["lu_forest"].mean())
    mean_lu_farm = float(df_cluster["lu_farmland"].mean())
    mean_lu_water = float(df_cluster["lu_water"].mean())
    mean_road_mw = float(df_cluster["road_motorway_log"].mean())

    tags: list[str] = []
    if mean_bldg > 0.20 and mean_poi > 3.5:
        tags.append("Urban Core / Mixed-Use")
    elif mean_transit > 0.20 and mean_poi > 2.2:
        tags.append("Transit Urban Village")
    elif mean_lu_comm > 0.14 or (mean_poi > 2.0 and mean_road_mw > 0.6):
        tags.append("Commercial / Corridor")
    elif mean_lu_ind > 0.15:
        tags.append("Industrial / Infrastructure")
    elif mean_lu_water > 0.22:
        tags.append("River / Waterfront")
    elif mean_lu_farm > 0.20:
        tags.append("Rural Farmland / Ag")
    elif mean_lu_forest > 0.30 and mean_bldg < 0.04:
        tags.append("Woodland / Rural Fringe")
    elif mean_lu_park > 0.20:
        tags.append("Parks & Green Corridors")
    elif mean_lu_res > 0.30 and mean_bldg > 0.09:
        tags.append("Dense Residential")
    elif mean_lu_res > 0.15 or mean_bldg > 0.04:
        tags.append("Suburban Residential")
    else:
        tags.append("Low-Density / Mixed Fringe")

    if mean_transit > 0.15 and "Transit" not in tags[0]:
        tags.append("Metro")
    elif mean_lu_water > 0.08 and "Waterfront" not in tags[0]:
        tags.append("Waterfront")
    elif mean_road_mw > 0.9 and "Corridor" not in tags[0]:
        tags.append("Highway")

    label = f"C{cluster_id}: {' · '.join(tags)}"
    return {
        "id": int(cluster_id),
        "label": label,
        "count": len(df_cluster),
        "bldg_ratio": round(mean_bldg, 3),
        "transit_rate": round(mean_transit, 2),
        "lu_residential": round(mean_lu_res, 3),
        "lu_commercial_retail": round(mean_lu_comm, 3),
        "lu_park_forest": round(mean_lu_park + mean_lu_forest, 3),
        "lu_farmland": round(mean_lu_farm, 3),
        "lu_water": round(mean_lu_water, 3),
    }


def export_web_bundle(
    study_area: StudyAreaConfig = DEFAULT_STUDY_AREA,
    cfg: ModelConfig = DEFAULT_MODEL_CONFIG,
    processed_dir: Path = PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    web_data_dir: Path = WEB_DATA_DIR,
) -> dict[str, Path]:
    """Export core H3 GeoJSON and compact embeddings JSON for zero-build browser exploration."""
    web_data_dir.mkdir(parents=True, exist_ok=True)
    grid_wgs84, _ = load_h3_grid(processed_dir)
    hex_features = pd.read_parquet(processed_dir / "hex_features.parquet").sort_values("node_idx")
    hex_context = pd.read_parquet(processed_dir / "hex_graph_context.parquet").sort_values("node_idx")
    graph_meta = json.loads((processed_dir / "graph_meta.json").read_text())

    eval_path = models_dir / "evaluation_report.json"
    eval_report = json.loads(eval_path.read_text()) if eval_path.exists() else {}

    hyp_path = models_dir / "modality_hypotheses.json"
    multimodal_report = json.loads(hyp_path.read_text()) if hyp_path.exists() else None

    z_hetero_all = np.load(models_dir / "embeddings_hetero.npy")
    z_base_all = np.load(models_dir / "embeddings_baseline.npy")

    mm_emb_path = models_dir / "embeddings_multimodal.npy"
    mm_gates_path = models_dir / "gates_multimodal.npy"
    has_multimodal = mm_emb_path.exists() and mm_gates_path.exists()
    z_mm_all = np.load(mm_emb_path) if has_multimodal else None
    gates_mm_all = np.load(mm_gates_path) if has_multimodal else None
    shift_terr = (
        np.load(models_dir / "twin_shift_terrain.npy")
        if (models_dir / "twin_shift_terrain.npy").exists()
        else None
    )
    shift_cen = (
        np.load(models_dir / "twin_shift_census.npy")
        if (models_dir / "twin_shift_census.npy").exists()
        else None
    )

    core_mask = grid_wgs84["is_core"].values.astype(bool)
    core_grid = grid_wgs84[core_mask].reset_index(drop=True)
    core_feats = hex_features[core_mask].reset_index(drop=True)
    core_ctx = hex_context[core_mask].reset_index(drop=True)

    z_hetero = z_hetero_all[core_mask]
    z_base = z_base_all[core_mask]
    z_mm = z_mm_all[core_mask] if z_mm_all is not None else None
    gates_mm = gates_mm_all[core_mask] if gates_mm_all is not None else None

    # Ensure exact unit L2 norms
    z_hetero = z_hetero / np.maximum(np.linalg.norm(z_hetero, axis=1, keepdims=True), 1e-12)
    z_base = z_base / np.maximum(np.linalg.norm(z_base, axis=1, keepdims=True), 1e-12)
    if z_mm is not None:
        z_mm = z_mm / np.maximum(np.linalg.norm(z_mm, axis=1, keepdims=True), 1e-12)

    logger.info("Computing K-Means semantic clusters (k=%d) and 3D UMAP RGB colors...", cfg.num_clusters)
    km_h = KMeans(n_clusters=cfg.num_clusters, random_state=cfg.seed, n_init=10)
    clusters_hetero = km_h.fit_predict(z_hetero)

    km_b = KMeans(n_clusters=cfg.num_clusters, random_state=cfg.seed, n_init=10)
    clusters_base = km_b.fit_predict(z_base)

    clusters_mm = None
    rgb_mm = None
    if z_mm is not None:
        km_m = KMeans(n_clusters=cfg.num_clusters, random_state=cfg.seed, n_init=10)
        clusters_mm = km_m.fit_predict(z_mm)
        rgb_mm = _umap_to_rgb_hex(z_mm, seed=cfg.seed)

    rgb_hetero = _umap_to_rgb_hex(z_hetero, seed=cfg.seed)
    rgb_base = _umap_to_rgb_hex(z_base, seed=cfg.seed)

    combined = pd.concat([core_feats, core_ctx.drop(columns=["node_idx"])], axis=1)
    primary_clusters = clusters_mm if clusters_mm is not None else clusters_hetero
    combined["cluster_primary"] = primary_clusters

    cluster_profiles = [
        _auto_label_cluster(combined[combined["cluster_primary"] == cid], cid)
        for cid in range(cfg.num_clusters)
    ]

    # Resolve DC landmark indices in core grid
    h3_to_core = {cell: i for i, cell in enumerate(core_grid["h3_index"].tolist())}
    landmarks_out = []
    for lm in DC_LANDMARKS:
        cell = h3.latlng_to_cell(lm.lat, lm.lon, study_area.h3_res)
        if cell in h3_to_core:
            landmarks_out.append(
                {
                    "id": lm.id,
                    "name": lm.name,
                    "category": lm.category,
                    "lat": lm.lat,
                    "lon": lm.lon,
                    "description": lm.description,
                    "idx": int(h3_to_core[cell]),
                    "h3": cell,
                }
            )

    # Build compact GeoJSON (5-decimal coordinates ~ 1.1 m precision)
    features_geo = []
    for i in range(len(core_grid)):
        poly = core_grid.geometry.iloc[i]
        ring = [[round(float(x), 5), round(float(y), 5)] for x, y in poly.exterior.coords]
        row_f = core_feats.iloc[i]
        row_c = core_ctx.iloc[i]
        props = {
            "idx": i,
            "h3": core_grid["h3_index"].iloc[i],
            "lat": round(float(core_grid["lat"].iloc[i]), 5),
            "lon": round(float(core_grid["lon"].iloc[i]), 5),
            "cl_h": int(clusters_hetero[i]),
            "cl_b": int(clusters_base[i]),
            "rgb_h": rgb_hetero[i],
            "rgb_b": rgb_base[i],
            # Continuous land-use shares
            "lu_res": round(float(row_f["lu_residential"]), 3),
            "lu_com": round(float(row_f["lu_commercial"] + row_f["lu_retail"]), 3),
            "lu_ind": round(float(row_f["lu_industrial"]), 3),
            "lu_civ": round(float(row_f["lu_civic"]), 3),
            "lu_prk": round(float(row_f["lu_park"]), 3),
            "lu_for": round(float(row_f["lu_forest"]), 3),
            "lu_frm": round(float(row_f["lu_farmland"]), 3),
            "lu_wat": round(float(row_f["lu_water"]), 3),
            "lu_ent": round(float(row_f["lu_entropy"]), 3),
            # Built form & street fabric
            "bldg_r": round(float(row_f["bldg_footprint_ratio"]), 3),
            "bldg_c": round(float(np.expm1(row_f["bldg_count_log"])), 1),
            "rd_mw": round(float(np.expm1(row_f["road_motorway_log"])), 2),
            "rd_art": round(
                float(np.expm1(row_f["road_primary_log"]) + np.expm1(row_f["road_secondary_log"])),
                2,
            ),
            "rd_wlk": round(float(row_f["road_walkable_ratio"]), 3),
            "poi_d": round(float(np.expm1(row_f["poi_total_log"])), 1),
            "poi_ent": round(float(row_f["poi_entropy"]), 3),
            # Heterogeneous entity graph context (1-hop)
            "n_tr": int(row_c["transit_count"]),
            "tr_nm": str(row_c["transit_names"]),
            "n_rd": int(row_c["road_count"]),
            "rd_nm": str(row_c["road_names"]),
            "n_wt": int(row_c["water_count"]),
            "wt_nm": str(row_c["water_names"]),
            "n_poi": int(row_c["poi_hub_count"]),
            "n_bar": int(row_c["unbridged_water_barriers"]),
        }
        if clusters_mm is not None and rgb_mm is not None:
            props["cl_m"] = int(clusters_mm[i])
            props["rgb_m"] = rgb_mm[i]
        if "elev_mean_m" in core_ctx.columns:
            props["elev"] = round(float(row_c["elev_mean_m"]), 1)
            props["slope"] = round(float(row_c["slope_mean_deg"]), 2)
            props["tpi"] = round(float(row_c["tpi_macro_m"]), 1)
        if "median_income_k" in core_ctx.columns:
            props["inc_k"] = round(float(row_c["median_income_k"]), 1)
            props["age"] = round(float(row_c["building_age_yrs"]), 1)
            props["rent"] = round(float(row_c["renter_share"]), 3)
            props["tr_com"] = round(float(row_c["transit_commute_share"]), 3)
            props["rowh"] = round(float(row_c["rowhouse_share"]), 3)
            props["tr_span"] = int(row_c["primary_tract_hex_span"])
        if gates_mm is not None and gates_mm.shape[1] >= 3:
            props["g_osm"] = round(float(gates_mm[i, 0]), 3)
            props["g_terr"] = round(float(gates_mm[i, 1]), 3)
            props["g_cen"] = round(float(gates_mm[i, 2]), 3)
        if shift_terr is not None:
            props["sh_terr"] = round(float(shift_terr[i]), 3)
        if shift_cen is not None:
            props["sh_cen"] = round(float(shift_cen[i]), 3)
        features_geo.append(
            {
                "type": "Feature",
                "id": i,
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": props,
            }
        )

    geojson_path = web_data_dir / "hexes.geojson"
    geojson_path.write_text(json.dumps({"type": "FeatureCollection", "features": features_geo}, separators=(",", ":")))

    # Export L2-normalized embeddings as compact little-endian Int16 binary matrices
    # (values in [-1, 1] scaled by 32767 -> ~3e-5 precision, ~650 KB per model instead of ~7 MB JSON)
    hetero_i16 = np.clip(np.round(z_hetero * 32767.0), -32767, 32767).astype("<i2")
    base_i16 = np.clip(np.round(z_base * 32767.0), -32767, 32767).astype("<i2")

    hetero_bin_path = web_data_dir / "embeddings_hetero.bin"
    base_bin_path = web_data_dir / "embeddings_baseline.bin"
    hetero_i16.tofile(hetero_bin_path)
    base_i16.tofile(base_bin_path)

    mm_bin_path = None
    if z_mm is not None:
        mm_i16 = np.clip(np.round(z_mm * 32767.0), -32767, 32767).astype("<i2")
        mm_bin_path = web_data_dir / "embeddings_multimodal.bin"
        mm_i16.tofile(mm_bin_path)

    meta_bundle = {
        "study_area": {
            "name": study_area.name,
            "h3_res": study_area.h3_res,
            "cell_halo_fraction": study_area.cell_halo_fraction,
            "outer_halo_rings": study_area.outer_halo_rings,
            "center": [
                round(0.5 * (study_area.min_lon + study_area.max_lon), 4),
                round(0.5 * (study_area.min_lat + study_area.max_lat), 4),
            ],
            "bbox": list(study_area.core_bbox),
        },
        "dim": int(z_hetero.shape[1]),
        "count": int(z_hetero.shape[0]),
        "quantization": "int16_unit_32767",
        "has_multimodal": bool(z_mm is not None),
        "landmarks": landmarks_out,
        "clusters": cluster_profiles,
        "graph_meta": graph_meta,
        "evaluation": eval_report,
        "multimodal_report": multimodal_report,
    }
    meta_path = web_data_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta_bundle, separators=(",", ":")))

    # Remove legacy bloated JSON if present
    legacy_emb = web_data_dir / "embeddings.json"
    if legacy_emb.exists():
        legacy_emb.unlink()

    bin_bytes = hetero_bin_path.stat().st_size + base_bin_path.stat().st_size
    if mm_bin_path is not None:
        bin_bytes += mm_bin_path.stat().st_size

    logger.info(
        "Exported web bundle -> %s (%.2f MB), %s (%.1f KB), binary embeddings (%.2f MB total)",
        geojson_path.name,
        geojson_path.stat().st_size / 1e6,
        meta_path.name,
        meta_path.stat().st_size / 1e3,
        bin_bytes / 1e6,
    )
    out_paths = {
        "geojson": geojson_path,
        "metadata": meta_path,
        "hetero_bin": hetero_bin_path,
        "baseline_bin": base_bin_path,
    }
    if mm_bin_path is not None:
        out_paths["multimodal_bin"] = mm_bin_path
    return out_paths
