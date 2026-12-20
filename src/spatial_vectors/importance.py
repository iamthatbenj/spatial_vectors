"""Multi-scale ablation & orthogonal modality hypothesis-discovery diagnostics."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score

from spatial_vectors.config import (
    DC_LANDMARKS,
    DEFAULT_MODEL_CONFIG,
    DEFAULT_STUDY_AREA,
    MODELS_DIR,
    PROCESSED_DIR,
    ModelConfig,
    StudyAreaConfig,
)
from spatial_vectors.data.grid import load_h3_grid
from spatial_vectors.evaluate import _eval_embedding_space
from spatial_vectors.models.multimodal_gnn import CensusMode, MultiScaleGatedHeteroGraphMAE
from spatial_vectors.train import _compute_hex_neighbor_target, _seed_everything

logger = logging.getLogger(__name__)


def _spatial_block_cv_r2(
    x_src: np.ndarray,
    y_tgt: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    n_blocks: int = 8,
    seed: int = 42,
) -> float:
    """Measure cross-modal predictability under geographic block CV (immune to spatial leakage).

    Random splits let spatially smooth noise achieve fake high R^2 from adjacent cells;
    holding out entire geographic clusters (~10-15 km blocks) tests true structural coupling.
    """
    coords = np.column_stack([lats, lons])
    blocks = KMeans(n_clusters=n_blocks, random_state=seed, n_init=10).fit_predict(coords)
    preds = np.zeros_like(y_tgt, dtype=np.float64)

    for b in range(n_blocks):
        te = blocks == b
        tr = ~te
        reg = RidgeCV(alphas=np.logspace(-1, 4, 12))
        reg.fit(x_src[tr], y_tgt[tr])
        preds[te] = reg.predict(x_src[te])

    # Variance-weighted R^2 across target dimensions (clipped at -0.5 for readability)
    r2 = float(r2_score(y_tgt, preds, multioutput="variance_weighted"))
    return round(max(r2, -0.5), 4)


def compute_cross_modal_predictability(data, core_grid: pd.DataFrame, seed: int = 42) -> dict:
    """Compute M x M spatial-block-CV R^2 matrix across OSM, Terrain, Census, and Null Control."""
    core_mask = data["hex"].is_core.numpy()
    lats = core_grid["lat"].values
    lons = core_grid["lon"].values

    mats = {
        "osm": data["hex"].x.numpy()[core_mask],
        "terrain": data["hex"].x_terrain.numpy()[core_mask],
        "census": data["hex"].x_census_flat.numpy()[core_mask],
        "null_control": data["hex"].x_null_smooth.numpy()[core_mask],
    }

    matrix: dict[str, dict[str, float]] = {}
    for src_name, x_src in mats.items():
        matrix[src_name] = {}
        for tgt_name, y_tgt in mats.items():
            if src_name == tgt_name:
                matrix[src_name][tgt_name] = 1.0
            else:
                matrix[src_name][tgt_name] = _spatial_block_cv_r2(x_src, y_tgt, lats, lons, seed=seed)
    return matrix


def compute_within_tract_metrics(
    z_core: np.ndarray,
    primary_tract_core: np.ndarray,
    tract_span_core: np.ndarray,
    min_span: int = 8,
) -> dict[str, float]:
    """Measure within-tract cosine similarity on large coarse tracts (hex_span >= min_span).

    Detects coarse-scale spatial shortcutting: naive flat tract concatenation artificially
    collapses distinct hexes inside a large rural/suburban tract toward identical embeddings.
    """
    norms = np.linalg.norm(z_core, axis=1, keepdims=True)
    z = z_core / np.maximum(norms, 1e-12)

    coarse_mask = tract_span_core >= min_span
    coarse_tracts = np.unique(primary_tract_core[coarse_mask])

    within_sims: list[float] = []
    within_stds: list[float] = []
    for tid in coarse_tracts:
        idxs = np.where(primary_tract_core == tid)[0]
        if len(idxs) < 4:
            continue
        sub = z[idxs]
        sim_mat = sub @ sub.T
        tri = sim_mat[np.triu_indices(len(idxs), k=1)]
        within_sims.append(float(tri.mean()))
        within_stds.append(float(tri.std()))

    # Global random-pair baseline for contrast
    rng = np.random.default_rng(42)
    u = rng.integers(0, len(z), size=10000)
    v = rng.integers(0, len(z), size=10000)
    ok = primary_tract_core[u] != primary_tract_core[v]
    between_mean = float(np.sum(z[u[ok]] * z[v[ok]], axis=1).mean())

    within_mean = float(np.mean(within_sims)) if within_sims else 0.0
    return {
        "n_coarse_tracts_evaluated": len(within_sims),
        "mean_within_coarse_tract_cos": round(within_mean, 4),
        "mean_between_tract_cos": round(between_mean, 4),
        "coarse_tract_collapse_excess": round(within_mean - between_mean, 4),
        "mean_within_tract_sim_std": round(float(np.mean(within_stds)) if within_stds else 0.0, 4),
    }


def compute_topk_twin_shift(
    z_ref: np.ndarray,
    z_new: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    k: int = 15,
    min_dist_km: float = 2.0,
) -> np.ndarray:
    """Compute per-hex Jaccard twin shift: 1 - |TopK_ref ∩ TopK_new| / |TopK_ref ∪ TopK_new|.

    Values near 0 mean the new modality left this hex's distant structural twins unchanged;
    values near 1 mean the new modality completely reorganized who this hex matches across DC.
    """
    n = len(z_ref)
    z1 = z_ref / np.maximum(np.linalg.norm(z_ref, axis=1, keepdims=True), 1e-12)
    z2 = z_new / np.maximum(np.linalg.norm(z_new, axis=1, keepdims=True), 1e-12)

    sim1 = z1 @ z1.T
    sim2 = z2 @ z2.T

    # Mask out nearby hexes (< min_dist_km) so we strictly measure *distant structural twin* shifts
    lat_rad = np.radians(lats)
    lon_rad = np.radians(lons)
    shifts = np.zeros(n, dtype=np.float32)

    for i in range(n):
        dlat = lat_rad - lat_rad[i]
        dlon = lon_rad - lon_rad[i]
        a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_rad[i]) * np.cos(lat_rad) * np.sin(dlon / 2.0) ** 2
        dists = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
        far = dists >= min_dist_km

        s1 = np.where(far, sim1[i], -2.0)
        s2 = np.where(far, sim2[i], -2.0)
        top1 = set(np.argpartition(s1, -k)[-k:].tolist())
        top2 = set(np.argpartition(s2, -k)[-k:].tolist())
        inter = len(top1 & top2)
        union = len(top1 | top2)
        shifts[i] = 1.0 - (inter / union if union > 0 else 1.0)

    return shifts


def _train_variant(
    name: str,
    data,
    hex_neighbor_target: torch.Tensor,
    use_terrain: bool,
    census_mode: CensusMode,
    use_null_control: bool,
    cfg: ModelConfig,
    epochs: int,
) -> tuple[np.ndarray, np.ndarray, list[str], float, dict[str, float]]:
    _seed_everything(cfg.seed)
    in_dims = {nt: int(data[nt].x.shape[1]) for nt in data.node_types if nt != "tract"}
    osm_edge_types = [
        et
        for et in data.edge_types
        if et[0] != "tract" and et[2] != "tract" and data[et].edge_index.numel() > 0
    ]

    model = MultiScaleGatedHeteroGraphMAE(
        in_dims=in_dims,
        osm_edge_types=osm_edge_types,
        terrain_dim=int(data["hex"].x_terrain.shape[1]),
        census_dim=int(data["tract"].x.shape[1]),
        null_dim=int(data["hex"].x_null_smooth.shape[1]),
        use_terrain=use_terrain,
        census_mode=census_mode,
        use_null_control=use_null_control,
        hidden_dim=cfg.hidden_dim,
        embed_dim=cfg.embed_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        hex_edge_dim=int(data["hex", "adjacent", "hex"].edge_attr.shape[1]),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=cfg.lr * 0.05)

    t0 = time.perf_counter()
    last_metrics: dict[str, float] = {}
    model.train()
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        loss, metrics = model.forward_loss(
            data,
            hex_neighbor_target=hex_neighbor_target,
            mask_rate=cfg.mask_rate,
            cosine_gamma=cfg.cosine_gamma,
            vicreg_var_weight=cfg.vicreg_var_weight,
            vicreg_cov_weight=cfg.vicreg_cov_weight,
            uniformity_weight=cfg.uniformity_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        opt.step()
        sched.step()
        last_metrics = metrics
        if epoch == 1 or epoch % 30 == 0 or epoch == epochs:
            gate_str = " ".join(f"{m}={metrics.get(f'gate_{m}', 0.0):.2f}" for m in model.modalities)
            logger.info(
                "  [%s] Ep %3d/%d | total=%.4f osm=%.4f terr=%.4f cen=%.4f | gates: %s",
                name,
                epoch,
                epochs,
                metrics["total"],
                metrics["mae_osm"],
                metrics["terr"],
                metrics["census"],
                gate_str,
            )

    elapsed = time.perf_counter() - t0
    z_all, gates_all = model.encode_with_gates(data)
    return (
        z_all.cpu().numpy().astype(np.float32),
        gates_all.cpu().numpy().astype(np.float32),
        list(model.modalities),
        elapsed,
        last_metrics,
    )


def _classify_modality_role(r2_from_osm: float, r2_to_osm: float, mean_gate: float, mean_shift: float) -> str:
    if r2_from_osm < 0.05 and r2_to_osm < 0.05 and mean_gate < 0.12:
        return "Non-Predictive / Noise (Correctly Suppressed)"
    if r2_from_osm >= 0.45:
        return "Co-Linear / Strongly Coupled with Built Form"
    if r2_to_osm >= 0.10 or (mean_gate >= 0.18 and mean_shift >= 0.30):
        return "Complementary Orthogonal Axis (High Structural Leverage)"
    return "Weakly Coupled / Localized Context Signal"


def run_multiscale_experiments(
    study_area: StudyAreaConfig = DEFAULT_STUDY_AREA,
    cfg: ModelConfig = DEFAULT_MODEL_CONFIG,
    epochs: int = 120,
    processed_dir: Path = PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict:
    """Run controlled multi-scale & orthogonal modality experiments and synthesize hypotheses."""
    models_dir.mkdir(parents=True, exist_ok=True)
    grid_wgs84, _ = load_h3_grid(processed_dir)
    hex_features = pd.read_parquet(processed_dir / "hex_features.parquet").sort_values("node_idx")
    hex_context = pd.read_parquet(processed_dir / "hex_graph_context.parquet").sort_values("node_idx")
    data = torch.load(processed_dir / "hetero_graph.pt", weights_only=False)

    core_mask = grid_wgs84["is_core"].values.astype(bool)
    core_grid = grid_wgs84[core_mask].reset_index(drop=True)
    core_feats = hex_features[core_mask].reset_index(drop=True)
    core_ctx = hex_context[core_mask].reset_index(drop=True)
    lats = core_grid["lat"].values
    lons = core_grid["lon"].values

    h3_to_core = {cell: i for i, cell in enumerate(core_grid["h3_index"].tolist())}
    landmark_core_idx = {
        lm.id: h3_to_core[h3.latlng_to_cell(lm.lat, lm.lon, study_area.h3_res)]
        for lm in DC_LANDMARKS
        if h3.latlng_to_cell(lm.lat, lm.lon, study_area.h3_res) in h3_to_core
    }

    primary_tract_core = data["hex"].primary_tract_idx.numpy()[core_mask]
    tract_span_core = data["hex"].primary_tract_hex_span.numpy()[core_mask]

    # 1. Model-agnostic Cross-Modal Predictability Matrix under Geographic Block CV
    logger.info("Computing Spatial-Block-CV Cross-Modal Predictability Matrix (OSM, Terrain, Census, Null)...")
    cross_modal_r2 = compute_cross_modal_predictability(data, core_grid, seed=cfg.seed)
    for src, row in cross_modal_r2.items():
        logger.info("  Predict from %-12s -> %s", src, row)

    hex_neighbor_target = _compute_hex_neighbor_target(data)

    # 2. Train controlled ablation variants
    specs: list[tuple[str, bool, CensusMode, bool]] = [
        ("osm_only", False, "none", False),
        ("osm_terrain", True, "none", False),
        ("osm_census_hier", False, "hierarchical", False),
        ("osm_census_naive", False, "naive_flat", False),
        ("full_multimodal", True, "hierarchical", False),
        ("full_plus_null", True, "hierarchical", True),
    ]

    variant_results: dict[str, dict] = {}
    embeddings_core: dict[str, np.ndarray] = {}
    gates_core: dict[str, np.ndarray] = {}
    modality_lists: dict[str, list[str]] = {}

    for v_name, use_t, c_mode, use_n in specs:
        logger.info("=== Training variant: %s (terrain=%s, census=%s, null=%s) ===", v_name, use_t, c_mode, use_n)
        z_all, g_all, mod_names, elapsed, last_m = _train_variant(
            name=v_name,
            data=data,
            hex_neighbor_target=hex_neighbor_target,
            use_terrain=use_t,
            census_mode=c_mode,
            use_null_control=use_n,
            cfg=cfg,
            epochs=epochs,
        )
        z_c = z_all[core_mask]
        g_c = g_all[core_mask]
        embeddings_core[v_name] = z_c
        gates_core[v_name] = g_c
        modality_lists[v_name] = mod_names

        eval_res = _eval_embedding_space(
            v_name, z_c, lats, lons, landmark_core_idx, cfg.num_clusters, cfg.seed
        )
        tract_res = compute_within_tract_metrics(z_c, primary_tract_core, tract_span_core, min_span=8)

        variant_results[v_name] = {
            "modalities": mod_names,
            "train_seconds": round(elapsed, 2),
            "mean_gates": {m: round(float(g_c[:, j].mean()), 4) for j, m in enumerate(mod_names)},
            "std_gates": {m: round(float(g_c[:, j].std()), 4) for j, m in enumerate(mod_names)},
            "evaluation": eval_res,
            "coarse_tract_scale_metrics": tract_res,
            "final_losses": {k: round(v, 4) for k, v in last_m.items()},
        }

        if v_name == "full_multimodal":
            np.save(models_dir / "embeddings_multimodal.npy", z_all)
            np.save(models_dir / "gates_multimodal.npy", g_all)
        elif v_name == "osm_census_naive":
            np.save(models_dir / "embeddings_census_naive.npy", z_all)

    # 3. Compute per-hex distant-twin shift attribution vs. osm_only
    logger.info("Computing per-hex distant-twin shift attribution...")
    shift_terrain = compute_topk_twin_shift(embeddings_core["osm_only"], embeddings_core["osm_terrain"], lats, lons)
    shift_census_hier = compute_topk_twin_shift(
        embeddings_core["osm_only"], embeddings_core["osm_census_hier"], lats, lons
    )
    shift_census_naive = compute_topk_twin_shift(
        embeddings_core["osm_only"], embeddings_core["osm_census_naive"], lats, lons
    )
    shift_full = compute_topk_twin_shift(embeddings_core["osm_only"], embeddings_core["full_multimodal"], lats, lons)

    np.save(models_dir / "twin_shift_terrain.npy", shift_terrain)
    np.save(models_dir / "twin_shift_census.npy", shift_census_hier)
    np.save(models_dir / "twin_shift_full.npy", shift_full)

    # 4. Correlate learned gates & twin shifts with interpretable geography to back out hypotheses
    full_gates = gates_core["full_multimodal"]  # columns: [osm, terrain, census]
    null_gates = gates_core["full_plus_null"]   # columns: [osm, terrain, census, null_control]

    def _top_feature_corrs(vec: np.ndarray) -> list[dict]:
        candidates = {
            "Elevation (m)": core_ctx["elev_mean_m"].values,
            "Slope (deg)": core_ctx["slope_mean_deg"].values,
            "Valley/Ridge TPI": np.abs(core_ctx["tpi_macro_m"].values),
            "Median Income ($k)": core_ctx["median_income_k"].values,
            "Building Age (yrs)": core_ctx["building_age_yrs"].values,
            "Renter Share": core_ctx["renter_share"].values,
            "Transit Commute": core_ctx["transit_commute_share"].values,
            "Rowhouse Share": core_ctx["rowhouse_share"].values,
            "Tract Hex Span (Scale)": core_ctx["primary_tract_hex_span"].values,
            "Building Footprint": core_feats["bldg_footprint_ratio"].values,
            "Forest Share": core_feats["lu_forest"].values,
            "Farmland Share": core_feats["lu_farmland"].values,
            "Water Share": core_feats["lu_water"].values,
        }
        corrs = []
        for label, arr in candidates.items():
            if np.std(arr) < 1e-8 or np.std(vec) < 1e-8:
                continue
            r = float(np.corrcoef(vec, arr)[0, 1])
            if np.isfinite(r):
                corrs.append({"feature": label, "pearson_r": round(r, 3)})
        corrs.sort(key=lambda d: abs(d["pearson_r"]), reverse=True)
        return corrs[:5]

    def _top_landmarks(vec: np.ndarray, top_n: int = 4) -> list[dict]:
        items = []
        for lm in DC_LANDMARKS:
            idx = landmark_core_idx.get(lm.id)
            if idx is not None:
                items.append({"id": lm.id, "name": lm.name, "value": round(float(vec[idx]), 4)})
        items.sort(key=lambda d: d["value"], reverse=True)
        return items[:top_n]

    # Build synthesized modality hypotheses
    terr_gate_mean = float(full_gates[:, 1].mean())
    cen_gate_mean = float(full_gates[:, 2].mean())
    null_gate_mean = float(null_gates[:, 3].mean())

    hypotheses = {
        "terrain": {
            "modality": "Physical Topography / Terrain (AWS Terrarium DEM)",
            "r2_predicted_from_osm": cross_modal_r2["osm"]["terrain"],
            "r2_predicting_osm": cross_modal_r2["terrain"]["osm"],
            "mean_learned_gate": round(terr_gate_mean, 4),
            "gate_std_across_dc": round(float(full_gates[:, 1].std()), 4),
            "mean_distant_twin_shift": round(float(shift_terrain.mean()), 4),
            "inferred_role": _classify_modality_role(
                cross_modal_r2["osm"]["terrain"],
                cross_modal_r2["terrain"]["osm"],
                terr_gate_mean,
                float(shift_terrain.mean()),
            ),
            "strongest_gate_drivers": _top_feature_corrs(full_gates[:, 1]),
            "strongest_shift_drivers": _top_feature_corrs(shift_terrain),
            "highest_gate_landmarks": _top_landmarks(full_gates[:, 1]),
            "highest_shift_landmarks": _top_landmarks(shift_terrain),
        },
        "census": {
            "modality": "US Census ACS 5-Year Socioeconomic & Housing (Hierarchical Tracts)",
            "r2_predicted_from_osm": cross_modal_r2["osm"]["census"],
            "r2_predicting_osm": cross_modal_r2["census"]["osm"],
            "mean_learned_gate": round(cen_gate_mean, 4),
            "gate_std_across_dc": round(float(full_gates[:, 2].std()), 4),
            "mean_distant_twin_shift": round(float(shift_census_hier.mean()), 4),
            "inferred_role": _classify_modality_role(
                cross_modal_r2["osm"]["census"],
                cross_modal_r2["census"]["osm"],
                cen_gate_mean,
                float(shift_census_hier.mean()),
            ),
            "strongest_gate_drivers": _top_feature_corrs(full_gates[:, 2]),
            "strongest_shift_drivers": _top_feature_corrs(shift_census_hier),
            "highest_gate_landmarks": _top_landmarks(full_gates[:, 2]),
            "highest_shift_landmarks": _top_landmarks(shift_census_hier),
        },
        "null_control": {
            "modality": "Spatially-Smooth Random Gaussian Field (Negative Control)",
            "r2_predicted_from_osm": cross_modal_r2["osm"]["null_control"],
            "r2_predicting_osm": cross_modal_r2["null_control"]["osm"],
            "mean_learned_gate_in_control_run": round(null_gate_mean, 4),
            "inferred_role": _classify_modality_role(
                cross_modal_r2["osm"]["null_control"],
                cross_modal_r2["null_control"]["osm"],
                null_gate_mean,
                0.0,
            ),
        },
    }

    # Multi-scale comparison summary (Question 1)
    hier_scale = variant_results["osm_census_hier"]["coarse_tract_scale_metrics"]
    naive_scale = variant_results["osm_census_naive"]["coarse_tract_scale_metrics"]
    osm_scale = variant_results["osm_only"]["coarse_tract_scale_metrics"]
    scale_comparison = {
        "question": "Hierarchical `tract` parent nodes with independent tract masking vs. Naive flat tract concatenation",
        "osm_only_within_coarse_tract_cos": osm_scale["mean_within_coarse_tract_cos"],
        "hierarchical_within_coarse_tract_cos": hier_scale["mean_within_coarse_tract_cos"],
        "naive_flat_within_coarse_tract_cos": naive_scale["mean_within_coarse_tract_cos"],
        "hierarchical_collapse_excess": hier_scale["coarse_tract_collapse_excess"],
        "naive_flat_collapse_excess": naive_scale["coarse_tract_collapse_excess"],
        "hierarchical_dist_sim_spearman": variant_results["osm_census_hier"]["evaluation"]["dist_sim_spearman"],
        "naive_flat_dist_sim_spearman": variant_results["osm_census_naive"]["evaluation"]["dist_sim_spearman"],
        "hierarchical_distant_twin_pct": variant_results["osm_census_hier"]["evaluation"]["mean_distant_twin_percentile"],
        "naive_flat_distant_twin_pct": variant_results["osm_census_naive"]["evaluation"]["mean_distant_twin_percentile"],
        "mean_twin_shift_hier_vs_naive": {
            "hier_shift_from_osm": round(float(shift_census_hier.mean()), 4),
            "naive_shift_from_osm": round(float(shift_census_naive.mean()), 4),
        },
    }

    report = {
        "cross_modal_spatial_block_r2": cross_modal_r2,
        "scale_comparison": scale_comparison,
        "hypotheses": hypotheses,
        "variants": variant_results,
    }
    report_path = models_dir / "modality_hypotheses.json"
    report_path.write_text(json.dumps(report, indent=2))
    logger.info("Saved full multi-scale & hypothesis report -> %s", report_path)
    return report
