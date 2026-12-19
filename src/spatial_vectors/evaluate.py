"""Evaluate HeteroGNN vs. Tabular Baseline on DC landmark probes and embedding health."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import h3
import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from spatial_vectors.config import (
    DC_LANDMARKS,
    DEFAULT_MODEL_CONFIG,
    DEFAULT_STUDY_AREA,
    DISSIMILAR_PROBE_PAIRS,
    MODELS_DIR,
    PROCESSED_DIR,
    SIMILAR_PROBE_PAIRS,
    ModelConfig,
    StudyAreaConfig,
)
from spatial_vectors.data.grid import load_h3_grid

logger = logging.getLogger(__name__)


def _haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _effective_rank(z: np.ndarray) -> float:
    """Roy & Vetterli effective rank (exp of singular-value Shannon entropy)."""
    zc = z - z.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(zc, full_matrices=False)
    p = s / np.maximum(s.sum(), 1e-12)
    p = p[p > 1e-12]
    return float(math.exp(-(p * np.log(p)).sum()))


def _eval_embedding_space(
    name: str,
    z_core: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    landmark_core_idx: dict[str, int],
    n_clusters: int,
    seed: int,
) -> dict:
    """Compute probe metrics, structural twin ranks, isotropy, and spatial-correlation stats."""
    # Ensure exact unit L2 norms
    norms = np.linalg.norm(z_core, axis=1, keepdims=True)
    z = z_core / np.maximum(norms, 1e-12)

    similar_results = []
    for a_id, b_id, desc in SIMILAR_PROBE_PAIRS:
        if a_id not in landmark_core_idx or b_id not in landmark_core_idx:
            continue
        ia, ib = landmark_core_idx[a_id], landmark_core_idx[b_id]
        sim_ab = float(z[ia] @ z[ib])
        dist_ab = float(_haversine_km(lats[ia], lons[ia], lats[ib], lons[ib]))

        # Compute percentile rank of B among all core cells at least 2 km away from A
        sims_from_a = z @ z[ia]
        dists_from_a = _haversine_km(lats[ia], lons[ia], lats, lons)
        far_mask = dists_from_a >= 2.0
        far_sims = sims_from_a[far_mask]
        pct_ab = float((far_sims < sim_ab).mean() * 100.0) if len(far_sims) > 0 else 0.0

        # Symmetric: rank of A from B
        sims_from_b = z @ z[ib]
        dists_from_b = _haversine_km(lats[ib], lons[ib], lats, lons)
        far_sims_b = sims_from_b[dists_from_b >= 2.0]
        pct_ba = float((far_sims_b < sim_ab).mean() * 100.0) if len(far_sims_b) > 0 else 0.0

        similar_results.append(
            {
                "pair": f"{a_id} <-> {b_id}",
                "description": desc,
                "distance_km": round(dist_ab, 2),
                "cosine_sim": round(sim_ab, 4),
                "mean_distant_percentile": round(0.5 * (pct_ab + pct_ba), 2),
            }
        )

    dissimilar_results = []
    for a_id, b_id, desc in DISSIMILAR_PROBE_PAIRS:
        if a_id not in landmark_core_idx or b_id not in landmark_core_idx:
            continue
        ia, ib = landmark_core_idx[a_id], landmark_core_idx[b_id]
        sim_ab = float(z[ia] @ z[ib])
        dist_ab = float(_haversine_km(lats[ia], lons[ia], lats[ib], lons[ib]))
        dissimilar_results.append(
            {
                "pair": f"{a_id} vs {b_id}",
                "description": desc,
                "distance_km": round(dist_ab, 2),
                "cosine_sim": round(sim_ab, 4),
            }
        )

    mean_sim = float(np.mean([r["cosine_sim"] for r in similar_results])) if similar_results else 0.0
    mean_dissim = float(np.mean([r["cosine_sim"] for r in dissimilar_results])) if dissimilar_results else 0.0
    mean_pct = float(np.mean([r["mean_distant_percentile"] for r in similar_results])) if similar_results else 0.0

    # Embedding health: effective rank (isotropy), distance-vs-similarity correlation, cluster silhouette
    eff_rank = _effective_rank(z)

    rng = np.random.default_rng(seed)
    n_pairs = min(20000, len(z) * 5)
    idx_u = rng.integers(0, len(z), size=n_pairs)
    idx_v = rng.integers(0, len(z), size=n_pairs)
    valid = idx_u != idx_v
    idx_u, idx_v = idx_u[valid], idx_v[valid]
    pair_dists = _haversine_km(lats[idx_u], lons[idx_u], lats[idx_v], lons[idx_v])
    pair_sims = np.sum(z[idx_u] * z[idx_v], axis=1)
    rho_dist_sim = float(spearmanr(pair_dists, pair_sims).statistic)

    # Local 1-ring vs distant similarity sanity check
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = km.fit_predict(z)
    sil = float(silhouette_score(z, labels, metric="cosine", sample_size=min(3000, len(z)), random_state=seed))

    return {
        "model": name,
        "mean_similar_probe_cos": round(mean_sim, 4),
        "mean_dissimilar_probe_cos": round(mean_dissim, 4),
        "contrast_gap": round(mean_sim - mean_dissim, 4),
        "mean_distant_twin_percentile": round(mean_pct, 2),
        "effective_rank": round(eff_rank, 2),
        "max_rank": int(z.shape[1]),
        "dist_sim_spearman": round(rho_dist_sim, 4),
        "kmeans_cosine_silhouette": round(sil, 4),
        "similar_probes": similar_results,
        "dissimilar_probes": dissimilar_results,
    }


def evaluate_embeddings(
    study_area: StudyAreaConfig = DEFAULT_STUDY_AREA,
    cfg: ModelConfig = DEFAULT_MODEL_CONFIG,
    processed_dir: Path = PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict:
    """Evaluate HeteroGNN and Tabular Baseline embeddings on DC landmark probes."""
    grid_wgs84, _ = load_h3_grid(processed_dir)
    z_hetero_all = np.load(models_dir / "embeddings_hetero.npy")
    z_base_all = np.load(models_dir / "embeddings_baseline.npy")

    core_mask = grid_wgs84["is_core"].values.astype(bool)
    core_grid = grid_wgs84[core_mask].reset_index(drop=True)
    z_hetero = z_hetero_all[core_mask]
    z_base = z_base_all[core_mask]

    h3_to_core = {cell: i for i, cell in enumerate(core_grid["h3_index"].tolist())}
    landmark_core_idx: dict[str, int] = {}
    for lm in DC_LANDMARKS:
        cell = h3.latlng_to_cell(lm.lat, lm.lon, study_area.h3_res)
        if cell in h3_to_core:
            landmark_core_idx[lm.id] = h3_to_core[cell]
        else:
            logger.warning("Landmark %s (%s) fell outside core H3 grid!", lm.id, cell)

    lats = core_grid["lat"].values
    lons = core_grid["lon"].values

    hetero_eval = _eval_embedding_space(
        "hetero_gnn", z_hetero, lats, lons, landmark_core_idx, cfg.num_clusters, cfg.seed
    )
    base_eval = _eval_embedding_space(
        "tabular_baseline", z_base, lats, lons, landmark_core_idx, cfg.num_clusters, cfg.seed
    )

    report = {
        "n_core_hexes": len(core_grid),
        "hetero_gnn": hetero_eval,
        "tabular_baseline": base_eval,
    }
    report_path = models_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2))

    logger.info("=== Evaluation Summary (HeteroGNN vs. Tabular Baseline) ===")
    logger.info(
        "  Similar probes mean cos : HeteroGNN=%.4f | Baseline=%.4f",
        hetero_eval["mean_similar_probe_cos"],
        base_eval["mean_similar_probe_cos"],
    )
    logger.info(
        "  Dissimilar probes cos   : HeteroGNN=%.4f | Baseline=%.4f",
        hetero_eval["mean_dissimilar_probe_cos"],
        base_eval["mean_dissimilar_probe_cos"],
    )
    logger.info(
        "  Contrast gap (Sim-Dis)  : HeteroGNN=%.4f | Baseline=%.4f",
        hetero_eval["contrast_gap"],
        base_eval["contrast_gap"],
    )
    logger.info(
        "  Distant twin percentile : HeteroGNN=%.1f%% | Baseline=%.1f%%",
        hetero_eval["mean_distant_twin_percentile"],
        base_eval["mean_distant_twin_percentile"],
    )
    logger.info(
        "  Effective rank (of %2d)  : HeteroGNN=%.1f | Baseline=%.1f",
        hetero_eval["max_rank"],
        hetero_eval["effective_rank"],
        base_eval["effective_rank"],
    )
    logger.info(
        "  Dist-vs-Sim Spearman    : HeteroGNN=%.4f | Baseline=%.4f",
        hetero_eval["dist_sim_spearman"],
        base_eval["dist_sim_spearman"],
    )
    logger.info(
        "  K-Means silhouette      : HeteroGNN=%.4f | Baseline=%.4f",
        hetero_eval["kmeans_cosine_silhouette"],
        base_eval["kmeans_cosine_silhouette"],
    )
    return report
