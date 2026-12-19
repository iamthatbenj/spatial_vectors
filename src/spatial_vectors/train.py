"""Train the 3-layer SpatialHeteroGraphMAE and matched non-graph tabular baseline."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from spatial_vectors.config import DEFAULT_MODEL_CONFIG, MODELS_DIR, PROCESSED_DIR, ModelConfig
from spatial_vectors.models.baseline import TabularHexAutoencoder
from spatial_vectors.models.hetero_gnn import SpatialHeteroGraphMAE

logger = logging.getLogger(__name__)


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _compute_hex_neighbor_target(data) -> torch.Tensor:
    """Compute barrier-aware 1-hop neighbor mean `hex` features as an auxiliary context target."""
    x = data["hex"].x
    n = x.shape[0]
    edge_index = data["hex", "adjacent", "hex"].edge_index
    edge_attr = data["hex", "adjacent", "hex"].edge_attr
    src, dst = edge_index[0], edge_index[1]

    # Downweight unbridged water barriers so context targets respect physical barriers
    is_barrier = edge_attr[:, 4] > 0.5
    weights = torch.where(is_barrier, torch.full_like(edge_attr[:, 0], 0.2), torch.ones_like(edge_attr[:, 0]))
    # Boost shared road/rail corridors slightly
    weights = weights + 0.5 * edge_attr[:, 2] + 0.5 * edge_attr[:, 3]

    agg = torch.zeros_like(x)
    w_sum = torch.zeros(n, 1, dtype=x.dtype, device=x.device)
    agg.index_add_(0, dst, x[src] * weights.unsqueeze(-1))
    w_sum.index_add_(0, dst, weights.unsqueeze(-1))
    return agg / w_sum.clamp(min=1e-6)


def train_models(
    cfg: ModelConfig = DEFAULT_MODEL_CONFIG,
    processed_dir: Path = PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Path]:
    """Train both HeteroGNN and tabular baseline models and export L2-normalized embeddings."""
    models_dir.mkdir(parents=True, exist_ok=True)
    _seed_everything(cfg.seed)

    graph_path = processed_dir / "hetero_graph.pt"
    if not graph_path.exists():
        raise FileNotFoundError(f"Graph not found at {graph_path}. Run `graph` step first.")

    data = torch.load(graph_path, weights_only=False)
    in_dims = {nt: int(data[nt].x.shape[1]) for nt in data.node_types}
    edge_types = [et for et in data.edge_types if data[et].edge_index.numel() > 0]

    # Precompute 1-hop context target for Hetero-GraphMAE
    hex_neighbor_target = _compute_hex_neighbor_target(data)

    # 1. Train Hybrid Hetero-GraphMAE
    logger.info(
        "Training SpatialHeteroGraphMAE (layers=%d, hidden=%d, embed=%d, epochs=%d)...",
        cfg.num_layers,
        cfg.hidden_dim,
        cfg.embed_dim,
        cfg.epochs,
    )
    hetero_model = SpatialHeteroGraphMAE(
        in_dims=in_dims,
        edge_types=edge_types,
        hidden_dim=cfg.hidden_dim,
        embed_dim=cfg.embed_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        hex_edge_dim=int(data["hex", "adjacent", "hex"].edge_attr.shape[1]),
    )
    opt = torch.optim.AdamW(hetero_model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.05)

    t0 = time.perf_counter()
    hetero_history: list[dict[str, float]] = []
    hetero_model.train()
    for epoch in range(1, cfg.epochs + 1):
        opt.zero_grad()
        loss, metrics = hetero_model.forward_loss(
            data,
            hex_neighbor_target=hex_neighbor_target,
            mask_rate=cfg.mask_rate,
            cosine_gamma=cfg.cosine_gamma,
            vicreg_var_weight=cfg.vicreg_var_weight,
            vicreg_cov_weight=cfg.vicreg_cov_weight,
            uniformity_weight=cfg.uniformity_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(hetero_model.parameters(), max_norm=2.0)
        opt.step()
        scheduler.step()
        hetero_history.append({"epoch": epoch, **metrics})
        if epoch == 1 or epoch % 20 == 0 or epoch == cfg.epochs:
            logger.info(
                "  [HeteroGNN] Epoch %3d/%d | total=%.4f mae_hex=%.4f ctx=%.4f vicreg=%.4f unif=%.4f",
                epoch,
                cfg.epochs,
                metrics["total"],
                metrics["mae_hex"],
                metrics["ctx"],
                metrics["vicreg"],
                metrics["unif"],
            )

    hetero_elapsed = time.perf_counter() - t0
    z_hetero = hetero_model.encode(data).cpu().numpy().astype(np.float32)
    logger.info("HeteroGNN trained in %.1fs -> embeddings shape %s", hetero_elapsed, z_hetero.shape)

    # 2. Train matched non-graph tabular baseline
    logger.info("Training TabularHexAutoencoder baseline (epochs=%d)...", cfg.baseline_epochs)
    _seed_everything(cfg.seed)
    baseline_model = TabularHexAutoencoder(
        in_dim=in_dims["hex"],
        hidden_dim=cfg.hidden_dim,
        embed_dim=cfg.embed_dim,
        dropout=cfg.dropout,
    )
    b_opt = torch.optim.AdamW(
        baseline_model.parameters(), lr=cfg.baseline_lr, weight_decay=cfg.weight_decay
    )
    b_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        b_opt, T_max=cfg.baseline_epochs, eta_min=cfg.baseline_lr * 0.05
    )

    x_hex = data["hex"].x
    is_core = data["hex"].is_core
    b_history: list[dict[str, float]] = []
    t1 = time.perf_counter()
    baseline_model.train()
    for epoch in range(1, cfg.baseline_epochs + 1):
        b_opt.zero_grad()
        loss, metrics = baseline_model.forward_loss(
            x_hex,
            is_core=is_core,
            cosine_gamma=cfg.cosine_gamma,
            vicreg_var_weight=cfg.vicreg_var_weight,
            vicreg_cov_weight=cfg.vicreg_cov_weight,
            uniformity_weight=cfg.uniformity_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(baseline_model.parameters(), max_norm=2.0)
        b_opt.step()
        b_sched.step()
        b_history.append({"epoch": epoch, **metrics})
        if epoch == 1 or epoch % 30 == 0 or epoch == cfg.baseline_epochs:
            logger.info(
                "  [Baseline ] Epoch %3d/%d | total=%.4f recon=%.4f vicreg=%.4f unif=%.4f",
                epoch,
                cfg.baseline_epochs,
                metrics["total"],
                metrics["recon"],
                metrics["vicreg"],
                metrics["unif"],
            )

    baseline_elapsed = time.perf_counter() - t1
    z_baseline = baseline_model.encode(x_hex).cpu().numpy().astype(np.float32)
    logger.info("Baseline trained in %.1fs -> embeddings shape %s", baseline_elapsed, z_baseline.shape)

    outputs = {
        "hetero_ckpt": models_dir / "hetero_gnn.pt",
        "baseline_ckpt": models_dir / "baseline_ae.pt",
        "hetero_emb": models_dir / "embeddings_hetero.npy",
        "baseline_emb": models_dir / "embeddings_baseline.npy",
        "history": models_dir / "training_history.json",
    }
    torch.save(hetero_model.state_dict(), outputs["hetero_ckpt"])
    torch.save(baseline_model.state_dict(), outputs["baseline_ckpt"])
    np.save(outputs["hetero_emb"], z_hetero)
    np.save(outputs["baseline_emb"], z_baseline)
    outputs["history"].write_text(
        json.dumps(
            {
                "hetero_seconds": round(hetero_elapsed, 2),
                "baseline_seconds": round(baseline_elapsed, 2),
                "hetero": hetero_history,
                "baseline": b_history,
            },
            indent=2,
        )
    )
    return outputs
