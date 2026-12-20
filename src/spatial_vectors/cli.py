"""Command-line interface for the Spatial Vectors pipeline."""

from __future__ import annotations

import argparse
import logging

from spatial_vectors.config import DEFAULT_MODEL_CONFIG, DEFAULT_STUDY_AREA, ModelConfig


def _configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="spatial-vectors",
        description="HeteroGNN spatial embeddings on OpenStreetMap vector data (DC metro)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download Geofabrik DC/MD/VA OSM PBF extracts")
    p_dl.add_argument("--force", action="store_true", help="Re-download existing extracts")

    sub.add_parser("extract", help="Build H3 + 5% halo grid and extract OSM vector layers")
    p_extra = sub.add_parser(
        "extract-extra",
        help="Fetch and extract orthogonal & multi-scale datasets (Terrarium DEM + Census ACS Tracts)",
    )
    p_extra.add_argument("--force", action="store_true", help="Re-download cached Census files")
    sub.add_parser("graph", help="Assemble PyTorch Geometric HeteroData graph")

    p_tr = sub.add_parser("train", help="Train Hetero-GraphMAE and tabular baseline models")
    p_tr.add_argument("--epochs", type=int, default=DEFAULT_MODEL_CONFIG.epochs)
    p_tr.add_argument("--baseline-epochs", type=int, default=DEFAULT_MODEL_CONFIG.baseline_epochs)

    sub.add_parser("evaluate", help="Evaluate DC landmark probes & embedding health")
    p_exp = sub.add_parser(
        "experiments",
        help="Run multi-scale ablation & orthogonal modality hypothesis-discovery suite",
    )
    p_exp.add_argument("--epochs", type=int, default=120)
    sub.add_parser("export", help="Export compact GeoJSON & embeddings bundle to web/data/")

    p_all = sub.add_parser("run-all", help="Run the full pipeline end to end")
    p_all.add_argument("--force-download", action="store_true")
    p_all.add_argument("--epochs", type=int, default=DEFAULT_MODEL_CONFIG.epochs)
    p_all.add_argument("--baseline-epochs", type=int, default=DEFAULT_MODEL_CONFIG.baseline_epochs)

    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    if args.command == "download":
        from spatial_vectors.data.download import download_osm_extracts

        download_osm_extracts(DEFAULT_STUDY_AREA, force=args.force)
    elif args.command == "extract":
        from spatial_vectors.data.features import extract_all_features
        from spatial_vectors.data.grid import build_h3_grid, save_h3_grid

        grid_wgs84, halo_metric = build_h3_grid(DEFAULT_STUDY_AREA)
        save_h3_grid(grid_wgs84, halo_metric)
        extract_all_features(DEFAULT_STUDY_AREA)
    elif args.command == "extract-extra":
        from spatial_vectors.data.census import extract_census_features
        from spatial_vectors.data.terrain import extract_terrain_features

        extract_terrain_features(DEFAULT_STUDY_AREA)
        extract_census_features(DEFAULT_STUDY_AREA, force_download=args.force)
    elif args.command == "graph":
        from spatial_vectors.graph.build import build_hetero_graph

        build_hetero_graph(DEFAULT_STUDY_AREA)
    elif args.command == "train":
        from spatial_vectors.train import train_models

        cfg = ModelConfig(epochs=args.epochs, baseline_epochs=args.baseline_epochs)
        train_models(cfg)
    elif args.command == "evaluate":
        from spatial_vectors.evaluate import evaluate_embeddings

        evaluate_embeddings(DEFAULT_STUDY_AREA, DEFAULT_MODEL_CONFIG)
    elif args.command == "experiments":
        from spatial_vectors.importance import run_multiscale_experiments

        run_multiscale_experiments(DEFAULT_STUDY_AREA, DEFAULT_MODEL_CONFIG, epochs=args.epochs)
    elif args.command == "export":
        from spatial_vectors.export import export_web_bundle

        export_web_bundle(DEFAULT_STUDY_AREA, DEFAULT_MODEL_CONFIG)
    elif args.command == "run-all":
        from spatial_vectors.data.download import download_osm_extracts
        from spatial_vectors.data.features import extract_all_features
        from spatial_vectors.data.grid import build_h3_grid, save_h3_grid
        from spatial_vectors.evaluate import evaluate_embeddings
        from spatial_vectors.export import export_web_bundle
        from spatial_vectors.graph.build import build_hetero_graph
        from spatial_vectors.train import train_models

        download_osm_extracts(DEFAULT_STUDY_AREA, force=args.force_download)
        grid_wgs84, halo_metric = build_h3_grid(DEFAULT_STUDY_AREA)
        save_h3_grid(grid_wgs84, halo_metric)
        extract_all_features(DEFAULT_STUDY_AREA)
        build_hetero_graph(DEFAULT_STUDY_AREA)
        cfg = ModelConfig(epochs=args.epochs, baseline_epochs=args.baseline_epochs)
        train_models(cfg)
        evaluate_embeddings(DEFAULT_STUDY_AREA, cfg)
        export_web_bundle(DEFAULT_STUDY_AREA, cfg)


if __name__ == "__main__":
    main()
