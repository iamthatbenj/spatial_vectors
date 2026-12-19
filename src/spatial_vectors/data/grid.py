"""H3 hexagonal grid generation with 3-ring outer study halo and 5% per-cell overlap halo."""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import h3
import pandas as pd
from shapely import affinity
from shapely.geometry import Polygon

from spatial_vectors.config import DEFAULT_STUDY_AREA, PROCESSED_DIR, StudyAreaConfig

logger = logging.getLogger(__name__)


def _cell_to_polygon_wgs84(cell: str) -> Polygon:
    """Convert an H3 cell index to a WGS84 Shapely Polygon (lon, lat vertex order)."""
    boundary_latlng = h3.cell_to_boundary(cell)
    coords = [(lon, lat) for lat, lon in boundary_latlng]
    coords.append(coords[0])
    return Polygon(coords)


def build_h3_grid(
    study_area: StudyAreaConfig = DEFAULT_STUDY_AREA,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Build the H3 grid (core + 3-ring outer halo) and its ~5%-expanded halo geometry frame.

    Returns:
        (grid_wgs84, halo_metric):
            - grid_wgs84: GeoDataFrame in EPSG:4326 with columns:
                ['node_idx', 'h3_index', 'is_core', 'lat', 'lon', 'area_km2', 'geometry']
            - halo_metric: GeoDataFrame in study_area.metric_crs where each cell polygon is
              scaled outward by (1 + cell_halo_fraction) around its centroid (~5% overlap into
              adjacent cells) to ensure unbroken vector-to-cell and cross-boundary connections.
    """
    min_lon, min_lat, max_lon, max_lat = study_area.core_bbox
    # h3.LatLngPoly expects (lat, lon) coordinate pairs
    outer_ring = [
        (min_lat, min_lon),
        (min_lat, max_lon),
        (max_lat, max_lon),
        (max_lat, min_lon),
    ]
    poly = h3.LatLngPoly(outer_ring)
    core_cells = set(h3.h3shape_to_cells(poly, study_area.h3_res))

    all_cells = set(core_cells)
    if study_area.outer_halo_rings > 0:
        for cell in core_cells:
            all_cells.update(h3.grid_disk(cell, study_area.outer_halo_rings))

    sorted_cells = sorted(all_cells)
    records = []
    for idx, cell in enumerate(sorted_cells):
        lat, lon = h3.cell_to_latlng(cell)
        records.append(
            {
                "node_idx": idx,
                "h3_index": cell,
                "is_core": cell in core_cells,
                "lat": lat,
                "lon": lon,
                "geometry": _cell_to_polygon_wgs84(cell),
            }
        )

    grid_wgs84 = gpd.GeoDataFrame(records, crs="EPSG:4326")
    grid_metric = grid_wgs84.to_crs(study_area.metric_crs)
    grid_wgs84["area_km2"] = grid_metric.geometry.area / 1e6

    scale_factor = 1.0 + study_area.cell_halo_fraction
    halo_geoms = [
        affinity.scale(geom, xfact=scale_factor, yfact=scale_factor, origin="centroid")
        for geom in grid_metric.geometry
    ]
    halo_metric = gpd.GeoDataFrame(
        {
            "node_idx": grid_wgs84["node_idx"].values,
            "h3_index": grid_wgs84["h3_index"].values,
            "is_core": grid_wgs84["is_core"].values,
        },
        geometry=halo_geoms,
        crs=study_area.metric_crs,
    )

    n_core = int(grid_wgs84["is_core"].sum())
    n_halo = len(grid_wgs84) - n_core
    logger.info(
        "Built H3 res-%d grid: %d core cells + %d outer-halo cells (%d total), %.0f%% cell halo",
        study_area.h3_res,
        n_core,
        n_halo,
        len(grid_wgs84),
        study_area.cell_halo_fraction * 100,
    )
    return grid_wgs84, halo_metric


def save_h3_grid(
    grid_wgs84: gpd.GeoDataFrame,
    halo_metric: gpd.GeoDataFrame,
    processed_dir: Path = PROCESSED_DIR,
) -> tuple[Path, Path]:
    """Persist the H3 grid and ~5% halo polygons as GeoParquet."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    grid_path = processed_dir / "h3_grid.parquet"
    halo_path = processed_dir / "h3_halo_metric.parquet"
    grid_wgs84.to_parquet(grid_path, index=False)
    halo_metric.to_parquet(halo_path, index=False)
    return grid_path, halo_path


def load_h3_grid(
    processed_dir: Path = PROCESSED_DIR,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Load persisted H3 grid (EPSG:4326) and halo polygons (metric CRS)."""
    grid_wgs84 = gpd.read_parquet(processed_dir / "h3_grid.parquet")
    halo_metric = gpd.read_parquet(processed_dir / "h3_halo_metric.parquet")
    return grid_wgs84, halo_metric


def build_h3_adjacency_pairs(grid_wgs84: gpd.GeoDataFrame) -> pd.DataFrame:
    """Return all directed H3 1-ring spatial neighbor pairs (src_idx, dst_idx) inside the grid."""
    cell_to_idx = dict(zip(grid_wgs84["h3_index"], grid_wgs84["node_idx"], strict=True))
    rows: list[tuple[int, int]] = []
    for cell, src_idx in cell_to_idx.items():
        for nbr in h3.grid_ring(cell, 1):
            dst_idx = cell_to_idx.get(nbr)
            if dst_idx is not None:
                rows.append((src_idx, dst_idx))
    return pd.DataFrame(rows, columns=["src_idx", "dst_idx"])
