"""Fetch and extract multi-scale terrain/topography features from AWS Terrarium DEM tiles."""

from __future__ import annotations

import logging
import math
from io import BytesIO
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import requests
from PIL import Image

from spatial_vectors.config import DEFAULT_STUDY_AREA, PROCESSED_DIR, RAW_DIR, StudyAreaConfig
from spatial_vectors.data.grid import load_h3_grid

logger = logging.getLogger(__name__)

TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"

TERRAIN_FEATURE_COLS: tuple[str, ...] = (
    "elev_mean_m",
    "elev_std_m",
    "elev_range_m",
    "slope_mean_deg",
    "slope_p90_deg",
    "tpi_local_m",
    "tpi_macro_m",
    "low_lying_share",
)


def _lonlat_to_tile(lon: float, lat: float, zoom: int) -> tuple[int, int]:
    n = 2**zoom
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return x, y


def _tile_to_lonlat(x: float, y: float, zoom: int) -> tuple[float, float]:
    n = 2**zoom
    lon = x / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n)))
    lat = math.degrees(lat_rad)
    return lon, lat


def _lonlat_to_pixel_frac(
    lon: np.ndarray, lat: np.ndarray, zoom: int, x_min: int, y_min: int
) -> tuple[np.ndarray, np.ndarray]:
    n = float(2**zoom)
    tx = (lon + 180.0) / 360.0 * n
    lat_rad = np.radians(lat)
    ty = (1.0 - np.arcsinh(np.tan(lat_rad)) / math.pi) / 2.0 * n
    px = (tx - x_min) * 256.0
    py = (ty - y_min) * 256.0
    return px, py


def download_terrarium_tiles(
    study_area: StudyAreaConfig = DEFAULT_STUDY_AREA,
    raw_dir: Path = RAW_DIR,
    zoom: int = 11,
) -> tuple[np.ndarray, int, int, int]:
    """Download & stitch AWS Terrarium DEM tiles covering `study_area.extract_bbox`.

    At zoom 11 (~55 m pixel spacing at DC latitude), ~20 tiles cover the entire 60x60 km box.
    Returns (elevation_m_2d, x_min, y_min, zoom).
    """
    min_lon, min_lat, max_lon, max_lat = study_area.extract_bbox
    x_min, y_min = _lonlat_to_tile(min_lon, max_lat, zoom)
    x_max, y_max = _lonlat_to_tile(max_lon, min_lat, zoom)

    tile_dir = raw_dir / "terrarium" / f"z{zoom}"
    tile_dir.mkdir(parents=True, exist_ok=True)

    nx = x_max - x_min + 1
    ny = y_max - y_min + 1
    mosaic = np.zeros((ny * 256, nx * 256), dtype=np.float32)

    logger.info(
        "Fetching %d Terrarium DEM tiles (z=%d, x=%d..%d, y=%d..%d)...",
        nx * ny,
        zoom,
        x_min,
        x_max,
        y_min,
        y_max,
    )
    session = requests.Session()
    for ty in range(y_min, y_max + 1):
        for tx in range(x_min, x_max + 1):
            cache_path = tile_dir / f"{tx}_{ty}.png"
            if cache_path.exists() and cache_path.stat().st_size > 100:
                img_bytes = cache_path.read_bytes()
            else:
                url = TERRARIUM_URL.format(z=zoom, x=tx, y=ty)
                resp = session.get(url, timeout=30)
                resp.raise_for_status()
                img_bytes = resp.content
                cache_path.write_bytes(img_bytes)

            arr = np.asarray(Image.open(BytesIO(img_bytes)).convert("RGB"), dtype=np.float32)
            elev = (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0
            row0 = (ty - y_min) * 256
            col0 = (tx - x_min) * 256
            mosaic[row0 : row0 + 256, col0 : col0 + 256] = elev

    return mosaic, x_min, y_min, zoom


def extract_terrain_features(
    study_area: StudyAreaConfig = DEFAULT_STUDY_AREA,
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    zoom: int = 11,
) -> Path:
    """Compute per-H3 elevation, ruggedness, slope, and local/macro TPI features."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    grid_wgs84, _ = load_h3_grid(processed_dir)

    elev_m, x_min, y_min, zoom = download_terrarium_tiles(study_area, raw_dir=raw_dir, zoom=zoom)

    # Pixel spacing in meters at study center latitude (~38.95 deg)
    center_lat = 0.5 * (study_area.min_lat + study_area.max_lat)
    meters_per_px = (156543.03392 * math.cos(math.radians(center_lat))) / (2**zoom)
    gy, gx = np.gradient(elev_m, meters_per_px, meters_per_px)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)

    h, w = elev_m.shape
    n_hex = len(grid_wgs84)

    elev_mean = np.zeros(n_hex, dtype=np.float64)
    elev_std = np.zeros(n_hex, dtype=np.float64)
    elev_range = np.zeros(n_hex, dtype=np.float64)
    slope_mean = np.zeros(n_hex, dtype=np.float64)
    slope_p90 = np.zeros(n_hex, dtype=np.float64)
    low_lying = np.zeros(n_hex, dtype=np.float64)

    # Sample every DEM pixel falling inside each H3 cell's bounding box (fast & exact)
    # Build pixel grid lon/lat vectors once for exact H3 assignment via sampling
    for i in range(n_hex):
        poly = grid_wgs84.geometry.iloc[i]
        minx, miny, maxx, maxy = poly.bounds
        px0, py0 = _lonlat_to_pixel_frac(np.array([minx, maxx]), np.array([maxy, miny]), zoom, x_min, y_min)
        c0 = max(0, math.floor(px0[0]))
        c1 = min(w - 1, math.ceil(px0[1]))
        r0 = max(0, math.floor(py0[0]))
        r1 = min(h - 1, math.ceil(py0[1]))

        patch_e = elev_m[r0 : r1 + 1, c0 : c1 + 1]
        patch_s = slope_deg[r0 : r1 + 1, c0 : c1 + 1]
        if patch_e.size == 0:
            continue
        elev_mean[i] = float(patch_e.mean())
        elev_std[i] = float(patch_e.std())
        elev_range[i] = float(patch_e.max() - patch_e.min())
        slope_mean[i] = float(patch_s.mean())
        slope_p90[i] = float(np.percentile(patch_s, 90))
        low_lying[i] = float((patch_e < 15.0).mean())

    # Local (1-ring) and Macro (3-ring) Topographic Position Index:
    # positive = ridge/upland relative to surroundings, negative = valley/river gorge
    cell_to_idx = dict(zip(grid_wgs84["h3_index"], grid_wgs84["node_idx"], strict=True))
    tpi_local = np.zeros(n_hex, dtype=np.float64)
    tpi_macro = np.zeros(n_hex, dtype=np.float64)
    for cell, idx in cell_to_idx.items():
        r1_idxs = [cell_to_idx[c] for c in h3.grid_ring(cell, 1) if c in cell_to_idx]
        if r1_idxs:
            tpi_local[idx] = elev_mean[idx] - float(elev_mean[r1_idxs].mean())
        r3_idxs = [
            cell_to_idx[c]
            for c in h3.grid_disk(cell, 3)
            if c in cell_to_idx and c != cell
        ]
        if r3_idxs:
            tpi_macro[idx] = elev_mean[idx] - float(elev_mean[r3_idxs].mean())

    out_df = pd.DataFrame(
        {
            "node_idx": grid_wgs84["node_idx"].values,
            "elev_mean_m": elev_mean.astype(np.float32),
            "elev_std_m": elev_std.astype(np.float32),
            "elev_range_m": elev_range.astype(np.float32),
            "slope_mean_deg": slope_mean.astype(np.float32),
            "slope_p90_deg": slope_p90.astype(np.float32),
            "tpi_local_m": tpi_local.astype(np.float32),
            "tpi_macro_m": tpi_macro.astype(np.float32),
            "low_lying_share": low_lying.astype(np.float32),
        }
    )

    out_path = processed_dir / "hex_terrain.parquet"
    out_df.to_parquet(out_path, index=False)
    logger.info(
        "Saved terrain features -> %s (elev %.1f..%.1f m, mean slope %.2f deg)",
        out_path,
        float(elev_mean.min()),
        float(elev_mean.max()),
        float(slope_mean.mean()),
    )
    return out_path
