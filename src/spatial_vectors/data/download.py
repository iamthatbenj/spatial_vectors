"""Reproducible download of Geofabrik OpenStreetMap PBF extracts for the DC metro."""

from __future__ import annotations

import logging
from pathlib import Path

import requests
from tqdm import tqdm

from spatial_vectors.config import DEFAULT_STUDY_AREA, RAW_DIR, StudyAreaConfig

logger = logging.getLogger(__name__)


def download_file(url: str, dest: Path, force: bool = False) -> Path:
    """Stream-download a remote file atomically to `dest`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000 and not force:
        logger.info("Using cached extract: %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
        return dest

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s -> %s", url, dest)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with (
            open(tmp_path, "wb") as fh,
            tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=dest.name,
            ) as pbar,
        ):
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
                    pbar.update(len(chunk))

    tmp_path.replace(dest)
    logger.info("Saved %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
    return dest


def download_osm_extracts(
    study_area: StudyAreaConfig = DEFAULT_STUDY_AREA,
    raw_dir: Path = RAW_DIR,
    force: bool = False,
) -> list[Path]:
    """Download DC, MD, and VA Geofabrik OSM PBF extracts."""
    paths: list[Path] = []
    for region_name, url in study_area.geofabrik_urls:
        dest = raw_dir / f"{region_name}-latest.osm.pbf"
        paths.append(download_file(url, dest, force=force))
    return paths
