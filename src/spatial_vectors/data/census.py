"""Fetch and extract multi-scale US Census ACS 5-Year Tract features (TIGERweb + Census Reporter)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.errors import GEOSException

from spatial_vectors.config import DEFAULT_STUDY_AREA, PROCESSED_DIR, RAW_DIR, StudyAreaConfig
from spatial_vectors.data.grid import load_h3_grid

logger = logging.getLogger(__name__)

TIGERWEB_TRACTS_URL = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Tracts_Blocks/MapServer/0/query"
)
CENSUS_REPORTER_URL = "https://api.censusreporter.org/1.0/data/show/latest"
ACS_TABLES = ("B01003", "B19013", "B25003", "B25024", "B25035", "B08301", "B15003")

CENSUS_FEATURE_COLS: tuple[str, ...] = (
    "pop_density_log",
    "median_income_log",
    "renter_share",
    "sf_detached_share",
    "rowhouse_share",
    "multifamily_share",
    "building_age_yrs",
    "drive_alone_share",
    "transit_commute_share",
    "walk_commute_share",
    "wfh_share",
    "bachelors_plus_share",
    "log_tract_area_km2",
    "is_unpopulated",
)


def download_census_tracts(
    study_area: StudyAreaConfig = DEFAULT_STUDY_AREA,
    raw_dir: Path = RAW_DIR,
    force: bool = False,
) -> Path:
    """Download Census Tract polygons intersecting `study_area.extract_bbox` from TIGERweb."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / "census_tracts.geojson"
    if out_path.exists() and out_path.stat().st_size > 10_000 and not force:
        logger.info("Using cached Census tracts: %s", out_path.name)
        return out_path

    min_lon, min_lat, max_lon, max_lat = study_area.extract_bbox
    bbox_str = f"{min_lon},{min_lat},{max_lon},{max_lat}"

    features: list[dict] = []
    offset = 0
    page_size = 400
    session = requests.Session()

    logger.info("Fetching Census Tract geometries from TIGERweb for bbox %s...", bbox_str)
    while True:
        params = {
            "geometry": bbox_str,
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "GEOID,STATE,COUNTY,TRACT,NAME,AREALAND,AREAWATER",
            "returnGeometry": "true",
            "resultOffset": str(offset),
            "resultRecordCount": str(page_size),
            "f": "geojson",
        }
        resp = session.get(TIGERWEB_TRACTS_URL, params=params, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        page_feats = payload.get("features", [])
        if not page_feats:
            break
        features.extend(page_feats)
        logger.info("  Fetched %d tracts (offset=%d)...", len(features), offset)
        if len(page_feats) < page_size:
            break
        offset += page_size

    # Deduplicate by GEOID
    dedup = {}
    for feat in features:
        gid = feat.get("properties", {}).get("GEOID")
        if gid:
            dedup[gid] = feat
    fc = {"type": "FeatureCollection", "features": list(dedup.values())}
    out_path.write_text(json.dumps(fc))
    logger.info("Saved %d unique Census tracts -> %s", len(dedup), out_path)
    return out_path


def download_acs_tables(
    tracts_geojson: Path,
    raw_dir: Path = RAW_DIR,
    force: bool = False,
) -> Path:
    """Fetch ACS 5-Year socioeconomic, housing, and commute tables via Census Reporter (zero API key)."""
    out_path = raw_dir / "census_acs.json"
    if out_path.exists() and out_path.stat().st_size > 10_000 and not force:
        logger.info("Using cached ACS tables: %s", out_path.name)
        return out_path

    tracts_gdf = gpd.read_file(tracts_geojson)
    counties = sorted(
        {(str(s).zfill(2), str(c).zfill(3)) for s, c in zip(tracts_gdf["STATE"], tracts_gdf["COUNTY"], strict=True)}
    )
    logger.info("Fetching ACS 5-Year tables (%s) for %d counties via Census Reporter...", ",".join(ACS_TABLES), len(counties))

    all_data: dict[str, dict] = {}
    session = requests.Session()
    session.headers.update({"User-Agent": "spatial-vectors/0.1 (academic spatial GNN demo)"})
    table_str = ",".join(ACS_TABLES)

    for state, county in counties:
        url = f"{CENSUS_REPORTER_URL}?table_ids={table_str}&geo_ids=140|05000US{state}{county}"
        resp = session.get(url, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        county_data = payload.get("data", {})
        for full_geoid, tables in county_data.items():
            # Convert "14000US11001000101" -> "11001000101"
            short_geoid = full_geoid.split("US")[-1]
            all_data[short_geoid] = tables
        logger.info("  State %s County %s: %d tracts", state, county, len(county_data))

    out_path.write_text(json.dumps(all_data))
    logger.info("Saved ACS 5-Year data for %d tracts -> %s", len(all_data), out_path)
    return out_path


def _get_est(tables: dict, table_id: str, col_id: str) -> float | None:
    val = tables.get(table_id, {}).get("estimate", {}).get(col_id)
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if f < 0:  # Census sentinel values like -666666666
        return None
    return f


def extract_census_features(
    study_area: StudyAreaConfig = DEFAULT_STUDY_AREA,
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    force_download: bool = False,
) -> dict[str, Path]:
    """Build both hierarchical `tract` parent entities and area-weighted flat `hex_census` features."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    grid_wgs84, halo_metric = load_h3_grid(processed_dir)
    grid_metric = grid_wgs84[["node_idx", "geometry"]].to_crs(study_area.metric_crs)

    tracts_path = download_census_tracts(study_area, raw_dir=raw_dir, force=force_download)
    acs_path = download_acs_tables(tracts_path, raw_dir=raw_dir, force=force_download)

    tracts_gdf = gpd.read_file(tracts_path).to_crs(study_area.metric_crs)
    acs_data: dict[str, dict] = json.loads(acs_path.read_text())

    # Keep only tracts that actually intersect our H3 grid (core + outer halo)
    sj_grid = gpd.sjoin(tracts_gdf[["GEOID", "geometry"]], halo_metric[["node_idx", "geometry"]], how="inner", predicate="intersects")
    active_geoids = set(sj_grid["GEOID"].unique().tolist())
    tracts_gdf = tracts_gdf[tracts_gdf["GEOID"].isin(active_geoids)].reset_index(drop=True)

    rows = []
    for _, row in tracts_gdf.iterrows():
        gid = str(row["GEOID"])
        tables = acs_data.get(gid, {})
        area_km2 = max(float(row.geometry.area) / 1e6, 0.01)
        land_km2 = max(float(row.get("AREALAND") or 0.0) / 1e6, 0.01)

        pop = _get_est(tables, "B01003", "B01003001") or 0.0
        unpop = 1.0 if pop < 50.0 else 0.0
        pop_dens = pop / land_km2

        inc = _get_est(tables, "B19013", "B19013001")

        occ_tot = _get_est(tables, "B25003", "B25003001") or 0.0
        renter = _get_est(tables, "B25003", "B25003003") or 0.0
        renter_share = renter / occ_tot if occ_tot > 10 else np.nan

        units_tot = _get_est(tables, "B25024", "B25024001") or 0.0
        sf_det = _get_est(tables, "B25024", "B25024002") or 0.0
        sf_att = _get_est(tables, "B25024", "B25024003") or 0.0
        mf_10p = sum(
            (_get_est(tables, "B25024", c) or 0.0)
            for c in ("B25024007", "B25024008", "B25024009")
        )
        sf_det_share = sf_det / units_tot if units_tot > 10 else np.nan
        rowhouse_share = sf_att / units_tot if units_tot > 10 else np.nan
        mf_share = mf_10p / units_tot if units_tot > 10 else np.nan

        yr_built = _get_est(tables, "B25035", "B25035001")
        bldg_age = float(np.clip(2025.0 - yr_built, 0.0, 120.0)) if yr_built and yr_built > 1900 else np.nan

        comm_tot = _get_est(tables, "B08301", "B08301001") or 0.0
        drive = _get_est(tables, "B08301", "B08301003") or 0.0
        transit = _get_est(tables, "B08301", "B08301010") or 0.0
        walk = _get_est(tables, "B08301", "B08301019") or 0.0
        wfh = _get_est(tables, "B08301", "B08301021") or 0.0
        drive_share = drive / comm_tot if comm_tot > 10 else np.nan
        transit_share = transit / comm_tot if comm_tot > 10 else np.nan
        walk_share = walk / comm_tot if comm_tot > 10 else np.nan
        wfh_share = wfh / comm_tot if comm_tot > 10 else np.nan

        edu_tot = _get_est(tables, "B15003", "B15003001") or 0.0
        bach_p = sum(
            (_get_est(tables, "B15003", c) or 0.0)
            for c in ("B15003022", "B15003023", "B15003024", "B15003025")
        )
        bach_share = bach_p / edu_tot if edu_tot > 10 else np.nan

        rows.append(
            {
                "geoid": gid,
                "name": str(row.get("NAME") or gid),
                "state": str(row["STATE"]),
                "county": str(row["COUNTY"]),
                "area_km2": area_km2,
                "pop_density_log": float(np.log1p(pop_dens)),
                "median_income_log": float(np.log1p(inc)) if inc and inc > 0 else np.nan,
                "renter_share": renter_share,
                "sf_detached_share": sf_det_share,
                "rowhouse_share": rowhouse_share,
                "multifamily_share": mf_share,
                "building_age_yrs": bldg_age,
                "drive_alone_share": drive_share,
                "transit_commute_share": transit_share,
                "walk_commute_share": walk_share,
                "wfh_share": wfh_share,
                "bachelors_plus_share": bach_share,
                "log_tract_area_km2": float(np.log1p(area_km2)),
                "is_unpopulated": unpop,
                "geometry": row.geometry,
            }
        )

    tract_entities = gpd.GeoDataFrame(rows, crs=study_area.metric_crs).reset_index(drop=True)
    tract_entities["entity_idx"] = np.arange(len(tract_entities), dtype=np.int64)

    # Median-impute missing ACS values (primarily unpopulated parks/airports/monuments)
    for col in CENSUS_FEATURE_COLS:
        if tract_entities[col].isna().any():
            med = float(tract_entities[col].median())
            tract_entities[col] = tract_entities[col].fillna(med if np.isfinite(med) else 0.0)

    # Area-weighted projection onto every H3 hex (for naive-concat ablation & UI inspection)
    n_hex = len(grid_wgs84)
    joined = gpd.sjoin(
        grid_metric[["node_idx", "geometry"]],
        tract_entities[["entity_idx", "geometry"]],
        how="inner",
        predicate="intersects",
    )
    hex_geoms = grid_metric.set_index("node_idx").geometry
    tr_geoms = tract_entities.set_index("entity_idx").geometry

    inter_areas = []
    for h_idx, t_idx in zip(joined["node_idx"].values, joined["entity_idx"].values, strict=True):
        try:
            inter_areas.append(float(hex_geoms.iat[int(h_idx)].intersection(tr_geoms.iat[int(t_idx)]).area))
        except (GEOSException, ValueError):
            inter_areas.append(0.0)
    joined["inter_area"] = inter_areas
    joined = joined[joined["inter_area"] > 0.0]

    # Measure multi-scale mismatch: how many H3 hexes share each tract?
    hexes_per_tract = joined.groupby("entity_idx")["node_idx"].nunique()
    tract_entities["hex_span"] = (
        tract_entities["entity_idx"].map(hexes_per_tract).fillna(0).astype(np.int32)
    )

    tr_feat_mat = tract_entities[list(CENSUS_FEATURE_COLS)].values.astype(np.float64)
    hex_census_mat = np.zeros((n_hex, len(CENSUS_FEATURE_COLS)), dtype=np.float64)
    hex_weight_sum = np.zeros(n_hex, dtype=np.float64)
    primary_tract_idx = np.full(n_hex, -1, dtype=np.int64)
    primary_tract_area = np.zeros(n_hex, dtype=np.float64)

    for h_idx, t_idx, area in zip(
        joined["node_idx"].values,
        joined["entity_idx"].values,
        joined["inter_area"].values,
        strict=True,
    ):
        hi, ti = int(h_idx), int(t_idx)
        hex_census_mat[hi] += area * tr_feat_mat[ti]
        hex_weight_sum[hi] += area
        if area > primary_tract_area[hi]:
            primary_tract_area[hi] = area
            primary_tract_idx[hi] = ti

    valid = hex_weight_sum > 0
    hex_census_mat[valid] /= hex_weight_sum[valid, None]
    if (~valid).any():
        hex_census_mat[~valid] = np.median(hex_census_mat[valid], axis=0)

    hex_census_df = pd.DataFrame({"node_idx": grid_wgs84["node_idx"].values})
    hex_census_df["primary_tract_idx"] = primary_tract_idx
    hex_census_df["primary_tract_hex_span"] = np.where(
        primary_tract_idx >= 0,
        tract_entities["hex_span"].values[np.maximum(primary_tract_idx, 0)],
        1,
    )
    for j, col in enumerate(CENSUS_FEATURE_COLS):
        hex_census_df[col] = hex_census_mat[:, j].astype(np.float32)

    tract_out = processed_dir / "entities_tract.parquet"
    hex_out = processed_dir / "hex_census.parquet"
    tract_entities.to_parquet(tract_out, index=False)
    hex_census_df.to_parquet(hex_out, index=False)

    logger.info(
        "Saved %d Census tract entities -> %s (hex span: median=%d, p90=%d, max=%d hexes/tract)",
        len(tract_entities),
        tract_out,
        int(tract_entities["hex_span"].median()),
        int(np.percentile(tract_entities["hex_span"], 90)),
        int(tract_entities["hex_span"].max()),
    )
    return {"tracts": tract_out, "hex_census": hex_out}
