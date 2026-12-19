"""Extract continuous land-use and discrete vector entity layers from OSM PBF files."""

from __future__ import annotations

import logging
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import osmium
import pandas as pd
from shapely import wkb
from shapely.errors import GEOSException
from shapely.geometry import LineString, MultiLineString, Point, box
from shapely.ops import linemerge
from sklearn.cluster import DBSCAN, AgglomerativeClustering

from spatial_vectors.config import DEFAULT_STUDY_AREA, PROCESSED_DIR, RAW_DIR, StudyAreaConfig
from spatial_vectors.data.grid import load_h3_grid

logger = logging.getLogger(__name__)

LANDUSE_CLASSES: tuple[str, ...] = (
    "residential",
    "commercial",
    "retail",
    "industrial",
    "civic",
    "park",
    "forest",
    "farmland",
    "water",
)

POI_CATEGORIES: tuple[str, ...] = (
    "dining",
    "retail",
    "civic",
    "education",
    "healthcare",
    "park_culture",
    "office",
    "worship",
    "auto",
    "lodging",
)

MAJOR_ROAD_CLASSES: set[str] = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
}

LOCAL_ROAD_CLASSES: set[str] = {
    "tertiary",
    "tertiary_link",
    "residential",
    "unclassified",
    "living_street",
    "service",
}

PED_CYCLE_CLASSES: set[str] = {
    "pedestrian",
    "footway",
    "cycleway",
    "path",
    "bridleway",
    "steps",
}

ALL_ROAD_CLASSES: set[str] = MAJOR_ROAD_CLASSES | LOCAL_ROAD_CLASSES | PED_CYCLE_CLASSES

RAIL_CLASSES: set[str] = {"subway", "rail", "light_rail", "tram"}
IGNORED_RAIL_SERVICES: set[str] = {"yard", "siding", "spur", "crossover"}


def _classify_landuse(tags: osmium.osm.TagList) -> str | None:
    """Map OSM area tags to one of our 9 continuous land-use/land-cover classes."""
    lu = tags.get("landuse")
    nat = tags.get("natural")
    leis = tags.get("leisure")
    amen = tags.get("amenity")
    aero = tags.get("aeroway")

    if nat in {"water", "wetland"} or lu in {"reservoir", "basin"} or tags.get("waterway") == "riverbank":
        return "water"
    if lu in {"farmland", "farmyard", "meadow", "orchard", "vineyard", "pasture", "grass"} or nat == "grassland":
        return "farmland"
    if nat in {"wood", "scrub", "heath"} or lu == "forest":
        return "forest"
    if leis in {"park", "nature_reserve", "golf_course", "pitch", "recreation_ground", "garden", "common"} or lu in {
        "recreation_ground",
        "village_green",
        "allotments",
    }:
        return "park"
    if lu == "residential":
        return "residential"
    if lu == "retail":
        return "retail"
    if lu == "commercial":
        return "commercial"
    if lu in {"industrial", "railway", "quarry", "landfill", "construction", "brownfield", "military"} or aero in {
        "aerodrome",
        "apron",
        "runway",
        "helipad",
    }:
        return "industrial"
    if lu in {"civic_admin", "education", "religious", "cemetery", "institutional"} or amen in {
        "university",
        "college",
        "school",
        "hospital",
        "courthouse",
        "embassy",
        "townhall",
    }:
        return "civic"
    return None


def _classify_poi(tags: osmium.osm.TagList) -> tuple[str | None, bool]:
    """Map OSM tags to (poi_category, is_major_anchor)."""
    amen = tags.get("amenity")
    shop = tags.get("shop")
    tour = tags.get("tourism")
    leis = tags.get("leisure")
    office = tags.get("office")
    hc = tags.get("healthcare")
    hist = tags.get("historic")

    if amen in {
        "restaurant",
        "cafe",
        "bar",
        "pub",
        "fast_food",
        "food_court",
        "biergarten",
        "nightclub",
        "ice_cream",
    }:
        return "dining", False
    if shop:
        is_major = shop in {"mall", "department_store", "supermarket"}
        return "retail", is_major
    if amen in {"marketplace"}:
        return "retail", True
    if amen in {
        "townhall",
        "courthouse",
        "embassy",
        "police",
        "fire_station",
        "post_office",
        "library",
        "community_centre",
        "public_building",
    } or office == "government":
        is_major = amen in {"townhall", "courthouse", "embassy", "library"} or office == "government"
        return "civic", is_major
    if amen in {"university", "college", "school", "kindergarten", "childcare"}:
        is_major = amen in {"university", "college"}
        return "education", is_major
    if amen in {"hospital", "clinic", "doctors", "dentist", "pharmacy", "veterinary"} or hc:
        is_major = amen == "hospital" or hc == "hospital"
        return "healthcare", is_major
    if (
        tour in {"museum", "gallery", "attraction", "viewpoint", "zoo", "theme_park"}
        or amen in {"theatre", "cinema", "arts_centre"}
        or leis in {"stadium", "sports_centre", "marina", "park", "nature_reserve", "golf_course"}
        or hist in {"monument", "memorial", "castle", "fort", "battlefield"}
    ):
        is_major = (
            tour in {"museum", "zoo", "attraction"}
            or leis in {"stadium", "marina", "nature_reserve"}
            or amen in {"theatre", "arts_centre"}
        )
        return "park_culture", is_major
    if office or amen in {"bank", "conference_centre"}:
        return "office", office in {"company", "research", "association"}
    if amen in {"place_of_worship", "social_facility", "social_centre"}:
        return "worship", False
    if amen in {"fuel", "parking", "charging_station", "car_wash", "car_rental"}:
        return "auto", False
    if tour in {"hotel", "motel", "hostel", "guest_house"}:
        return "lodging", tour == "hotel"
    return None, False


def _parse_lanes(val: str | None, default: float = 2.0) -> float:
    if not val:
        return default
    try:
        return float(val.split(";")[0].strip())
    except ValueError:
        return default


class _DCVectorHandler(osmium.SimpleHandler):
    """Stream-extract bounded vector layers from Geofabrik OSM PBF files."""

    def __init__(self, bbox: tuple[float, float, float, float]) -> None:
        super().__init__()
        self.min_lon, self.min_lat, self.max_lon, self.max_lat = bbox
        self.clip_box = box(*bbox)
        self.wkbfab = osmium.geom.WKBFactory()

        self.seen_nodes: set[int] = set()
        self.seen_ways: set[int] = set()
        self.seen_areas: set[int] = set()

        self.transit_rows: list[dict] = []
        self.poi_rows: list[dict] = []
        self.road_rows: list[dict] = []
        self.rail_rows: list[dict] = []
        self.waterway_rows: list[dict] = []
        self.water_poly_rows: list[dict] = []
        self.landuse_rows: list[dict] = []
        self.building_rows: list[dict] = []

    def _in_bbox(self, lon: float, lat: float) -> bool:
        return self.min_lon <= lon <= self.max_lon and self.min_lat <= lat <= self.max_lat

    def node(self, n: osmium.osm.Node) -> None:
        if not n.tags or not n.location.valid():
            return
        lon, lat = n.location.lon, n.location.lat
        if not self._in_bbox(lon, lat):
            return
        if n.id in self.seen_nodes:
            return
        self.seen_nodes.add(n.id)

        tags = n.tags
        rw = tags.get("railway")
        pt = tags.get("public_transport")
        st = tags.get("station")
        if rw in {"station", "halt", "tram_stop"} or (pt == "station" and (rw or st or tags.get("subway") == "yes")):
            if st == "subway" or tags.get("subway") == "yes":
                t_type = "subway"
            elif rw == "tram_stop" or st == "light_rail" or tags.get("light_rail") == "yes":
                t_type = "light_rail"
            else:
                t_type = "commuter_rail"
            self.transit_rows.append(
                {
                    "osm_id": n.id,
                    "name": tags.get("name", ""),
                    "transit_type": t_type,
                    "lon": lon,
                    "lat": lat,
                }
            )

        poi_cat, is_major = _classify_poi(tags)
        if poi_cat is not None:
            self.poi_rows.append(
                {
                    "osm_id": n.id,
                    "category": poi_cat,
                    "is_major": is_major,
                    "name": tags.get("name", ""),
                    "lon": lon,
                    "lat": lat,
                }
            )

    def way(self, w: osmium.osm.Way) -> None:
        if not w.tags or len(w.nodes) < 2:
            return
        hw = w.tags.get("highway")
        rw = w.tags.get("railway")
        ww = w.tags.get("waterway")

        want_road = hw in ALL_ROAD_CLASSES
        want_rail = rw in RAIL_CLASSES and w.tags.get("service") not in IGNORED_RAIL_SERVICES
        want_waterway = ww in {"river", "stream", "canal"}
        if not (want_road or want_rail or want_waterway):
            return
        if w.id in self.seen_ways:
            return

        # Fast bbox pre-filter using node coordinates before WKB construction
        in_bounds = False
        for nd in w.nodes:
            if nd.location.valid() and self._in_bbox(nd.location.lon, nd.location.lat):
                in_bounds = True
                break
        if not in_bounds:
            return

        try:
            raw_wkb = self.wkbfab.create_linestring(w)
            geom = wkb.loads(raw_wkb, hex=True)
        except (RuntimeError, ValueError, GEOSException):
            return
        if geom.is_empty:
            return

        self.seen_ways.add(w.id)
        tags = w.tags
        if want_road:
            self.road_rows.append(
                {
                    "osm_id": w.id,
                    "highway": hw,
                    "name": tags.get("name", ""),
                    "ref": tags.get("ref", ""),
                    "oneway": tags.get("oneway") in {"yes", "1", "true"},
                    "bridge": tags.get("bridge") not in {None, "no"},
                    "tunnel": tags.get("tunnel") not in {None, "no"},
                    "lanes": _parse_lanes(tags.get("lanes"), default=2.0),
                    "geometry": geom,
                }
            )
        if want_rail:
            self.rail_rows.append(
                {
                    "osm_id": w.id,
                    "railway": rw,
                    "name": tags.get("name", ""),
                    "bridge": tags.get("bridge") not in {None, "no"},
                    "tunnel": tags.get("tunnel") not in {None, "no"},
                    "geometry": geom,
                }
            )
        if want_waterway:
            self.waterway_rows.append(
                {
                    "osm_id": w.id,
                    "waterway": ww,
                    "name": tags.get("name", ""),
                    "geometry": geom,
                }
            )

    def area(self, a: osmium.osm.Area) -> None:
        if not a.tags:
            return
        tags = a.tags
        is_bldg = tags.get("building") not in {None, "no"}
        lu_class = None if is_bldg else _classify_landuse(tags)
        poi_cat, is_major_poi = _classify_poi(tags)
        is_transit_area = tags.get("railway") == "station" or tags.get("public_transport") == "station"

        if not (is_bldg or lu_class is not None or poi_cat is not None or is_transit_area):
            return
        if a.id in self.seen_areas:
            return

        # Fast outer-ring vertex check before full multipolygon WKB build
        in_bounds = False
        try:
            for ring in a.outer_rings():
                for nd in ring:
                    if nd.location.valid() and self._in_bbox(nd.location.lon, nd.location.lat):
                        in_bounds = True
                        break
                if in_bounds:
                    break
        except (RuntimeError, ValueError):
            return
        if not in_bounds:
            return

        try:
            raw_wkb = self.wkbfab.create_multipolygon(a)
            geom = wkb.loads(raw_wkb, hex=True)
        except (RuntimeError, ValueError, GEOSException):
            return
        if geom.is_empty:
            return

        self.seen_areas.add(a.id)
        centroid = geom.centroid

        if is_bldg:
            # Approximate metric area at DC latitude (~38.9 deg):
            # 1 deg lat ~ 111,015 m, 1 deg lon ~ 86,430 m -> 1 deg^2 ~ 9.595e9 m^2
            cos_lat = math.cos(math.radians(centroid.y))
            approx_m2 = geom.area * (111132.0 * 111320.0 * cos_lat)
            if 10.0 <= approx_m2 <= 500_000.0:
                self.building_rows.append(
                    {
                        "lon": centroid.x,
                        "lat": centroid.y,
                        "area_m2": float(approx_m2),
                    }
                )
        if lu_class is not None:
            clipped = geom.intersection(self.clip_box)
            if not clipped.is_empty:
                self.landuse_rows.append(
                    {
                        "osm_id": a.id,
                        "lu_class": lu_class,
                        "name": tags.get("name", ""),
                        "geometry": clipped,
                    }
                )
                if lu_class == "water":
                    nat = tags.get("natural", "")
                    w_type = "wetland" if nat == "wetland" else (
                        "river_poly" if tags.get("water") == "river" or tags.get("waterway") == "riverbank" else "lake_pond"
                    )
                    self.water_poly_rows.append(
                        {
                            "osm_id": a.id,
                            "water_type": w_type,
                            "name": tags.get("name", ""),
                            "geometry": clipped,
                        }
                    )
        if poi_cat is not None and self._in_bbox(centroid.x, centroid.y):
            self.poi_rows.append(
                {
                    "osm_id": -a.id,
                    "category": poi_cat,
                    "is_major": is_major_poi,
                    "name": tags.get("name", ""),
                    "lon": centroid.x,
                    "lat": centroid.y,
                }
            )
        if is_transit_area and self._in_bbox(centroid.x, centroid.y):
            st = tags.get("station")
            t_type = "subway" if (st == "subway" or tags.get("subway") == "yes") else "commuter_rail"
            self.transit_rows.append(
                {
                    "osm_id": -a.id,
                    "name": tags.get("name", ""),
                    "transit_type": t_type,
                    "lon": centroid.x,
                    "lat": centroid.y,
                }
            )


def _split_line_chunks(line: LineString, max_len_m: float = 2000.0) -> list[LineString]:
    """Split a long LineString into roughly equal chunks of at most `max_len_m` meters."""
    total_len = line.length
    if total_len <= max_len_m:
        return [line]
    n_chunks = max(2, math.ceil(total_len / max_len_m))
    chunk_len = total_len / n_chunks
    chunks: list[LineString] = []
    for i in range(n_chunks):
        start_d = i * chunk_len
        end_d = min(total_len, (i + 1) * chunk_len)
        # Sample along the line to construct clean sub-linestring
        n_pts = max(2, math.ceil((end_d - start_d) / 150.0) + 1)
        dists = np.linspace(start_d, end_d, n_pts)
        pts = [line.interpolate(float(d)) for d in dists]
        if len(pts) >= 2:
            seg = LineString([(p.x, p.y) for p in pts])
            if seg.length > 5.0:
                chunks.append(seg)
    return chunks


def _build_transit_entities(transit_df: pd.DataFrame, metric_crs: str) -> gpd.GeoDataFrame:
    """Cluster nearby rail/Metro station stops (within 250 m) into canonical station entities."""
    if transit_df.empty:
        return gpd.GeoDataFrame(
            columns=["entity_idx", "name", "transit_type", "n_merged", "geometry"],
            crs=metric_crs,
        )
    gdf = gpd.GeoDataFrame(
        transit_df,
        geometry=gpd.points_from_xy(transit_df["lon"], transit_df["lat"]),
        crs="EPSG:4326",
    ).to_crs(metric_crs)

    coords = np.column_stack([gdf.geometry.x.values, gdf.geometry.y.values])
    if len(gdf) > 1:
        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=250.0,
            linkage="complete",
        )
        gdf["cluster_id"] = clustering.fit_predict(coords)
    else:
        gdf["cluster_id"] = 0

    priority = {"subway": 0, "commuter_rail": 1, "light_rail": 2}
    rows = []
    for cid, grp in gdf.groupby("cluster_id"):
        names = [n for n in grp["name"].tolist() if n]
        name = max(set(names), key=names.count) if names else f"Station {cid}"
        t_type = min(grp["transit_type"].tolist(), key=lambda x: priority.get(x, 9))
        cx = float(grp.geometry.x.mean())
        cy = float(grp.geometry.y.mean())
        rows.append(
            {
                "name": name,
                "transit_type": t_type,
                "n_merged": len(grp),
                "geometry": Point(cx, cy),
            }
        )
    out = gpd.GeoDataFrame(rows, crs=metric_crs).reset_index(drop=True)
    out["entity_idx"] = np.arange(len(out), dtype=np.int64)
    return out


def _build_road_corridor_entities(roads_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Aggregate major road ways into ~1.8 km corridor chunks for clean HeteroGNN road nodes."""
    major = roads_gdf[roads_gdf["highway"].isin(MAJOR_ROAD_CLASSES)].copy()
    if major.empty:
        return gpd.GeoDataFrame(
            columns=[
                "entity_idx",
                "road_class",
                "name",
                "is_bridge",
                "is_tunnel",
                "is_oneway",
                "lanes",
                "length_m",
                "sinuosity",
                "geometry",
            ],
            crs=roads_gdf.crs,
        )

    def _base_class(hw: str) -> str:
        return hw.replace("_link", "")

    major["road_class"] = major["highway"].map(_base_class)
    major["corridor_key"] = np.where(
        major["ref"].str.len() > 0,
        major["ref"],
        np.where(major["name"].str.len() > 0, major["name"], "unnamed"),
    )
    # Add coarse 4 km spatial bucket for unnamed segments so unrelated ramps don't merge
    centroids = major.geometry.centroid
    gx = (centroids.x // 4000).astype(int).astype(str)
    gy = (centroids.y // 4000).astype(int).astype(str)
    major["group_key"] = np.where(
        major["corridor_key"] == "unnamed",
        major["road_class"] + "_" + gx + "_" + gy,
        major["road_class"] + "_" + major["corridor_key"],
    )

    rows = []
    for _, grp in major.groupby("group_key"):
        road_class = grp["road_class"].iloc[0]
        name = grp["corridor_key"].iloc[0]
        is_bridge = float(grp["bridge"].mean())
        is_tunnel = float(grp["tunnel"].mean())
        is_oneway = float(grp["oneway"].mean())
        lanes = float(grp["lanes"].median())

        merged = linemerge(grp.geometry.tolist())
        lines: list[LineString] = []
        if isinstance(merged, LineString):
            lines = [merged]
        elif isinstance(merged, MultiLineString):
            lines = list(merged.geoms)
        else:
            lines = [g for g in grp.geometry.tolist() if isinstance(g, LineString)]

        for line in lines:
            if line.length < 80.0:
                continue
            for seg in _split_line_chunks(line, max_len_m=1800.0):
                p0 = Point(seg.coords[0])
                p1 = Point(seg.coords[-1])
                chord = max(p0.distance(p1), 1.0)
                sinuosity = min(seg.length / chord, 5.0)
                rows.append(
                    {
                        "road_class": road_class,
                        "name": name,
                        "is_bridge": is_bridge,
                        "is_tunnel": is_tunnel,
                        "is_oneway": is_oneway,
                        "lanes": lanes,
                        "length_m": float(seg.length),
                        "sinuosity": float(sinuosity),
                        "geometry": seg,
                    }
                )

    out = gpd.GeoDataFrame(rows, crs=roads_gdf.crs).reset_index(drop=True)
    out["entity_idx"] = np.arange(len(out), dtype=np.int64)
    return out


def _build_water_entities(
    water_polys: gpd.GeoDataFrame,
    waterways: gpd.GeoDataFrame,
    metric_crs: str,
) -> gpd.GeoDataFrame:
    """Create canonical water body & chunked river/stream corridor entities."""
    rows: list[dict] = []

    if not water_polys.empty:
        wp = water_polys.to_crs(metric_crs)
        wp["area_m2"] = wp.geometry.area
        wp = wp[wp["area_m2"] >= 4000.0]  # Keep meaningful ponds, lakes, wetlands, wide rivers
        for _, row in wp.iterrows():
            geom = row.geometry
            perim = float(geom.length)
            rows.append(
                {
                    "name": row["name"] or row["water_type"],
                    "water_type": row["water_type"],
                    "area_m2": float(row["area_m2"]),
                    "length_m": 0.0,
                    "perimeter_m": perim,
                    "geometry": geom,
                }
            )

    if not waterways.empty:
        ww = waterways.to_crs(metric_crs)
        ww["group_key"] = np.where(
            ww["name"].str.len() > 0,
            ww["waterway"] + "_" + ww["name"],
            ww["waterway"] + "_" + (ww.geometry.centroid.x // 3000).astype(int).astype(str)
            + "_" + (ww.geometry.centroid.y // 3000).astype(int).astype(str),
        )
        for _, grp in ww.groupby("group_key"):
            wtype = "major_river" if grp["waterway"].iloc[0] in {"river", "canal"} else "stream"
            name = grp["name"].iloc[0] or wtype
            merged = linemerge(grp.geometry.tolist())
            lines = (
                [merged]
                if isinstance(merged, LineString)
                else list(merged.geoms)
                if isinstance(merged, MultiLineString)
                else []
            )
            for line in lines:
                if line.length < 250.0:
                    continue
                for seg in _split_line_chunks(line, max_len_m=2200.0):
                    rows.append(
                        {
                            "name": name,
                            "water_type": wtype,
                            "area_m2": 0.0,
                            "length_m": float(seg.length),
                            "perimeter_m": float(seg.length),
                            "geometry": seg,
                        }
                    )

    out = gpd.GeoDataFrame(rows, crs=metric_crs).reset_index(drop=True)
    out["entity_idx"] = np.arange(len(out), dtype=np.int64)
    return out


def _build_poi_hub_entities(poi_df: pd.DataFrame, metric_crs: str) -> gpd.GeoDataFrame:
    """Cluster dense POIs into spatial activity hubs and retain major standalone anchors."""
    if poi_df.empty:
        return gpd.GeoDataFrame(
            columns=["entity_idx", "name", "poi_count", "is_major_anchor", "poi_entropy", "geometry"],
            crs=metric_crs,
        )

    gdf = gpd.GeoDataFrame(
        poi_df,
        geometry=gpd.points_from_xy(poi_df["lon"], poi_df["lat"]),
        crs="EPSG:4326",
    ).to_crs(metric_crs)

    coords = np.column_stack([gdf.geometry.x.values, gdf.geometry.y.values])
    # DBSCAN clusters local commercial/civic/dining activity hubs within 180 m
    db = DBSCAN(eps=180.0, min_samples=4, n_jobs=-1)
    labels = db.fit_predict(coords)
    gdf["cluster_id"] = labels

    rows: list[dict] = []

    def _summarize_group(grp: gpd.GeoDataFrame, fallback_name: str) -> dict:
        counts = grp["category"].value_counts()
        total = float(len(grp))
        shares = {f"share_{cat}": float(counts.get(cat, 0)) / total for cat in POI_CATEGORIES}
        probs = np.array([v for v in shares.values() if v > 0.0], dtype=np.float64)
        entropy = float(-(probs * np.log(probs)).sum() / math.log(len(POI_CATEGORIES))) if len(probs) > 1 else 0.0
        named = [n for n in grp.loc[grp["is_major"], "name"].tolist() if n]
        if not named:
            named = [n for n in grp["name"].tolist() if n]
        top_cat = counts.index[0]
        label_name = named[0] if named else f"{top_cat} hub ({fallback_name})"
        cx = float(grp.geometry.x.mean())
        cy = float(grp.geometry.y.mean())
        return {
            "name": label_name,
            "poi_count": len(grp),
            "is_major_anchor": float(grp["is_major"].any()),
            "poi_entropy": entropy,
            **shares,
            "geometry": Point(cx, cy),
        }

    # 1. Clustered activity hubs
    clustered = gdf[gdf["cluster_id"] >= 0]
    for cid, grp in clustered.groupby("cluster_id"):
        rows.append(_summarize_group(grp, f"c{cid}"))

    # 2. Standalone major anchors not absorbed into a cluster (universities, hospitals, parks, civic centers)
    noise_majors = gdf[(gdf["cluster_id"] == -1) & (gdf["is_major"])]
    if len(noise_majors) > 0:
        # Lightly merge duplicate major points within 250 m
        nm_coords = np.column_stack([noise_majors.geometry.x.values, noise_majors.geometry.y.values])
        if len(noise_majors) > 1:
            agg = AgglomerativeClustering(n_clusters=None, distance_threshold=250.0, linkage="complete")
            nm_labels = agg.fit_predict(nm_coords)
        else:
            nm_labels = np.array([0])
        noise_majors = noise_majors.copy()
        noise_majors["nm_id"] = nm_labels
        for nid, grp in noise_majors.groupby("nm_id"):
            rows.append(_summarize_group(grp, f"a{nid}"))

    out = gpd.GeoDataFrame(rows, crs=metric_crs).reset_index(drop=True)
    out["entity_idx"] = np.arange(len(out), dtype=np.int64)
    return out


def _compute_hex_features(
    grid_wgs84: gpd.GeoDataFrame,
    halo_metric: gpd.GeoDataFrame,
    landuse_gdf: gpd.GeoDataFrame,
    buildings_df: pd.DataFrame,
    roads_gdf: gpd.GeoDataFrame,
    rail_gdf: gpd.GeoDataFrame,
    waterways_gdf: gpd.GeoDataFrame,
    poi_df: pd.DataFrame,
    metric_crs: str,
) -> pd.DataFrame:
    """Compute continuous land-use shares, built form, street fabric, and POI densities per hex."""
    n_hex = len(grid_wgs84)
    grid_metric = grid_wgs84[["node_idx", "geometry"]].to_crs(metric_crs)
    hex_areas_m2 = grid_metric.geometry.area.values
    hex_areas_km2 = hex_areas_m2 / 1e6

    feats = pd.DataFrame({"node_idx": grid_wgs84["node_idx"].values})

    # 1. Continuous land-use area shares (clipped against exact H3 polygons)
    for cls in LANDUSE_CLASSES:
        feats[f"lu_{cls}"] = 0.0

    if not landuse_gdf.empty:
        lu_m = landuse_gdf[["lu_class", "geometry"]].to_crs(metric_crs).reset_index(drop=True)
        # Filter candidate pairs via spatial index before computing exact intersections
        joined = gpd.sjoin(grid_metric, lu_m, how="inner", predicate="intersects")
        if not joined.empty:
            hex_geoms = grid_metric.set_index("node_idx").geometry
            lu_geoms = lu_m.geometry
            inter_areas = []
            for idx_hex, idx_lu in zip(joined["node_idx"].values, joined["index_right"].values, strict=True):
                try:
                    inter_areas.append(hex_geoms.iat[idx_hex].intersection(lu_geoms.iloc[idx_lu]).area)
                except (GEOSException, ValueError):
                    inter_areas.append(0.0)
            joined["inter_area"] = inter_areas
            piv = (
                joined.groupby(["node_idx", "lu_class"])["inter_area"]
                .sum()
                .unstack(fill_value=0.0)
            )
            for cls in LANDUSE_CLASSES:
                if cls in piv.columns:
                    shares = np.zeros(n_hex, dtype=np.float64)
                    shares[piv.index.values] = piv[cls].values / hex_areas_m2[piv.index.values]
                    feats[f"lu_{cls}"] = np.clip(shares, 0.0, 1.0)

    lu_cols = [f"lu_{c}" for c in LANDUSE_CLASSES]
    lu_mat = feats[lu_cols].values
    lu_sum = lu_mat.sum(axis=1)
    # Normalize overlapping OSM polygons softly while preserving unclassified remainder
    over_mask = lu_sum > 1.0
    if np.any(over_mask):
        lu_mat[over_mask] = lu_mat[over_mask] / lu_sum[over_mask, None]
        for j, col in enumerate(lu_cols):
            feats[col] = lu_mat[:, j]
        lu_sum = lu_mat.sum(axis=1)
    feats["lu_unclassified"] = np.clip(1.0 - lu_sum, 0.0, 1.0)

    # Land-use diversity (Shannon entropy across classified + unclassified)
    full_lu = np.column_stack([feats[lu_cols].values, feats["lu_unclassified"].values])
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(full_lu > 1e-9, np.log(full_lu), 0.0)
    feats["lu_entropy"] = -(full_lu * log_p).sum(axis=1) / math.log(full_lu.shape[1])

    # 2. Built form (buildings)
    bldg_count = np.zeros(n_hex, dtype=np.float64)
    bldg_area = np.zeros(n_hex, dtype=np.float64)
    if not buildings_df.empty:
        bldg_gdf = gpd.GeoDataFrame(
            buildings_df[["area_m2"]],
            geometry=gpd.points_from_xy(buildings_df["lon"], buildings_df["lat"]),
            crs="EPSG:4326",
        ).to_crs(metric_crs)
        bj = gpd.sjoin(bldg_gdf, grid_metric, how="inner", predicate="within")
        if not bj.empty:
            grp = bj.groupby("node_idx")["area_m2"].agg(["count", "sum"])
            bldg_count[grp.index.values] = grp["count"].values
            bldg_area[grp.index.values] = grp["sum"].values

    feats["bldg_count_log"] = np.log1p(bldg_count / hex_areas_km2)
    feats["bldg_footprint_ratio"] = np.clip(bldg_area / hex_areas_m2, 0.0, 1.0)
    mean_bldg = np.where(bldg_count > 0, bldg_area / np.maximum(bldg_count, 1.0), 0.0)
    feats["bldg_mean_area_log"] = np.log1p(mean_bldg)

    # 3. Road, rail, and waterway density inside ~5%-halo hexes
    def _line_density_by_group(
        lines_gdf: gpd.GeoDataFrame,
        group_col: str | None,
        groups: list[str],
    ) -> dict[str, np.ndarray]:
        out = {g: np.zeros(n_hex, dtype=np.float64) for g in groups}
        if lines_gdf.empty:
            return out
        lm = (lines_gdf.to_crs(metric_crs) if lines_gdf.crs != metric_crs else lines_gdf).reset_index(drop=True)
        cols = [group_col, "geometry"] if group_col else ["geometry"]
        sj = gpd.sjoin(halo_metric[["node_idx", "geometry"]], lm[cols], how="inner", predicate="intersects")
        if sj.empty:
            return out
        halo_geoms = halo_metric.set_index("node_idx").geometry
        line_geoms = lm.geometry
        lengths_km = []
        for idx_hex, idx_ln in zip(sj["node_idx"].values, sj["index_right"].values, strict=True):
            try:
                lengths_km.append(halo_geoms.iat[idx_hex].intersection(line_geoms.iloc[idx_ln]).length / 1000.0)
            except (GEOSException, ValueError):
                lengths_km.append(0.0)
        sj["len_km"] = lengths_km
        if group_col:
            piv = sj.groupby(["node_idx", group_col])["len_km"].sum().unstack(fill_value=0.0)
            for g in groups:
                if g in piv.columns:
                    out[g][piv.index.values] = piv[g].values / hex_areas_km2[piv.index.values]
        else:
            s = sj.groupby("node_idx")["len_km"].sum()
            out[groups[0]][s.index.values] = s.values / hex_areas_km2[s.index.values]
        return out

    if not roads_gdf.empty:
        roads_cls = roads_gdf[["highway", "geometry"]].copy()

        def _road_bucket(hw: str) -> str:
            if hw in {"motorway", "motorway_link", "trunk", "trunk_link"}:
                return "motorway"
            if hw in {"primary", "primary_link"}:
                return "primary"
            if hw in {"secondary", "secondary_link"}:
                return "secondary"
            if hw in {"tertiary", "tertiary_link"}:
                return "tertiary"
            if hw in PED_CYCLE_CLASSES:
                return "ped_cycle"
            return "local"

        roads_cls["bucket"] = roads_cls["highway"].map(_road_bucket)
        road_dens = _line_density_by_group(
            roads_cls,
            "bucket",
            ["motorway", "primary", "secondary", "tertiary", "local", "ped_cycle"],
        )
    else:
        road_dens = {
            k: np.zeros(n_hex, dtype=np.float64)
            for k in ["motorway", "primary", "secondary", "tertiary", "local", "ped_cycle"]
        }

    for k, arr in road_dens.items():
        feats[f"road_{k}_log"] = np.log1p(arr)

    total_road = sum(road_dens.values())
    walkable_road = road_dens["local"] + road_dens["ped_cycle"]
    feats["road_walkable_ratio"] = np.where(total_road > 1e-6, walkable_road / total_road, 0.0)

    rail_dens = _line_density_by_group(rail_gdf, None, ["rail"])["rail"]
    feats["rail_density_log"] = np.log1p(rail_dens)

    ww_dens = _line_density_by_group(waterways_gdf, None, ["waterway"])["waterway"]
    feats["waterway_density_log"] = np.log1p(ww_dens)

    # 4. POI densities inside ~5%-halo hexes
    poi_counts = np.zeros((n_hex, len(POI_CATEGORIES)), dtype=np.float64)
    if not poi_df.empty:
        poi_gdf = gpd.GeoDataFrame(
            poi_df[["category"]],
            geometry=gpd.points_from_xy(poi_df["lon"], poi_df["lat"]),
            crs="EPSG:4326",
        ).to_crs(metric_crs)
        pj = gpd.sjoin(poi_gdf, halo_metric[["node_idx", "geometry"]], how="inner", predicate="within")
        if not pj.empty:
            piv = pj.groupby(["node_idx", "category"]).size().unstack(fill_value=0)
            for j, cat in enumerate(POI_CATEGORIES):
                if cat in piv.columns:
                    poi_counts[piv.index.values, j] = piv[cat].values

    poi_total = poi_counts.sum(axis=1)
    feats["poi_total_log"] = np.log1p(poi_total / hex_areas_km2)
    for j, cat in enumerate(POI_CATEGORIES):
        feats[f"poi_{cat}_log"] = np.log1p(poi_counts[:, j] / hex_areas_km2)

    with np.errstate(divide="ignore", invalid="ignore"):
        p_poi = np.where(poi_total[:, None] > 0, poi_counts / np.maximum(poi_total[:, None], 1.0), 0.0)
        log_p_poi = np.where(p_poi > 1e-9, np.log(p_poi), 0.0)
    feats["poi_entropy"] = -(p_poi * log_p_poi).sum(axis=1) / math.log(len(POI_CATEGORIES))

    return feats


def extract_all_features(
    study_area: StudyAreaConfig = DEFAULT_STUDY_AREA,
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, Path]:
    """Stream OSM PBFs, build continuous hex features & discrete entity GeoParquet tables."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    grid_wgs84, halo_metric = load_h3_grid(processed_dir)

    handler = _DCVectorHandler(study_area.extract_bbox)
    for region_name, _ in study_area.geofabrik_urls:
        pbf_path = raw_dir / f"{region_name}-latest.osm.pbf"
        if not pbf_path.exists():
            raise FileNotFoundError(f"Missing OSM extract: {pbf_path}. Run download first.")
        logger.info("Streaming OSM features from %s ...", pbf_path.name)
        handler.apply_file(str(pbf_path), locations=True, idx="flex_mem")

    logger.info(
        "Raw OSM extraction complete: %d transit stops, %d POIs, %d roads, %d rail ways, "
        "%d waterways, %d water polys, %d landuse polys, %d buildings",
        len(handler.transit_rows),
        len(handler.poi_rows),
        len(handler.road_rows),
        len(handler.rail_rows),
        len(handler.waterway_rows),
        len(handler.water_poly_rows),
        len(handler.landuse_rows),
        len(handler.building_rows),
    )

    transit_df = pd.DataFrame(handler.transit_rows)
    poi_df = pd.DataFrame(handler.poi_rows)
    buildings_df = pd.DataFrame(handler.building_rows)

    roads_gdf = (
        gpd.GeoDataFrame(handler.road_rows, crs="EPSG:4326").to_crs(study_area.metric_crs)
        if handler.road_rows
        else gpd.GeoDataFrame(columns=["highway", "name", "ref", "oneway", "bridge", "tunnel", "lanes", "geometry"], crs=study_area.metric_crs)
    )
    rail_gdf = (
        gpd.GeoDataFrame(handler.rail_rows, crs="EPSG:4326").to_crs(study_area.metric_crs)
        if handler.rail_rows
        else gpd.GeoDataFrame(columns=["railway", "name", "bridge", "tunnel", "geometry"], crs=study_area.metric_crs)
    )
    waterways_gdf = (
        gpd.GeoDataFrame(handler.waterway_rows, crs="EPSG:4326").to_crs(study_area.metric_crs)
        if handler.waterway_rows
        else gpd.GeoDataFrame(columns=["waterway", "name", "geometry"], crs=study_area.metric_crs)
    )
    water_polys_gdf = (
        gpd.GeoDataFrame(handler.water_poly_rows, crs="EPSG:4326").to_crs(study_area.metric_crs)
        if handler.water_poly_rows
        else gpd.GeoDataFrame(columns=["water_type", "name", "geometry"], crs=study_area.metric_crs)
    )
    landuse_gdf = (
        gpd.GeoDataFrame(handler.landuse_rows, crs="EPSG:4326")
        if handler.landuse_rows
        else gpd.GeoDataFrame(columns=["lu_class", "name", "geometry"], crs="EPSG:4326")
    )

    logger.info("Building canonical entity tables (transit, road corridors, water, POI hubs)...")
    transit_entities = _build_transit_entities(transit_df, study_area.metric_crs)
    road_entities = _build_road_corridor_entities(roads_gdf)
    water_entities = _build_water_entities(water_polys_gdf, waterways_gdf, study_area.metric_crs)
    poi_entities = _build_poi_hub_entities(poi_df, study_area.metric_crs)

    logger.info(
        "Entity counts: %d transit, %d road corridors, %d water bodies/segments, %d POI hubs",
        len(transit_entities),
        len(road_entities),
        len(water_entities),
        len(poi_entities),
    )

    logger.info("Computing continuous land-use, built-form, street, and POI features per H3 hex...")
    hex_features = _compute_hex_features(
        grid_wgs84=grid_wgs84,
        halo_metric=halo_metric,
        landuse_gdf=landuse_gdf,
        buildings_df=buildings_df,
        roads_gdf=roads_gdf,
        rail_gdf=rail_gdf,
        waterways_gdf=waterways_gdf,
        poi_df=poi_df,
        metric_crs=study_area.metric_crs,
    )

    outputs: dict[str, Path] = {
        "hex_features": processed_dir / "hex_features.parquet",
        "transit": processed_dir / "entities_transit.parquet",
        "road": processed_dir / "entities_road.parquet",
        "water": processed_dir / "entities_water.parquet",
        "poi": processed_dir / "entities_poi.parquet",
        "rail_lines": processed_dir / "raw_rail_lines.parquet",
        "all_roads": processed_dir / "raw_roads_metric.parquet",
    }

    hex_features.to_parquet(outputs["hex_features"], index=False)
    transit_entities.to_parquet(outputs["transit"], index=False)
    road_entities.to_parquet(outputs["road"], index=False)
    water_entities.to_parquet(outputs["water"], index=False)
    poi_entities.to_parquet(outputs["poi"], index=False)
    rail_gdf.to_parquet(outputs["rail_lines"], index=False)
    # Save lightweight road subset (major + tertiary + bridge ways) for hex-hex crossing detection
    crossing_roads = roads_gdf[
        roads_gdf["highway"].isin(MAJOR_ROAD_CLASSES | {"tertiary", "tertiary_link", "residential", "unclassified"})
    ][["highway", "bridge", "geometry"]]
    crossing_roads.to_parquet(outputs["all_roads"], index=False)

    logger.info("Saved all processed feature and entity tables to %s", processed_dir)
    return outputs
