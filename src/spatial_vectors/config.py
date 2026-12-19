"""Central configuration for the Washington, DC Spatial Vectors HeteroGNN pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"
WEB_DATA_DIR = PROJECT_ROOT / "web" / "data"


@dataclass(frozen=True)
class StudyAreaConfig:
    """Washington, DC extended metro (~60 x 60 km) study area configuration."""

    name: str = "Washington, DC Metro"
    # Core bounding box (WGS84): ~61 km E-W x ~60 km N-S
    # Spans DC core, Arlington/Alexandria, Bethesda/Silver Spring, Tysons/Reston,
    # Rockville/Gaithersburg, Bowie, and out to Montgomery County Ag Reserve & rural fringe.
    min_lon: float = -77.42
    max_lon: float = -76.72
    min_lat: float = 38.68
    max_lat: float = 39.22

    # Metric projected CRS for accurate lengths, areas, and halo buffers (UTM Zone 18N)
    metric_crs: str = "EPSG:32618"

    # H3 resolution and halo parameters
    h3_res: int = 8
    outer_halo_rings: int = 3
    cell_halo_fraction: float = 0.05  # ~5% outward expansion of each H3 cell into neighbors

    # Geofabrik OSM extracts covering the DC metro box
    geofabrik_urls: tuple[tuple[str, str], ...] = (
        (
            "district-of-columbia",
            "https://download.geofabrik.de/north-america/us/district-of-columbia-latest.osm.pbf",
        ),
        (
            "maryland",
            "https://download.geofabrik.de/north-america/us/maryland-latest.osm.pbf",
        ),
        (
            "virginia",
            "https://download.geofabrik.de/north-america/us/virginia-latest.osm.pbf",
        ),
    )

    @property
    def core_bbox(self) -> tuple[float, float, float, float]:
        return (self.min_lon, self.min_lat, self.max_lon, self.max_lat)

    @property
    def extract_bbox(self) -> tuple[float, float, float, float]:
        """Padded bbox (~5 km margin) so the 3-ring H3 outer halo has full OSM data."""
        pad_lon = 0.06
        pad_lat = 0.045
        return (
            self.min_lon - pad_lon,
            self.min_lat - pad_lat,
            self.max_lon + pad_lon,
            self.max_lat + pad_lat,
        )


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters for the 3-layer Hetero-GraphMAE model and tabular baseline."""

    hidden_dim: int = 128
    embed_dim: int = 64
    num_layers: int = 3
    dropout: float = 0.15
    mask_rate: float = 0.45
    cosine_gamma: float = 2.0  # Scaled cosine error exponent (GraphMAE)
    vicreg_var_weight: float = 0.35
    vicreg_cov_weight: float = 0.15
    uniformity_weight: float = 0.20
    epochs: int = 160
    lr: float = 2e-3
    weight_decay: float = 1e-4
    seed: int = 42

    # Tabular baseline
    baseline_epochs: int = 180
    baseline_lr: float = 3e-3

    # Clustering & visualization
    num_clusters: int = 10


@dataclass(frozen=True)
class LandmarkProbe:
    """Named geographic reference point in the DC metro for evaluation and UI presets."""

    id: str
    name: str
    category: str
    lat: float
    lon: float
    description: str


DC_LANDMARKS: tuple[LandmarkProbe, ...] = (
    LandmarkProbe(
        id="downtown_dc",
        name="Downtown DC (Farragut / K St)",
        category="urban_core",
        lat=38.9025,
        lon=-77.0410,
        description="Dense federal & commercial CBD with multi-line Metro hub",
    ),
    LandmarkProbe(
        id="capitol_hill",
        name="Capitol Hill / Eastern Market",
        category="urban_residential",
        lat=38.8848,
        lon=-76.9958,
        description="Historic rowhouse neighborhood with Metro & neighborhood main street",
    ),
    LandmarkProbe(
        id="georgetown",
        name="Georgetown Waterfront",
        category="historic_waterfront",
        lat=38.9047,
        lon=-77.0628,
        description="Historic walkable commercial/residential district along the Potomac",
    ),
    LandmarkProbe(
        id="old_town_alexandria",
        name="Old Town Alexandria",
        category="historic_waterfront",
        lat=38.8048,
        lon=-77.0469,
        description="Historic walkable Potomac waterfront town center with grid streets",
    ),
    LandmarkProbe(
        id="clarendon",
        name="Clarendon (Arlington)",
        category="transit_urban_village",
        lat=38.8866,
        lon=-77.0947,
        description="Walkable Orange/Silver Line transit-oriented urban village",
    ),
    LandmarkProbe(
        id="bethesda",
        name="Downtown Bethesda",
        category="transit_urban_village",
        lat=38.9847,
        lon=-77.0947,
        description="Walkable Red Line transit-oriented suburban urban center",
    ),
    LandmarkProbe(
        id="silver_spring",
        name="Downtown Silver Spring",
        category="transit_urban_village",
        lat=38.9960,
        lon=-77.0290,
        description="Dense inner-ring Red Line & MARC transit hub",
    ),
    LandmarkProbe(
        id="tysons",
        name="Tysons Corner",
        category="suburban_commercial_corridor",
        lat=38.9187,
        lon=-77.2225,
        description="Major beltway edge city with Silver Line Metro and arterial corridors",
    ),
    LandmarkProbe(
        id="rockville_pike",
        name="North Bethesda / Pike & Rose",
        category="suburban_commercial_corridor",
        lat=39.0480,
        lon=-77.1145,
        description="Major suburban arterial commercial corridor with Red Line Metro",
    ),
    LandmarkProbe(
        id="rock_creek_park",
        name="Rock Creek Park (Central)",
        category="riparian_park",
        lat=38.9600,
        lon=-77.0470,
        description="Forested urban valley and riparian creek corridor",
    ),
    LandmarkProbe(
        id="great_falls",
        name="Great Falls / Potomac Gorge",
        category="riparian_park",
        lat=38.9985,
        lon=-77.2485,
        description="Forested river gorge and parkland along the Potomac",
    ),
    LandmarkProbe(
        id="reston_suburb",
        name="Reston (Residential / Lake Anne)",
        category="planned_suburb",
        lat=38.9690,
        lon=-77.3390,
        description="Wooded planned suburban neighborhood with lakes and trails",
    ),
    LandmarkProbe(
        id="poolesville_ag",
        name="Montgomery County Ag Reserve",
        category="rural_agriculture",
        lat=39.1333,
        lon=-77.3882,
        description="Protected rural farmland, pastures, and low-density countryside",
    ),
    LandmarkProbe(
        id="rural_pg_east",
        name="Rural Prince George's Farmland",
        category="rural_agriculture",
        lat=38.8608,
        lon=-76.7765,
        description="Rural farmland, woodland, and low-density agricultural terrain",
    ),
    LandmarkProbe(
        id="dca_pentagon",
        name="DCA Airport / Pentagon Corridor",
        category="transport_hub_highway",
        lat=38.8620,
        lon=-77.0480,
        description="Highway interchange, airport, rail corridor, and Potomac shoreline",
    ),
)

# Pairs expected to have HIGH structural similarity despite geographic separation
SIMILAR_PROBE_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("clarendon", "bethesda", "Walkable Metro-served urban-suburban villages"),
    ("bethesda", "silver_spring", "Inner-ring Red Line transit urban centers"),
    ("georgetown", "old_town_alexandria", "Historic walkable Potomac waterfront districts"),
    ("tysons", "rockville_pike", "Arterial + Metro suburban commercial corridors"),
    ("rock_creek_park", "great_falls", "Forested riparian stream/river corridors"),
    ("poolesville_ag", "rural_pg_east", "Rural agricultural & woodland fringe"),
)

# Pairs expected to have LOW similarity (strong structural contrast)
DISSIMILAR_PROBE_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("downtown_dc", "poolesville_ag", "Dense CBD vs. rural agricultural reserve"),
    ("downtown_dc", "rural_pg_east", "Dense CBD vs. rural eastern fringe"),
    ("clarendon", "poolesville_ag", "Transit urban village vs. rural farmland"),
    ("dca_pentagon", "rock_creek_park", "Major transport/highway corridor vs. forested park"),
    ("tysons", "great_falls", "Commercial edge city vs. river gorge parkland"),
)


DEFAULT_STUDY_AREA = StudyAreaConfig()
DEFAULT_MODEL_CONFIG = ModelConfig()
