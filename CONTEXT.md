# Spatial Vectors — Project Context & Architecture Decisions

## Goal

Experiment with applying **Heterogeneous Graph Neural Networks (HeteroGNNs)** and self-supervised spatial embeddings to OpenStreetMap vector data in order to characterize areas across an extended metropolitan region as **similar or dissimilar in nuanced ways** — capturing both local makeup (continuous land-use composition, built form, POI mix) and multi-hop surrounding spatial context (transit corridors, major roads, waterways, physical barriers, and neighboring districts).

This project is scoped as a reproducible **MVP demo**: small enough to iterate quickly on a local CPU, rich enough to demonstrate real structural nuance across an urban-to-rural gradient and prove what a graph model adds over a non-graph tabular baseline.

---

## Key Decisions

### 1. Study Area: Washington, DC Extended Metro
- **Extent**: ~60 × 60 km (~3,600 km²) bounding box centered on the DC metro area, tuned to span the full urban-to-rural gradient:
  - **Urban core**: Downtown DC, Capitol Hill, Georgetown, Dupont/Adams Morgan, Navy Yard
  - **Inner-ring urban/transit centers**: Arlington (Rosslyn–Ballston corridor), Old Town Alexandria, Bethesda, Silver Spring, College Park
  - **Outer suburban centers & corridors**: Tysons, Reston, Rockville, Gaithersburg, Bowie, Springfield
  - **Rural fringe**: Montgomery County Agricultural Reserve (Poolesville / Sugarland), Potomac/Great Falls rural-estate fringe, rural Prince George's and Fairfax/Loudoun edges
- **Suggested Core Bounding Box (WGS84)**:
  - `min_lon = -77.42`, `max_lon = -76.72` (~61 km East–West)
  - `min_lat = 38.68`, `max_lat = 39.22` (~60 km North–South)
  - *(Final coordinates configurable in `config.py` so the box can be refined cleanly.)*

### 2. Spatial Units & The Halo Pattern
- **Base spatial unit**: **H3 hexagonal grid at Resolution 8** (~0.74 km² per cell, ~461 m edge length, ~920 m diameter), yielding ~4,900–5,200 core cells. Resolution is kept configurable (`H3_RES = 8`) to allow future experimentation at Resolution 9.
- **Per-cell overlap halo (~5%)**: Each H3 cell polygon is buffered outward by **~5% of its apothem/radius** (~20–25 m at Res 8) when performing spatial joins to discrete vector entities and detecting infrastructure boundary crossings.
  - *Why*: In a HeteroGNN, discrete vector features lying along or just across an arbitrary hex boundary (a river running down a border, an arterial road dividing two hexes, a Metro station near a vertex) must connect to *both* adjacent cells so 2-hop (`hex → entity → hex`) and 3-hop heterogeneous message-passing paths remain intact without artificial boundary breaks.
- **Outer study-area halo (3-ring H3 buffer)**: Extend the extracted OSM data and H3 grid **3 hex rings beyond the core study box**.
  - *Why*: Every cell inside the core study area retains a complete, unclipped 3-hop neighborhood during GNN message passing. Outer halo cells participate in graph propagation during training/inference but are excluded from exported similarity queries and evaluation.

### 3. Data Source: Pure OpenStreetMap (Vector Only)
- **Source**: Reproducible open **OpenStreetMap** PBF extracts from Geofabrik (`district-of-columbia`, `maryland`, `virginia`), clipped to the outer-halo bounding box and processed locally with **DuckDB / QuackOSM / GeoPandas** (zero API keys required).
- **Feature mix**: Balances **continuous-like areal vector data** (land use, natural cover, leisure, building footprints) with **discrete feature-like vector data** (transit stations/lines, major roads, water bodies, point-of-interest hubs).

### 4. Hybrid HeteroGNN Graph Schema

Five node types capture the natural divide between continuous areal fields and discrete spatial entities:

| Node Type | Granularity | Node Features |
|---|---|---|
| `hex` | H3 Res 8 cells (~5k core + 3-ring halo) | Continuous land-use area shares (`residential`, `commercial`, `retail`, `industrial`, `civic/institutional`, `park/recreation`, `forest/wood`, `farmland/meadow`, `water`, `unclassified`), building footprint area ratio & count, local street length density (`residential`/`unclassified`/`service`), intersection density, and normalized POI category densities. |
| `transit` | Metro, commuter rail (MARC/VRE), & light-rail stations (~100–200 nodes) | Station type (heavy rail / commuter / tram), line/route degree, transfer-station flag, local catchment density. |
| `road` | Major road corridor segments (`motorway`, `trunk`, `primary`, `secondary`) | Highway class one-hot, lane/speed/oneway indicators, bridge/tunnel flags, segment length, sinuosity. |
| `water` | Distinct rivers, creeks, lakes, and reservoirs (Potomac, Anacostia, Rock Creek, lakes/ponds) | Water type (major river / stream / lake / reservoir / wetland), log area or length, shoreline perimeter. |
| `poi` | Spatially clustered activity hubs / major civic & economic anchors | Anchor category mix (dining/nightlife, retail/shopping, civic/government, education/university, healthcare, park/culture, office/employment), cluster size/prominence. |

**Edge Relations** (built using the ~5% per-hex halo; reverse edges included for bidirectional message passing):
- `hex --adjacent--> hex`: H3 6-neighbor spatial adjacency carrying edge attributes encoding connectivity vs. barriers (number of crossing roads/bridges, crossing rail, shared unbridged river barrier indicator).
- `transit --in_hex--> hex` (and reverse): Stations linked to ~5%-halo H3 cells they fall within or border.
- `transit --rail_link--> transit`: Consecutive stations connected along actual rail/Metro lines (enables corridor-level message passing).
- `road --crosses--> hex` (and reverse): Major road corridor segments linked to ~5%-halo H3 cells they intersect.
- `road --connects--> road`: Adjacent/intersecting corridor segments along the major road network.
- `water --borders--> hex` (and reverse): Water bodies/waterways linked to ~5%-halo H3 cells they touch or traverse.
- `poi --located_in--> hex` (and reverse): Activity hubs / major anchors linked to ~5%-halo H3 cells.

### 5. Model & Self-Supervised Learning Objective
- **Goal**: Learn **structural + multi-hop contextual similarity** — two geographically distant areas (e.g., *Clarendon* and *Downtown Bethesda*, or *Old Town Alexandria* and *Georgetown*) should embed closely when their local composition and 1–3 hop heterogeneous neighborhoods match, *without* collapsing embeddings into raw geographic proximity.
- **Architecture**: 3-layer **HeteroGNN** in PyTorch Geometric (`HeteroConv` using `GATv2Conv` / `SAGEConv` with edge-attribute support on `hex↔hex` and residual / Jumping Knowledge aggregation across hops 0, 1, 2, 3 so local features aren't over-smoothed by distant hops). Target embedding dimension: `64` (L2-normalized for cosine similarity).
- **Training Objective**: **Hetero-GraphMAE + light contrastive / uniformity regularization**:
  1. **Masked feature reconstruction** (primary loss): Randomly mask a fraction (e.g., 40–50%) of `hex` (and entity) input feature vectors, pass through the 3-layer HeteroGNN encoder + lightweight decoder, and minimize **scaled cosine error** on masked nodes.
  2. **Uniformity / VICReg-style variance-covariance (or InfoNCE) regularization** (secondary loss): Prevents dimensional collapse and spreads embeddings smoothly across the hypersphere so subtle distinctions across suburban, urban, and rural areas stay sharp.
  3. **No raw spatial-adjacency link-prediction loss**: Deliberately omitted so the model does not pull geographically adjacent but structurally different hexes together.
- **Non-graph Tabular Baseline**: Train a matched-dimension tabular autoencoder (and/or standardized PCA) strictly on the `hex` node feature matrix (no edges, no entity nodes, no message passing) so the demo and eval suite can directly quantify and visualize what the HeteroGNN adds.

### 6. Evaluation & Landmark Probes
Automated evaluation comparing **HeteroGNN** vs. **Tabular Baseline** on:
- **Structural twin probes** (expected high similarity across non-adjacent areas):
  - *Clarendon (Arlington) ↔ Downtown Bethesda* (walkable Metro-served urban-suburban centers)
  - *Old Town Alexandria ↔ Georgetown* (historic walkable waterfront commercial/residential)
  - *Tysons ↔ Rockville Pike / White Flint* (auto-oriented + Metro suburban commercial corridors)
  - *Rock Creek Park ↔ Great Falls / Potomac River Gorge* (forested riparian corridors)
  - *Poolesville / Montgomery Ag Reserve ↔ rural Prince George's / Loudoun fringe* (agricultural rural terrain)
- **Dissimilar contrast probes** (expected low similarity):
  - *Downtown DC (Farragut/K St) vs. Montgomery County Ag Reserve*
  - *Reagan National Airport / Pentagon highway corridor vs. Rock Creek Park*
- **Embedding health metrics**: Isotropy / singular-value spectrum, distance-vs-similarity correlation (checking we aren't trivially predicting geographic distance), and silhouette / cluster coherence across urban→suburban→rural zones.

### 7. Runtime, Tooling & Interactive Demo Explorer
- **Python Environment**: Managed with `uv` pinned to **Python 3.12** (CPU-only PyTorch + PyTorch Geometric + DuckDB + GeoPandas + Shapely + H3 + scikit-learn + UMAP). Designed to train comfortably in a few minutes on 16 CPU cores / 30 GB RAM.
- **Interactive Web Explorer**: Zero-build **static HTML/JS + MapLibre GL JS** app (`web/`) consuming a compact exported JSON/GeoJSON bundle (`web/data/`).
  - With ~5,000 H3 Res 8 hexes and 64-dim embeddings (~1.2 MB), exact cosine similarity runs in **< 2 ms directly in the browser** — no backend required, and publishable directly to GitHub Pages.
  - **UI features**:
    - Click any hex → highlight top-K most similar and most dissimilar hexes across the metro
    - Minimum geographic distance filter (e.g., hide matches within 2–5 km to surface distant structural twins)
    - Toggle between **HeteroGNN** and **Tabular Baseline** embeddings
    - Side-by-side comparison panel showing land-use shares and 1-hop/multi-hop heterogeneous entity context (*why* two areas matched)
    - Map layer modes: Similarity Query, Semantic Clusters (K-Means), and RGB UMAP continuous embedding visualization
    - Quick-jump DC landmark probe presets

---

## Planned Repository Structure

```text
spatial-vectors/
├── CONTEXT.md                 # This document — design decisions & architecture
├── README.md                  # Quickstart, pipeline commands, & demo instructions
├── pyproject.toml             # uv / Python 3.12 dependencies & project metadata
├── src/
│   └── spatial_vectors/
│       ├── __init__.py
│       ├── config.py          # Study bbox, H3_RES, halo sizes, model hyperparams
│       ├── data/
│       │   ├── download.py    # Reproducible Geofabrik PBF fetch + bbox clip
│       │   ├── grid.py        # H3 Res 8 core + 3-ring halo + 5% buffered polygons
│       │   └── features.py    # Extract land-use shares & discrete entities (transit/road/water/poi)
│       ├── graph/
│       │   └── build.py       # Assemble PyG HeteroData graph with ~5% halo joins & barrier attrs
│       ├── models/
│       │   ├── hetero_gnn.py  # 3-layer HeteroGNN + GraphMAE + uniformity/contrastive loss
│       │   └── baseline.py    # Non-graph tabular autoencoder baseline
│       ├── train.py           # End-to-end training & embedding generation
│       ├── evaluate.py        # DC landmark probes & embedding health diagnostics
│       └── export.py          # Export compact GeoJSON + embeddings bundle for web explorer
├── scripts/                   # Optional CLI entrypoints / run-all helper
├── web/                       # Zero-build static MapLibre GL interactive explorer
│   ├── index.html
│   ├── app.js
│   ├── style.css
│   └── data/                  # Generated bundle (gitignored or small demo snapshot)
├── data/                      # Raw PBFs & processed parquet/PyG artifacts (gitignored)
└── tests/                     # Unit tests for grid/halo geometry, graph schema, & model forward pass
```
