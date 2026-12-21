# Spatial Vectors

Self-supervised **Multi-Scale Heterogeneous Graph Neural Network (HeteroGNN)** spatial embeddings over **OpenStreetMap vector data**, **physical topography (AWS Terrarium DEM)**, and **US Census ACS 5-Year tracts** for the **Washington, DC extended metropolitan area** (~60 × 60 km, spanning the urban core out to the rural fringe).

See [CONTEXT.md](CONTEXT.md) for the foundational design rationale, halo geometry, and base graph schema.

## Quickstart

```bash
# 1. Sync Python 3.12 environment with uv
uv sync

# 2. Run the base OSM pipeline (download -> extract -> graph -> train -> evaluate -> export)
uv run spatial-vectors run-all

# 3. Add orthogonal & multi-scale datasets (Terrain DEM + Census ACS Tracts),
#    rebuild the 6-node-type graph, run the controlled ablation & hypothesis suite, and re-export
uv run spatial-vectors extract-extra
uv run spatial-vectors graph
uv run spatial-vectors experiments --epochs 90
uv run spatial-vectors export

# 4. Serve the interactive MapLibre GL explorer locally
python3 -m http.server 8000 --directory web
# Open http://localhost:8000 in your browser
```

## Individual Pipeline Steps

```bash
uv run spatial-vectors download       # Fetch Geofabrik DC/MD/VA OSM PBF extracts
uv run spatial-vectors extract        # Build H3 Res 8 + 5% halo grid & extract OSM vector layers
uv run spatial-vectors extract-extra  # Fetch AWS Terrarium DEM (z=11) & Census ACS 5-Year tracts
uv run spatial-vectors graph          # Assemble 6-node-type PyG HeteroData graph
uv run spatial-vectors train          # Train 3-layer OSM Hetero-GraphMAE + tabular baseline
uv run spatial-vectors evaluate       # Run DC landmark structural probes & diagnostics
uv run spatial-vectors experiments    # Run 6-variant multi-scale & modality hypothesis-discovery suite
uv run spatial-vectors export         # Export compact GeoJSON + Int16 binary bundle to web/data/
```

## Architecture Highlights

- **Spatial units & Halo pattern**: H3 Resolution 8 (~0.74 km², 5,070 core cells) with a **~5% outward per-hex halo** so discrete vector entities crossing or bordering hex edges stay connected across 2–3 hop heterogeneous paths, plus a **3-ring outer study halo** (+909 cells) so core cells keep unclipped 3-hop neighborhoods.
- **Multi-Scale Hybrid HeteroGNN (6 node types, 25,946 nodes, 219,018 edges)**:
  - `hex` (5,979): continuous OSM land-use shares, building footprint ratio & density, local street fabric, and POI category densities, plus attached physical terrain features (`x_terrain`: elevation, ruggedness, slope, local/macro Topographic Position Index, low-lying share)
  - `transit` (148): Metro/commuter rail stations linked along actual rail lines and to ~5%-halo hexes
  - `road` (9,576): major road corridors (`motorway` → `secondary`) linked along corridors and to ~5%-halo hexes
  - `water` (6,720): rivers, creeks, lakes, and reservoirs linked along waterways and to ~5%-halo hexes
  - `poi` (2,316): spatial activity hubs / major civic & economic anchors linked to ~5%-halo hexes
  - `tract` (1,207): hierarchical coarse-scale US Census ACS 5-Year parent nodes (population density, median income, tenure, detached/rowhouse/multifamily mix, median housing age, commute modes, education) linked to ~5%-halo hexes and contiguous tracts
  - `hex ↔ hex` spatial edges enriched with road/rail crossings and unbridged-river barrier attributes (`GATv2Conv` edge attention)
- **Modality-Gated Self-Supervised Objective** (`MultiScaleGatedHeteroGraphMAE`):
  - 3-layer **Hetero-GraphMAE** (masked scaled-cosine feature reconstruction with Jumping Knowledge across hops 0–3) + **VICReg / hypersphere uniformity** regularization (no raw geographic link-prediction loss, preventing coordinate collapse).
  - Separates OSM, Terrain, and Hierarchical Census streams and fuses them per hex via a **learned softmax modality gate** with no hand-coded weights in the similarity math.
  - Masks coarse `tract` nodes **independently at the tract level** so large multi-hex tracts cannot leak identical values across adjacent hexes during GraphMAE reconstruction.
  - Benchmarked against a matched **non-graph tabular autoencoder** (`baseline.py`), a **naive flat tract concatenation** variant, and a **spatially-smooth random Gaussian null control** (`x_null_smooth`).

## Key Experimental Findings (DC Metro)

### 1. Handling Coarse / Low-Variation Scales (`tract` Parent Nodes vs. Naive Flat Concatenation)
Census tracts in the DC study box span a **median of 8 H3 hexes** (p90 = 19, max = **190 hexes/tract** in rural areas). Comparing hierarchical `tract` parent nodes against pasting tract features directly onto every `hex`:

| Metric | OSM-Only | Hierarchical `tract` Nodes | Naive Flat Concat |
|---|---:|---:|---:|
| Within-coarse-tract cosine (`hex_span ≥ 8`) | `0.295` | **`0.428`** | `0.567` *(collapse)* |
| Dist–Sim Spearman (coord leakage) | `-0.107` | **`-0.153`** | `-0.210` *(2× leakage)* |
| Landmark Probe Contrast Gap | `0.751` | **`0.724`** | `0.549` |
| Distant Twin Percentile | `98.6%` | **`96.8%`** | `95.6%` |
| Learned Census Gate | — | **`0.353`** | `0.479` *(copy cheat)* |

Naive flat concatenation lets masked hexes copy identical tract vectors from adjacent hexes inside large tracts, inflating the Census gate and collapsing distinct rural hexes together. Independent tract-level masking on hierarchical `tract` parent nodes mitigates that shortcut.

### 2. Orthogonal Datasets & Backing Out Importance Hypotheses
We combine **Geographic-Block-CV Cross-Modal $R^2$** (holding out ~10–15 km geographic clusters so spatial smoothness cannot cheat) with **learned per-hex modality gates** and **per-hex Top-15 distant twin turnover**:

- **Census ACS Tracts** (*Bidirectional Complementary Axis*): `OSM → Census R² = 0.281`, `Census → OSM R² = 0.195` (~72% orthogonal human geography that also explains ~20% of built form).
- **Physical Terrain (DEM)** (*Orthogonal Physical Axis*): `OSM → Terrain R² = 0.162`, `Terrain → OSM R² = 0.021`, `Terrain ↔ Census R² ≈ 0`. Gate weights track elevation (`r = +0.47`) and slope (`r = +0.36`) across DC's Fall Line.
- **Probe Nuance (`osm_only` → `full_multimodal`)**: *Georgetown ↔ Old Town Alexandria* strengthened (`0.572 → 0.714`, 98.9th percentile) on shared tidal Potomac elevation and pre-1950 walkable housing stock, *Clarendon ↔ Bethesda* held at `0.836` (99.9th percentile), and *Rock Creek Park ↔ Great Falls* separated (`0.486 → 0.198`) on contrasting urban-renter vs. Piedmont-estate demographics.
- **Negative Control Catch (`null_control`)**: Geographic-Block-CV cleanly rejected the spatially-smooth random field (`R² ≤ -0.027`), even though a single-graph neural gate still assigned it `0.238` as an implicit positional fingerprint — demonstrating why geographic-block cross-modal $R^2$ must pair with learned gates when inferring importance.

## Interactive Explorer (`web/`)

Zero-build **MapLibre GL JS** app over **OpenFreeMap's dark vector basemap** (no API keys required), loading compact Int16 binary embeddings (`~634 KB` per model) for sub-millisecond in-browser cosine similarity across all 5,070 core hexes:

- **3-way Model Selector**: Toggle between **Multi-Modal GNN** (OSM + Terrain + Hierarchical Tracts), **OSM GNN**, and **Tabular Baseline** on the same selected hex.
- **4 Map View Modes**:
  - **Similarity**: Click any hex or DC landmark preset to view top-K distant twins and most dissimilar areas with an adjustable min-distance filter.
  - **Modality Influence**: 5 spatial lenses — *Terrain Gate*, *Census Gate*, *Terrain Twin Shift*, *Census Twin Shift*, and *Tract Scale (Hexes/Tract)*.
  - **Clusters**: Auto-labeled K-Means semantic archetypes across the urban-to-rural gradient.
  - **UMAP**: Continuous 3D-UMAP RGB manifold view.
- **Inspector Cards**: Per-hex **Embedding Mix (Learned Gate)** pills, **Twin Turnover vs. OSM-Only** bars, side-by-side OSM/Terrain/Census feature comparison, and a live **Discovered Modality Hypotheses & Scale** summary.

## Deploying to Vercel

The `web/` explorer is configured via [`vercel.json`](vercel.json) (`outputDirectory: "web"`, `framework: null`, `buildCommand: ""`) with root-anchored exclusions in [`.vercelignore`](.vercelignore) and compact tracked data assets in `web/data/` (`hexes.geojson`, `metadata.json`, and Int16 `embeddings_*.bin`).

1. Push your branch to GitHub (`iamthatbenj/spatial_vectors`) to trigger an automatic Vercel Preview Deployment, or merge to `main` to deploy to production.
2. After re-training or running new experiments locally, run `uv run spatial-vectors export` and push the updated `web/data/` bundle to redeploy.
