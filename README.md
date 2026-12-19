# Spatial Vectors

Self-supervised **Heterogeneous Graph Neural Network (HeteroGNN)** spatial embeddings over OpenStreetMap vector data for the **Washington, DC extended metropolitan area** (~60 × 60 km, urban core to rural fringe).

See [CONTEXT.md](CONTEXT.md) for the full design rationale, halo geometry, and graph schema.

## Quickstart

```bash
# 1. Sync Python 3.12 environment with uv
uv sync

# 2. Run the full end-to-end pipeline (download OSM -> grid -> features -> graph -> train -> evaluate -> export)
uv run spatial-vectors run-all

# 3. Serve the interactive MapLibre GL explorer locally
python3 -m http.server 8000 --directory web
# Open http://localhost:8000 in your browser
```

## Deploying to Vercel

The `web/` explorer is a zero-build static site configured via [`vercel.json`](vercel.json) (`outputDirectory: "web"`, `framework: null`, `buildCommand: ""`) with compact binary Int16 embeddings (`web/data/embeddings_*.bin`, ~650 KB each) and `.vercelignore` excluding the Python pipeline and raw OSM extracts.

1. Push the branch containing `vercel.json` and `web/data/` to GitHub.
2. In the [Vercel Dashboard](https://vercel.com/new), import `iamthatbenj/spatial_vectors` — Vercel will pick up `vercel.json` automatically with no build step or environment variables needed.
3. Whenever you re-train or tweak features locally, run `uv run spatial-vectors export` and push updated `web/data/` files to trigger an automatic redeploy.

## Individual Pipeline Steps

```bash
uv run spatial-vectors download   # Fetch Geofabrik DC/MD/VA OSM PBF extracts
uv run spatial-vectors extract    # Build H3 Res 8 + 5% halo grid & extract vector layers
uv run spatial-vectors graph      # Assemble PyTorch Geometric HeteroData graph
uv run spatial-vectors train      # Train 3-layer Hetero-GraphMAE + tabular baseline
uv run spatial-vectors evaluate   # Run DC landmark structural probes & diagnostics
uv run spatial-vectors export     # Export compact GeoJSON + embeddings bundle to web/data/
```

## Architecture Highlights

- **Spatial units & Halo pattern**: H3 Resolution 8 (~0.74 km², ~5k core cells) with a **~5% outward per-hex halo** so discrete vector entities crossing or bordering hex edges stay connected across 2–3 hop heterogeneous paths, plus a **3-ring outer study halo** so core cells keep unclipped 3-hop neighborhoods.
- **Hybrid HeteroGNN (5 node types)**:
  - `hex`: continuous land-use shares, building footprint ratio & density, local street density, POI category densities
  - `transit`: Metro/commuter rail stations linked along rail lines and to ~5%-halo hexes
  - `road`: major road corridors (`motorway` → `secondary`) linked along corridors and to ~5%-halo hexes
  - `water`: rivers, creeks, lakes, and reservoirs linked to ~5%-halo hexes
  - `poi`: spatial activity hubs / major civic & economic anchors linked to ~5%-halo hexes
  - `hex ↔ hex` spatial edges enriched with road/rail crossing & unbridged-river barrier attributes
- **Objective**: 3-layer **Hetero-GraphMAE** (masked scaled-cosine feature reconstruction) + **VICReg / uniformity regularization** to learn structural + contextual similarity without collapsing into raw geographic proximity. Compared head-to-head against a non-graph tabular autoencoder baseline.
