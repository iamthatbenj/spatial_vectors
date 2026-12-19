/* Spatial Vectors — Zero-build MapLibre GL interactive explorer */

const CLUSTER_PALETTE = [
  "#38bdf8", "#34d399", "#fbbf24", "#f472b6", "#a78bfa",
  "#fb7185", "#2dd4bf", "#f97316", "#84cc16", "#60a5fa",
  "#e879f9", "#facc15"
];

const state = {
  geojson: null,
  bundle: null,
  embeddings: { hetero: null, baseline: null }, // Flat Float32Array [count * dim]
  dim: 64,
  model: "hetero",      // "hetero" | "baseline"
  mode: "similarity",   // "similarity" | "clusters" | "umap"
  selectedIdx: null,
  compareIdx: null,
  minDistKm: 2.0,
  topK: 10,
  filterCluster: null,
  landmarkByIdx: new Map(),
  lats: null,
  lons: null,
  map: null,
  lastTopK: [],
  lastBottom: [],
  lastSims: null,
};

function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371.0;
  const toRad = Math.PI / 180;
  const dLat = (lat2 - lat1) * toRad;
  const dLon = (lon2 - lon1) * toRad;
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(lat1 * toRad) * Math.cos(lat2 * toRad) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(Math.min(1, a)));
}

function decodeInt16Embeddings(buffer) {
  const i16 = new Int16Array(buffer);
  const f32 = new Float32Array(i16.length);
  const inv = 1.0 / 32767.0;
  for (let i = 0; i < i16.length; i++) {
    f32[i] = i16[i] * inv;
  }
  return f32;
}

function dotPair(flatEmb, idxA, idxB, dim) {
  const offA = idxA * dim;
  const offB = idxB * dim;
  let s = 0.0;
  for (let k = 0; k < dim; k++) {
    s += flatEmb[offA + k] * flatEmb[offB + k];
  }
  return s;
}

function computeAllSimilarities(queryIdx, modelKey) {
  const emb = state.embeddings[modelKey];
  const dim = state.dim;
  const n = state.bundle.count;
  const qOff = queryIdx * dim;
  const sims = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const off = i * dim;
    let s = 0.0;
    for (let k = 0; k < dim; k++) {
      s += emb[qOff + k] * emb[off + k];
    }
    sims[i] = s;
  }
  return sims;
}

function simToColor(sim) {
  // Smooth multi-stop ramp: -0.4 (slate/indigo) -> 0.2 (cyan-blue) -> 0.7 (emerald) -> 0.98 (warm gold)
  const t = Math.max(0, Math.min(1, (sim + 0.35) / 1.35));
  const stops = [
    [0.0, [24, 34, 52]],
    [0.28, [68, 28, 108]],
    [0.52, [14, 116, 178]],
    [0.76, [16, 185, 129]],
    [0.92, [163, 230, 53]],
    [1.0, [253, 224, 71]],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (t >= t0 && t <= t1) {
      const f = (t - t0) / (t1 - t0);
      const r = Math.round(c0[0] + f * (c1[0] - c0[0]));
      const g = Math.round(c0[1] + f * (c1[1] - c0[1]));
      const b = Math.round(c0[2] + f * (c1[2] - c0[2]));
      return `rgb(${r},${g},${b})`;
    }
  }
  return "rgb(253,224,71)";
}

function describeHexShort(props) {
  const lm = state.landmarkByIdx.get(props.idx);
  if (lm) return lm.name;
  const parts = [];
  if (props.tr_nm) parts.push(`Metro: ${props.tr_nm.split(",")[0]}`);
  else if (props.wt_nm) parts.push(props.wt_nm.split(",")[0]);
  else if (props.rd_nm) parts.push(props.rd_nm.split(",")[0]);

  const cl = state.bundle.clusters[props.cl_h];
  const archetype = cl ? cl.label.replace(/^C\d+:\s*/, "") : `Hex #${props.idx}`;
  return parts.length ? `${parts[0]} · ${archetype}` : archetype;
}

function renderEvalAndGraphStats() {
  const ev = state.bundle.evaluation;
  const gm = state.bundle.graph_meta;
  const el = document.getElementById("eval-stats");
  if (ev && ev.hetero_gnn && ev.tabular_baseline) {
    const h = ev.hetero_gnn;
    const b = ev.tabular_baseline;
    el.innerHTML = `
      <div class="stat-box">
        <div class="k">Probe Contrast Gap</div>
        <div class="v good">${h.contrast_gap.toFixed(3)} <span style="font-size:11px;color:var(--muted);font-weight:500;">vs ${b.contrast_gap.toFixed(3)}</span></div>
      </div>
      <div class="stat-box">
        <div class="k">Distant Twin %ile</div>
        <div class="v good">${h.mean_distant_twin_percentile.toFixed(1)}% <span style="font-size:11px;color:var(--muted);font-weight:500;">vs ${b.mean_distant_twin_percentile.toFixed(1)}%</span></div>
      </div>
      <div class="stat-box">
        <div class="k">Effective Rank / ${h.max_rank}</div>
        <div class="v">${h.effective_rank.toFixed(1)} <span style="font-size:11px;color:var(--muted);font-weight:500;">vs ${b.effective_rank.toFixed(1)}</span></div>
      </div>
      <div class="stat-box">
        <div class="k">Dist–Sim Spearman</div>
        <div class="v">${h.dist_sim_spearman.toFixed(2)} <span style="font-size:11px;color:var(--muted);font-weight:500;">vs ${b.dist_sim_spearman.toFixed(2)}</span></div>
      </div>
    `;
  }
  if (gm) {
    const nc = gm.node_counts;
    const totalEdges = Object.values(gm.edge_counts || {}).reduce((a, b) => a + b, 0);
    document.getElementById("graph-stats").textContent =
      `Graph: ${gm.core_hex_count.toLocaleString()} core hexes (+${gm.halo_hex_count} 3-ring halo), ` +
      `${nc.transit} transit, ${nc.road} road, ${nc.water} water, ${nc.poi} POI hubs · ` +
      `${totalEdges.toLocaleString()} edges (${gm.unbridged_barrier_edges} river barriers).`;
  }
}

function renderClusterLegend() {
  const container = document.getElementById("cluster-legend");
  container.innerHTML = "";
  state.bundle.clusters.forEach((cl) => {
    const div = document.createElement("div");
    div.className = "cluster-item" + (state.filterCluster === cl.id ? " active" : "");
    div.innerHTML = `
      <span class="swatch" style="background:${CLUSTER_PALETTE[cl.id % CLUSTER_PALETTE.length]}"></span>
      <div style="flex:1;min-width:0;">
        <div style="font-weight:600;font-size:11.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${cl.label}</div>
        <div style="font-size:10.5px;color:var(--muted);">${cl.count} hexes · bldg ${(cl.bldg_ratio * 100).toFixed(1)}% · transit ${cl.transit_rate}</div>
      </div>
    `;
    div.addEventListener("click", () => {
      state.filterCluster = state.filterCluster === cl.id ? null : cl.id;
      renderClusterLegend();
      updateMapStyling();
    });
    container.appendChild(div);
  });
}

function renderLandmarkPills() {
  const container = document.getElementById("landmark-pills");
  container.innerHTML = "";
  state.bundle.landmarks.forEach((lm) => {
    const btn = document.createElement("button");
    btn.className = "pill-btn" + (state.selectedIdx === lm.idx ? " active" : "");
    btn.textContent = lm.name.split(" (")[0];
    btn.title = lm.description;
    btn.addEventListener("click", () => {
      selectHex(lm.idx, true);
    });
    container.appendChild(btn);
  });
}

function renderComparisonPanel() {
  if (state.selectedIdx === null) return;
  const propsA = state.geojson.features[state.selectedIdx].properties;
  const propsB = state.compareIdx !== null ? state.geojson.features[state.compareIdx].properties : null;

  const lmA = state.landmarkByIdx.get(propsA.idx);
  const clA = state.bundle.clusters[propsA.cl_h];
  document.getElementById("selected-title").textContent = lmA ? lmA.name : `H3 ${propsA.h3}`;
  document.getElementById("selected-subtitle").textContent =
    (lmA ? `${lmA.description} · ` : "") + `${clA ? clA.label : ""} (${propsA.lat.toFixed(4)}, ${propsA.lon.toFixed(4)})`;

  const badge = document.getElementById("compare-score-badge");
  const legB = document.getElementById("compare-legend-b");
  if (propsB) {
    const cosH = dotPair(state.embeddings.hetero, propsA.idx, propsB.idx, state.dim);
    const cosB = dotPair(state.embeddings.baseline, propsA.idx, propsB.idx, state.dim);
    const dist = haversineKm(propsA.lat, propsA.lon, propsB.lat, propsB.lon);
    badge.textContent = `GNN ${cosH.toFixed(3)} · Base ${cosB.toFixed(3)} (${dist.toFixed(1)} km)`;
    legB.style.display = "inline";
    document.getElementById("compare-b-name").textContent = describeHexShort(propsB);
  } else {
    badge.textContent = "";
    legB.style.display = "none";
  }

  const metrics = [
    { label: "Residential", key: "lu_res", max: 1.0, fmt: (v) => `${Math.round(v * 100)}%` },
    { label: "Comm / Retail", key: "lu_com", max: 0.6, fmt: (v) => `${Math.round(v * 100)}%` },
    { label: "Park / Rec", key: "lu_prk", max: 0.7, fmt: (v) => `${Math.round(v * 100)}%` },
    { label: "Forest / Wood", key: "lu_for", max: 0.8, fmt: (v) => `${Math.round(v * 100)}%` },
    { label: "Farmland / Ag", key: "lu_frm", max: 0.8, fmt: (v) => `${Math.round(v * 100)}%` },
    { label: "Water Cover", key: "lu_wat", max: 0.6, fmt: (v) => `${Math.round(v * 100)}%` },
    { label: "Bldg Footprint", key: "bldg_r", max: 0.4, fmt: (v) => `${(v * 100).toFixed(1)}%` },
    { label: "Walkable Ratio", key: "rd_wlk", max: 1.0, fmt: (v) => `${Math.round(v * 100)}%` },
    { label: "POI Density", key: "poi_d", max: 120, fmt: (v) => `${Math.round(v)}/km²` },
  ];

  const barsEl = document.getElementById("feature-bars");
  barsEl.innerHTML = metrics
    .map((m) => {
      const vA = propsA[m.key] || 0;
      const pctA = Math.min(100, (vA / m.max) * 100);
      if (propsB) {
        const vB = propsB[m.key] || 0;
        const pctB = Math.min(100, (vB / m.max) * 100);
        return `
          <div class="bar-row compare">
            <div class="bar-label">${m.label}</div>
            <div class="bar-tracks">
              <div class="bar-track"><div class="bar-fill" style="width:${pctA.toFixed(1)}%"></div></div>
              <div class="bar-track"><div class="bar-fill cmp" style="width:${pctB.toFixed(1)}%"></div></div>
            </div>
            <div class="bar-val">${m.fmt(vA)} / ${m.fmt(vB)}</div>
          </div>
        `;
      }
      return `
        <div class="bar-row">
          <div class="bar-label">${m.label}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${pctA.toFixed(1)}%"></div></div>
          <div class="bar-val">${m.fmt(vA)}</div>
        </div>
      `;
    })
    .join("");

  const chips = [];
  if (propsA.n_tr > 0) chips.push(`<strong>Transit (${propsA.n_tr})</strong> ${propsA.tr_nm || "Station"}`);
  if (propsA.n_rd > 0) chips.push(`<strong>Roads (${propsA.n_rd})</strong> ${propsA.rd_nm || "Corridors"}`);
  if (propsA.n_wt > 0) chips.push(`<strong>Water (${propsA.n_wt})</strong> ${propsA.wt_nm || "Waterway"}`);
  if (propsA.n_poi > 0) chips.push(`<strong>POI Hubs</strong> ${propsA.n_poi}`);
  if (propsA.n_bar > 0) chips.push(`<strong>River Barriers</strong> ${propsA.n_bar}`);
  if (chips.length === 0) chips.push(`<strong>Context</strong> Low-density rural / open hex`);

  document.getElementById("context-chips").innerHTML = chips
    .map((c) => `<span class="ctx-chip">${c}</span>`)
    .join("");
}

function renderMatchLists() {
  const topEl = document.getElementById("top-matches");
  const botEl = document.getElementById("bottom-matches");
  document.getElementById("matches-subtitle").textContent =
    `≥ ${state.minDistKm.toFixed(1)} km · ${state.model === "hetero" ? "HeteroGNN" : "Baseline"}`;

  const renderItem = (item, rank, isDissim) => {
    const props = state.geojson.features[item.idx].properties;
    const isCmp = state.compareIdx === item.idx;
    const title = describeHexShort(props);
    const subParts = [];
    if (props.tr_nm) subParts.push(`Metro: ${props.tr_nm.split(",")[0]}`);
    if (props.wt_nm) subParts.push(props.wt_nm.split(",")[0]);
    subParts.push(`Bldg ${(props.bldg_r * 100).toFixed(1)}%`);
    subParts.push(`POI ${Math.round(props.poi_d)}/km²`);

    const div = document.createElement("div");
    div.className = "match-item" + (isCmp ? " selected" : "");
    div.innerHTML = `
      <span class="match-rank ${isDissim ? "dissim" : ""}">${rank}</span>
      <div class="match-main">
        <div class="match-title">${title}</div>
        <div class="match-sub">${subParts.join(" · ")}</div>
      </div>
      <div class="match-score">
        <div class="cos ${isDissim ? "dissim" : ""}">${item.sim.toFixed(3)}</div>
        <div class="dist">${item.dist.toFixed(1)} km</div>
      </div>
    `;
    div.addEventListener("click", () => {
      state.compareIdx = item.idx;
      renderComparisonPanel();
      renderMatchLists();
      updateOverlayHighlights();
      state.map.flyTo({ center: [props.lon, props.lat], zoom: Math.max(state.map.getZoom(), 11.2), duration: 600 });
    });
    return div;
  };

  topEl.innerHTML = "";
  state.lastTopK.forEach((item, i) => topEl.appendChild(renderItem(item, i + 1, false)));

  botEl.innerHTML = "";
  state.lastBottom.forEach((item, i) => botEl.appendChild(renderItem(item, i + 1, true)));
}

function updateOverlayHighlights() {
  if (!state.map || !state.map.getSource("highlights")) return;
  const feats = [];
  if (state.selectedIdx !== null) {
    const f = state.geojson.features[state.selectedIdx];
    feats.push({ ...f, properties: { ...f.properties, hl_role: "selected", rank_label: "★" } });
  }
  if (state.mode === "similarity") {
    state.lastTopK.forEach((item, i) => {
      const f = state.geojson.features[item.idx];
      feats.push({
        ...f,
        properties: {
          ...f.properties,
          hl_role: item.idx === state.compareIdx ? "compare" : "topk",
          rank_label: `${i + 1}`,
        },
      });
    });
    if (
      state.compareIdx !== null &&
      !state.lastTopK.some((x) => x.idx === state.compareIdx)
    ) {
      const f = state.geojson.features[state.compareIdx];
      feats.push({ ...f, properties: { ...f.properties, hl_role: "compare", rank_label: "≠" } });
    }
  }
  state.map.getSource("highlights").setData({ type: "FeatureCollection", features: feats });
}

function updateMapStyling() {
  if (!state.map || !state.map.getSource("hexes")) return;
  const features = state.geojson.features;

  if (state.mode === "similarity" && state.selectedIdx !== null) {
    const t0 = performance.now();
    const sims = computeAllSimilarities(state.selectedIdx, state.model);
    const elapsed = performance.now() - t0;
    document.getElementById("query-ms").textContent = `${elapsed.toFixed(1)} ms`;
    state.lastSims = sims;

    const qLat = state.lats[state.selectedIdx];
    const qLon = state.lons[state.selectedIdx];

    const candidates = [];
    for (let i = 0; i < features.length; i++) {
      const sim = sims[i];
      features[i].properties._color = simToColor(sim);
      features[i].properties._opacity = i === state.selectedIdx ? 0.85 : 0.62;
      if (i === state.selectedIdx) continue;
      const dist = haversineKm(qLat, qLon, state.lats[i], state.lons[i]);
      if (dist >= state.minDistKm) {
        candidates.push({ idx: i, sim, dist });
      }
    }
    candidates.sort((a, b) => b.sim - a.sim);
    state.lastTopK = candidates.slice(0, state.topK);
    state.lastBottom = candidates.slice(-5).reverse();

    if (
      state.compareIdx === null ||
      state.compareIdx === state.selectedIdx
    ) {
      state.compareIdx = state.lastTopK.length > 0 ? state.lastTopK[0].idx : null;
    }

    state.map.getSource("hexes").setData(state.geojson);
    renderComparisonPanel();
    renderMatchLists();
    updateOverlayHighlights();
    return;
  }

  if (state.mode === "clusters") {
    const clKey = state.model === "hetero" ? "cl_h" : "cl_b";
    for (let i = 0; i < features.length; i++) {
      const cid = features[i].properties[clKey];
      features[i].properties._color = CLUSTER_PALETTE[cid % CLUSTER_PALETTE.length];
      features[i].properties._opacity =
        state.filterCluster === null || state.filterCluster === cid ? 0.74 : 0.08;
    }
    state.map.getSource("hexes").setData(state.geojson);
    updateOverlayHighlights();
    return;
  }

  if (state.mode === "umap") {
    const rgbKey = state.model === "hetero" ? "rgb_h" : "rgb_b";
    for (let i = 0; i < features.length; i++) {
      features[i].properties._color = features[i].properties[rgbKey];
      features[i].properties._opacity = 0.78;
    }
    state.map.getSource("hexes").setData(state.geojson);
    updateOverlayHighlights();
  }
}

function selectHex(idx, fly = false) {
  state.selectedIdx = idx;
  state.compareIdx = null;
  renderLandmarkPills();
  updateMapStyling();
  if (fly) {
    const p = state.geojson.features[idx].properties;
    state.map.flyTo({ center: [p.lon, p.lat], zoom: Math.max(state.map.getZoom(), 10.6), duration: 650 });
  }
}

function setupControls() {
  document.querySelectorAll("#model-toggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.model = btn.dataset.model;
      document.querySelectorAll("#model-toggle .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      updateMapStyling();
    });
  });

  document.querySelectorAll("#mode-toggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      document.querySelectorAll("#mode-toggle .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.getElementById("similarity-controls").style.display = state.mode === "similarity" ? "flex" : "none";
      document.getElementById("cluster-legend-card").style.display = state.mode === "clusters" ? "block" : "none";
      updateMapStyling();
    });
  });

  const distSlider = document.getElementById("min-dist-slider");
  distSlider.addEventListener("input", () => {
    state.minDistKm = parseFloat(distSlider.value);
    document.getElementById("min-dist-val").textContent = `${state.minDistKm.toFixed(1)} km`;
    updateMapStyling();
  });

  const topkSlider = document.getElementById("topk-slider");
  topkSlider.addEventListener("input", () => {
    state.topK = parseInt(topkSlider.value, 10);
    document.getElementById("topk-val").textContent = `${state.topK}`;
    updateMapStyling();
  });

  document.getElementById("clear-cluster-btn").addEventListener("click", () => {
    state.filterCluster = null;
    renderClusterLegend();
    updateMapStyling();
  });
}

async function init() {
  const statusEl = document.getElementById("loading-status");
  try {
    statusEl.textContent = "Loading hex geometry and compact binary embeddings…";
    const urls = [
      "./data/hexes.geojson",
      "./data/metadata.json",
      "./data/embeddings_hetero.bin",
      "./data/embeddings_baseline.bin",
    ];
    const [geoRes, metaRes, heteroBinRes, baseBinRes] = await Promise.all(
      urls.map((u) => fetch(u, { credentials: "same-origin" }))
    );
    const failed = [geoRes, metaRes, heteroBinRes, baseBinRes]
      .map((r, i) => (r.ok ? null : `${urls[i]} (HTTP ${r.status})`))
      .filter(Boolean);
    if (failed.length > 0) {
      throw new Error(`Failed to load web data assets: ${failed.join(", ")}`);
    }
    const [geojson, meta, heteroBuf, baseBuf] = await Promise.all([
      geoRes.json(),
      metaRes.json(),
      heteroBinRes.arrayBuffer(),
      baseBinRes.arrayBuffer(),
    ]);
    state.geojson = geojson;
    state.bundle = meta;
    state.dim = meta.dim;
    state.embeddings.hetero = decodeInt16Embeddings(heteroBuf);
    state.embeddings.baseline = decodeInt16Embeddings(baseBuf);

    const n = state.geojson.features.length;
    state.lats = new Float32Array(n);
    state.lons = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const p = state.geojson.features[i].properties;
      state.lats[i] = p.lat;
      state.lons[i] = p.lon;
      p._color = p.rgb_h;
      p._opacity = 0.72;
    }

    state.bundle.landmarks.forEach((lm) => state.landmarkByIdx.set(lm.idx, lm));

    renderEvalAndGraphStats();
    renderClusterLegend();
    setupControls();

    statusEl.textContent = "Initializing OpenFreeMap vector basemap…";
    const map = new maplibregl.Map({
      container: "map",
      style: "https://tiles.openfreemap.org/styles/dark",
      center: state.bundle.study_area.center,
      zoom: 10.2,
    });
    state.map = map;

    map.on("load", () => {
      // Place H3 fill/outline beneath basemap symbol labels so city/road/river names stay legible
      const firstSymbolLayer = map
        .getStyle()
        .layers.find((layer) => layer.type === "symbol");
      const beforeLabelsId = firstSymbolLayer ? firstSymbolLayer.id : undefined;

      map.addSource("hexes", { type: "geojson", data: state.geojson });
      map.addLayer(
        {
          id: "hex-fill",
          type: "fill",
          source: "hexes",
          paint: {
            "fill-color": ["get", "_color"],
            "fill-opacity": ["get", "_opacity"],
          },
        },
        beforeLabelsId
      );
      map.addLayer(
        {
          id: "hex-outline",
          type: "line",
          source: "hexes",
          paint: {
            "line-color": "rgba(255,255,255,0.12)",
            "line-width": 0.5,
          },
        },
        beforeLabelsId
      );

      map.addSource("highlights", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });
      map.addLayer({
        id: "hl-stroke",
        type: "line",
        source: "highlights",
        paint: {
          "line-color": [
            "match",
            ["get", "hl_role"],
            "selected", "#ffffff",
            "compare", "#34d399",
            "#fde047",
          ],
          "line-width": [
            "match",
            ["get", "hl_role"],
            "selected", 3.5,
            "compare", 3.0,
            2.2,
          ],
        },
      });

      // Landmark point pins
      const lmGeo = {
        type: "FeatureCollection",
        features: state.bundle.landmarks.map((lm) => ({
          type: "Feature",
          geometry: { type: "Point", coordinates: [lm.lon, lm.lat] },
          properties: { name: lm.name.split(" (")[0], idx: lm.idx },
        })),
      };
      map.addSource("landmarks", { type: "geojson", data: lmGeo });
      map.addLayer({
        id: "landmark-dots",
        type: "circle",
        source: "landmarks",
        paint: {
          "circle-radius": 4.5,
          "circle-color": "#0f172a",
          "circle-stroke-color": "#38bdf8",
          "circle-stroke-width": 1.8,
        },
      });

      const popup = new maplibregl.Popup({ closeButton: false, closeOnClick: false });
      map.on("mousemove", "hex-fill", (e) => {
        map.getCanvas().style.cursor = "pointer";
        const p = e.features[0].properties;
        const simTxt =
          state.lastSims && state.selectedIdx !== null
            ? `<br/>Similarity: <b>${state.lastSims[p.idx].toFixed(3)}</b>`
            : "";
        popup
          .setLngLat(e.lngLat)
          .setHTML(
            `<div style="color:#0f172a;font-size:12px;line-height:1.35;">
              <b>${describeHexShort(p)}</b>${simTxt}
              <br/>Bldg ${(p.bldg_r * 100).toFixed(1)}% · POI ${Math.round(p.poi_d)}/km²
            </div>`
          )
          .addTo(map);
      });
      map.on("mouseleave", "hex-fill", () => {
        map.getCanvas().style.cursor = "";
        popup.remove();
      });

      map.on("click", "hex-fill", (e) => {
        const idx = e.features[0].properties.idx;
        selectHex(idx, false);
      });

      // Default initial selection: Clarendon (so Bethesda & inner-ring transit twins immediately shine)
      const defaultLm =
        state.bundle.landmarks.find((l) => l.id === "clarendon") || state.bundle.landmarks[0];
      if (defaultLm) {
        selectHex(defaultLm.idx, false);
      } else {
        selectHex(0, false);
      }

      document.getElementById("loading").classList.add("hidden");
    });
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
    console.error(err);
  }
}

init();
