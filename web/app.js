/* Spatial Vectors — Zero-build MapLibre GL interactive explorer (Multi-Scale + Modality Influence) */

const CLUSTER_PALETTE = [
  "#38bdf8", "#34d399", "#fbbf24", "#f472b6", "#a78bfa",
  "#fb7185", "#2dd4bf", "#f97316", "#84cc16", "#60a5fa",
  "#e879f9", "#facc15"
];

const INFLUENCE_LENSES = {
  g_terr: {
    label: "Terrain Gate",
    desc: "Learned per-hex attention weight on physical topography (elevation, slope, TPI). Peaks along the Fall Line, Potomac Gorge, and steep valleys.",
    lo: "0%", mid: "25%", hi: "50%+",
    palette: [[18, 25, 42], [120, 53, 15], [217, 119, 6], [253, 224, 71]],
    fmt: (v) => `${(v * 100).toFixed(1)}%`,
  },
  g_cen: {
    label: "Census Gate",
    desc: "Learned per-hex attention weight on hierarchical Census ACS tract nodes (income, housing age, tenure, commute mode).",
    lo: "0%", mid: "25%", hi: "50%+",
    palette: [[18, 25, 42], [88, 28, 135], [168, 85, 247], [244, 114, 182]],
    fmt: (v) => `${(v * 100).toFixed(1)}%`,
  },
  sh_terr: {
    label: "Terrain Twin Shift",
    desc: "Distant Top-15 Jaccard twin turnover (0 = unchanged, 1 = completely new twins) when Terrain is added to OSM.",
    lo: "0.0", mid: "0.5", hi: "1.0",
    palette: [[15, 23, 42], [14, 116, 144], [245, 158, 11], [244, 63, 94]],
    fmt: (v) => v.toFixed(2),
  },
  sh_cen: {
    label: "Census Twin Shift",
    desc: "Distant Top-15 Jaccard twin turnover when Hierarchical Census Tracts are added to OSM.",
    lo: "0.0", mid: "0.5", hi: "1.0",
    palette: [[15, 23, 42], [67, 56, 202], [192, 132, 252], [251, 113, 133]],
    fmt: (v) => v.toFixed(2),
  },
  tr_span: {
    label: "Tract Scale (Hexes/Tract)",
    desc: "Multi-scale mismatch: number of H3 Res 8 cells sharing the same Census Tract (1–2 downtown vs. 20–190 in rural fringe).",
    lo: "1 hex", mid: "15 hexes", hi: "80+ hexes",
    palette: [[15, 23, 42], [3, 105, 161], [16, 185, 129], [250, 204, 21]],
    fmt: (v) => `${Math.round(v)} hexes`,
  },
};

const state = {
  geojson: null,
  bundle: null,
  embeddings: { multimodal: null, hetero: null, baseline: null },
  dim: 64,
  model: "multimodal",  // "multimodal" | "hetero" | "baseline"
  mode: "similarity",   // "similarity" | "influence" | "clusters" | "umap"
  influenceLens: "g_terr",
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
  for (let i = 0; i < i16.length; i++) f32[i] = i16[i] * inv;
  return f32;
}

function dotPair(flatEmb, idxA, idxB, dim) {
  const offA = idxA * dim;
  const offB = idxB * dim;
  let s = 0.0;
  for (let k = 0; k < dim; k++) s += flatEmb[offA + k] * flatEmb[offB + k];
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
    for (let k = 0; k < dim; k++) s += emb[qOff + k] * emb[off + k];
    sims[i] = s;
  }
  return sims;
}

function rampColor(t, palette) {
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (palette.length - 1);
  const i0 = Math.min(palette.length - 2, Math.floor(scaled));
  const f = scaled - i0;
  const c0 = palette[i0];
  const c1 = palette[i0 + 1];
  const r = Math.round(c0[0] + f * (c1[0] - c0[0]));
  const g = Math.round(c0[1] + f * (c1[1] - c0[1]));
  const b = Math.round(c0[2] + f * (c1[2] - c0[2]));
  return `rgb(${r},${g},${b})`;
}

function simToColor(sim) {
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
      return `rgb(${Math.round(c0[0] + f * (c1[0] - c0[0]))},${Math.round(c0[1] + f * (c1[1] - c0[1]))},${Math.round(c0[2] + f * (c1[2] - c0[2]))})`;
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

  const clId = props.cl_m !== undefined ? props.cl_m : props.cl_h;
  const cl = state.bundle.clusters[clId];
  const archetype = cl ? cl.label.replace(/^C\d+:\s*/, "") : `Hex #${props.idx}`;
  return parts.length ? `${parts[0]} · ${archetype}` : archetype;
}

function renderHypothesesCard() {
  const mr = state.bundle.multimodal_report;
  const card = document.getElementById("hypotheses-card");
  const body = document.getElementById("hypotheses-body");
  if (!mr || !mr.hypotheses) {
    card.style.display = "none";
    return;
  }
  card.style.display = "block";
  const ht = mr.hypotheses.terrain;
  const hc = mr.hypotheses.census;
  const hn = mr.hypotheses.null_control;
  const sc = mr.scale_comparison;

  body.innerHTML = `
    <div class="hyp-row">
      <strong>Terrain (DEM)</strong><span class="hyp-tag warn">Gate ${(ht.mean_learned_gate * 100).toFixed(0)}%</span><br/>
      ${ht.inferred_role}<br/>
      <span style="color:var(--muted);">Block-CV R²: OSM→Terr ${ht.r2_predicted_from_osm.toFixed(2)} · Terr→OSM ${ht.r2_predicting_osm.toFixed(2)} · Twin shift ${ht.mean_distant_twin_shift.toFixed(2)}</span>
    </div>
    <div class="hyp-row">
      <strong>Census ACS (Tracts)</strong><span class="hyp-tag">Gate ${(hc.mean_learned_gate * 100).toFixed(0)}%</span><br/>
      ${hc.inferred_role}<br/>
      <span style="color:var(--muted);">Block-CV R²: OSM→Cen ${hc.r2_predicted_from_osm.toFixed(2)} · Cen→OSM ${hc.r2_predicting_osm.toFixed(2)} · Twin shift ${hc.mean_distant_twin_shift.toFixed(2)}</span>
    </div>
    <div class="hyp-row">
      <strong>Null Control (Smooth Noise)</strong><span class="hyp-tag muted">Gate ${(hn.mean_learned_gate_in_control_run * 100).toFixed(0)}%</span><br/>
      ${hn.inferred_role} · <span style="color:var(--muted);">Block-CV R² ${hn.r2_predicting_osm.toFixed(2)}</span>
    </div>
    <div class="hyp-row">
      <strong>Scale Test (Tract Nodes vs Naive Flat)</strong><br/>
      <span style="color:var(--muted);">Coarse-tract within-cos: Hier <b>${sc.hierarchical_within_coarse_tract_cos.toFixed(3)}</b> vs Naive <b>${sc.naive_flat_within_coarse_tract_cos.toFixed(3)}</b> (OSM-only ${sc.osm_only_within_coarse_tract_cos.toFixed(3)})<br/>
      Distant twin %ile: Hier <b>${sc.hierarchical_distant_twin_pct.toFixed(1)}%</b> vs Naive <b>${sc.naive_flat_distant_twin_pct.toFixed(1)}%</b></span>
    </div>
  `;
}

function renderEvalAndGraphStats() {
  const ev = state.bundle.evaluation;
  const mr = state.bundle.multimodal_report;
  const gm = state.bundle.graph_meta;
  const el = document.getElementById("eval-stats");

  const primaryEval =
    mr && mr.variants && mr.variants.full_multimodal
      ? mr.variants.full_multimodal.evaluation
      : ev && ev.hetero_gnn;
  const baseEval = ev && ev.tabular_baseline;

  if (primaryEval && baseEval) {
    el.innerHTML = `
      <div class="stat-box">
        <div class="k">Probe Contrast Gap</div>
        <div class="v good">${primaryEval.contrast_gap.toFixed(3)} <span style="font-size:11px;color:var(--muted);font-weight:500;">vs ${baseEval.contrast_gap.toFixed(3)}</span></div>
      </div>
      <div class="stat-box">
        <div class="k">Distant Twin %ile</div>
        <div class="v good">${primaryEval.mean_distant_twin_percentile.toFixed(1)}% <span style="font-size:11px;color:var(--muted);font-weight:500;">vs ${baseEval.mean_distant_twin_percentile.toFixed(1)}%</span></div>
      </div>
      <div class="stat-box">
        <div class="k">Effective Rank / ${primaryEval.max_rank}</div>
        <div class="v">${primaryEval.effective_rank.toFixed(1)} <span style="font-size:11px;color:var(--muted);font-weight:500;">vs ${baseEval.effective_rank.toFixed(1)}</span></div>
      </div>
      <div class="stat-box">
        <div class="k">Dist–Sim Spearman</div>
        <div class="v">${primaryEval.dist_sim_spearman.toFixed(2)} <span style="font-size:11px;color:var(--muted);font-weight:500;">vs ${baseEval.dist_sim_spearman.toFixed(2)}</span></div>
      </div>
    `;
  }
  if (gm) {
    const nc = gm.node_counts;
    const totalEdges = Object.values(gm.edge_counts || {}).reduce((a, b) => a + b, 0);
    const tractTxt = nc.tract ? `, ${nc.tract} tracts` : "";
    document.getElementById("graph-stats").textContent =
      `Graph: ${gm.core_hex_count.toLocaleString()} core hexes (+${gm.halo_hex_count} halo), ` +
      `${nc.transit} transit, ${nc.road} road, ${nc.water} water, ${nc.poi} POI${tractTxt} · ` +
      `${totalEdges.toLocaleString()} edges.`;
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
    btn.addEventListener("click", () => selectHex(lm.idx, true));
    container.appendChild(btn);
  });
}

function renderComparisonPanel() {
  if (state.selectedIdx === null) return;
  const propsA = state.geojson.features[state.selectedIdx].properties;
  const propsB = state.compareIdx !== null ? state.geojson.features[state.compareIdx].properties : null;

  const lmA = state.landmarkByIdx.get(propsA.idx);
  const clIdA = propsA.cl_m !== undefined ? propsA.cl_m : propsA.cl_h;
  const clA = state.bundle.clusters[clIdA];
  document.getElementById("selected-title").textContent = lmA ? lmA.name : `H3 ${propsA.h3}`;
  document.getElementById("selected-subtitle").textContent =
    (lmA ? `${lmA.description} · ` : "") + `${clA ? clA.label : ""} (${propsA.lat.toFixed(4)}, ${propsA.lon.toFixed(4)})`;

  // Per-hex learned gate & twin turnover card
  const gateCard = document.getElementById("gate-card");
  if (propsA.g_osm !== undefined) {
    gateCard.style.display = "block";
    const pOsm = (propsA.g_osm * 100).toFixed(1);
    const pTerr = (propsA.g_terr * 100).toFixed(1);
    const pCen = (propsA.g_cen * 100).toFixed(1);
    document.getElementById("gate-bar").innerHTML = `
      <div class="gate-seg-osm" style="width:${pOsm}%" title="OSM ${pOsm}%"></div>
      <div class="gate-seg-terr" style="width:${pTerr}%" title="Terrain ${pTerr}%"></div>
      <div class="gate-seg-cen" style="width:${pCen}%" title="Census ${pCen}%"></div>
    `;
    document.getElementById("gate-pills").innerHTML = `
      <div class="gate-pill">
        <span class="gate-pill-name"><span class="legend-dot gate-seg-osm" style="margin:0;"></span>OSM</span>
        <span class="gate-pill-val">${pOsm}%</span>
      </div>
      <div class="gate-pill">
        <span class="gate-pill-name"><span class="legend-dot gate-seg-terr" style="margin:0;"></span>Terrain</span>
        <span class="gate-pill-val">${pTerr}%</span>
      </div>
      <div class="gate-pill">
        <span class="gate-pill-name"><span class="legend-dot gate-seg-cen" style="margin:0;"></span>Census</span>
        <span class="gate-pill-val">${pCen}%</span>
      </div>
    `;
    const shTerr = Math.max(0, Math.min(1, propsA.sh_terr || 0));
    const shCen = Math.max(0, Math.min(1, propsA.sh_cen || 0));
    document.getElementById("shift-rows").innerHTML = `
      <div class="shift-row" title="Jaccard distance: ${shTerr.toFixed(3)}">
        <span class="shift-label">+ Terrain</span>
        <div class="bar-track"><div class="bar-fill terr" style="width:${(shTerr * 100).toFixed(1)}%"></div></div>
        <span class="shift-val">${Math.round(shTerr * 100)}% changed</span>
      </div>
      <div class="shift-row" title="Jaccard distance: ${shCen.toFixed(3)}">
        <span class="shift-label">+ Census</span>
        <div class="bar-track"><div class="bar-fill cen" style="width:${(shCen * 100).toFixed(1)}%"></div></div>
        <span class="shift-val">${Math.round(shCen * 100)}% changed</span>
      </div>
    `;
  } else {
    gateCard.style.display = "none";
  }

  const badge = document.getElementById("compare-score-badge");
  const legB = document.getElementById("compare-legend-b");
  if (propsB) {
    const activeEmb = state.embeddings[state.model];
    const cosAct = dotPair(activeEmb, propsA.idx, propsB.idx, state.dim);
    const cosBase = dotPair(state.embeddings.baseline, propsA.idx, propsB.idx, state.dim);
    const dist = haversineKm(propsA.lat, propsA.lon, propsB.lat, propsB.lon);
    const tag = state.model === "multimodal" ? "MM" : state.model === "hetero" ? "OSM" : "Base";
    badge.textContent = `${tag} ${cosAct.toFixed(3)} · Tab ${cosBase.toFixed(3)} (${dist.toFixed(1)} km)`;
    legB.style.display = "inline";
    document.getElementById("compare-b-name").textContent = describeHexShort(propsB);
  } else {
    badge.textContent = "";
    legB.style.display = "none";
  }

  const metrics = [
    { label: "Residential", key: "lu_res", max: 1.0, fmt: (v) => `${Math.round(v * 100)}%` },
    { label: "Comm / Retail", key: "lu_com", max: 0.6, fmt: (v) => `${Math.round(v * 100)}%` },
    { label: "Park / Forest", key: "_green", max: 1.0, fmt: (v) => `${Math.round(v * 100)}%`, get: (p) => Math.min(1, (p.lu_prk || 0) + (p.lu_for || 0)) },
    { label: "Farmland / Ag", key: "lu_frm", max: 0.8, fmt: (v) => `${Math.round(v * 100)}%` },
    { label: "Bldg Footprint", key: "bldg_r", max: 0.4, fmt: (v) => `${(v * 100).toFixed(1)}%` },
    { label: "POI Density", key: "poi_d", max: 120, fmt: (v) => `${Math.round(v)}/km²` },
  ];
  if (propsA.elev !== undefined) {
    metrics.push(
      { label: "Elevation", key: "elev", max: 180, fmt: (v) => `${Math.round(v)} m` },
      { label: "Terrain Slope", key: "slope", max: 10, fmt: (v) => `${v.toFixed(1)}°` }
    );
  }
  if (propsA.inc_k !== undefined) {
    metrics.push(
      { label: "Median Income", key: "inc_k", max: 250, fmt: (v) => `$${Math.round(v)}k` },
      { label: "Housing Age", key: "age", max: 90, fmt: (v) => `${Math.round(v)} yrs` },
      { label: "Renter Share", key: "rent", max: 1.0, fmt: (v) => `${Math.round(v * 100)}%` },
      { label: "Transit Comm.", key: "tr_com", max: 0.6, fmt: (v) => `${Math.round(v * 100)}%` }
    );
  }

  const barsEl = document.getElementById("feature-bars");
  barsEl.innerHTML = metrics
    .map((m) => {
      const vA = m.get ? m.get(propsA) : (propsA[m.key] || 0);
      const pctA = Math.min(100, Math.max(0, (vA / m.max) * 100));
      if (propsB) {
        const vB = m.get ? m.get(propsB) : (propsB[m.key] || 0);
        const pctB = Math.min(100, Math.max(0, (vB / m.max) * 100));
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
  if (propsA.tr_span !== undefined) chips.push(`<strong>Tract Span</strong> ${propsA.tr_span} hexes`);
  if (propsA.tpi !== undefined) chips.push(`<strong>TPI</strong> ${propsA.tpi > 0 ? "+" : ""}${propsA.tpi.toFixed(0)} m`);
  if (propsA.n_bar > 0) chips.push(`<strong>River Barriers</strong> ${propsA.n_bar}`);
  if (chips.length === 0) chips.push(`<strong>Context</strong> Low-density rural / open hex`);

  document.getElementById("context-chips").innerHTML = chips
    .map((c) => `<span class="ctx-chip">${c}</span>`)
    .join("");
}

function renderMatchLists() {
  const topEl = document.getElementById("top-matches");
  const botEl = document.getElementById("bottom-matches");
  const mLabel = state.model === "multimodal" ? "Multi-Modal" : state.model === "hetero" ? "OSM GNN" : "Tabular";
  document.getElementById("matches-subtitle").textContent = `≥ ${state.minDistKm.toFixed(1)} km · ${mLabel}`;

  const renderItem = (item, rank, isDissim) => {
    const props = state.geojson.features[item.idx].properties;
    const isCmp = state.compareIdx === item.idx;
    const title = describeHexShort(props);
    const subParts = [];
    if (props.inc_k !== undefined) subParts.push(`$${Math.round(props.inc_k)}k · ${Math.round(props.age)}yr`);
    if (props.elev !== undefined) subParts.push(`${Math.round(props.elev)}m`);
    subParts.push(`Bldg ${(props.bldg_r * 100).toFixed(1)}%`);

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
    feats.push({ ...f, properties: { ...f.properties, hl_role: "selected" } });
  }
  if (state.mode === "similarity") {
    state.lastTopK.forEach((item) => {
      const f = state.geojson.features[item.idx];
      feats.push({
        ...f,
        properties: { ...f.properties, hl_role: item.idx === state.compareIdx ? "compare" : "topk" },
      });
    });
    if (state.compareIdx !== null && !state.lastTopK.some((x) => x.idx === state.compareIdx)) {
      const f = state.geojson.features[state.compareIdx];
      feats.push({ ...f, properties: { ...f.properties, hl_role: "compare" } });
    }
  }
  state.map.getSource("highlights").setData({ type: "FeatureCollection", features: feats });
}

function updateInfluenceLegendUI() {
  const cfg = INFLUENCE_LENSES[state.influenceLens];
  document.getElementById("influence-lens-desc").textContent = cfg.desc;
  document.getElementById("inf-leg-lo").textContent = cfg.lo;
  document.getElementById("inf-leg-mid").textContent = cfg.mid;
  document.getElementById("inf-leg-hi").textContent = cfg.hi;
  const gradStops = cfg.palette
    .map((c, idx) => `rgb(${c[0]},${c[1]},${c[2]}) ${Math.round((idx / (cfg.palette.length - 1)) * 100)}%`)
    .join(", ");
  document.getElementById("influence-legend-bar").style.background = `linear-gradient(90deg, ${gradStops})`;
}

function updateMapStyling() {
  if (!state.map || !state.map.getSource("hexes")) return;
  const features = state.geojson.features;

  // Always update rankings for the active model so the right panel stays live in every mode
  if (state.selectedIdx !== null) {
    const t0 = performance.now();
    const sims = computeAllSimilarities(state.selectedIdx, state.model);
    const elapsed = performance.now() - t0;
    document.getElementById("query-ms").textContent = `${elapsed.toFixed(1)} ms`;
    state.lastSims = sims;

    const qLat = state.lats[state.selectedIdx];
    const qLon = state.lons[state.selectedIdx];
    const candidates = [];
    for (let i = 0; i < features.length; i++) {
      if (i === state.selectedIdx) continue;
      const dist = haversineKm(qLat, qLon, state.lats[i], state.lons[i]);
      if (dist >= state.minDistKm) candidates.push({ idx: i, sim: sims[i], dist });
    }
    candidates.sort((a, b) => b.sim - a.sim);
    state.lastTopK = candidates.slice(0, state.topK);
    state.lastBottom = candidates.slice(-5).reverse();
    if (state.compareIdx === null || state.compareIdx === state.selectedIdx) {
      state.compareIdx = state.lastTopK.length > 0 ? state.lastTopK[0].idx : null;
    }
    renderComparisonPanel();
    renderMatchLists();
  }

  if (state.mode === "similarity" && state.lastSims) {
    for (let i = 0; i < features.length; i++) {
      features[i].properties._color = simToColor(state.lastSims[i]);
      features[i].properties._opacity = i === state.selectedIdx ? 0.88 : 0.62;
    }
  } else if (state.mode === "influence") {
    const lens = state.influenceLens;
    const cfg = INFLUENCE_LENSES[lens];
    const vals = features.map((f) => f.properties[lens] || 0);
    const sorted = [...vals].sort((a, b) => a - b);
    const lo = lens === "tr_span" ? 1 : sorted[Math.floor(sorted.length * 0.03)];
    const hi = lens === "tr_span" ? Math.log1p(90) : Math.max(lo + 1e-4, sorted[Math.floor(sorted.length * 0.97)]);

    for (let i = 0; i < features.length; i++) {
      const raw = vals[i];
      const norm = lens === "tr_span" ? Math.log1p(raw) / hi : (raw - lo) / (hi - lo);
      features[i].properties._color = rampColor(norm, cfg.palette);
      features[i].properties._opacity = 0.72;
    }
    updateInfluenceLegendUI();
  } else if (state.mode === "clusters") {
    const clKey = state.model === "multimodal" ? "cl_m" : state.model === "hetero" ? "cl_h" : "cl_b";
    for (let i = 0; i < features.length; i++) {
      const cid = features[i].properties[clKey] ?? features[i].properties.cl_h;
      features[i].properties._color = CLUSTER_PALETTE[cid % CLUSTER_PALETTE.length];
      features[i].properties._opacity = state.filterCluster === null || state.filterCluster === cid ? 0.72 : 0.08;
    }
  } else if (state.mode === "umap") {
    const rgbKey = state.model === "multimodal" ? "rgb_m" : state.model === "hetero" ? "rgb_h" : "rgb_b";
    for (let i = 0; i < features.length; i++) {
      features[i].properties._color = features[i].properties[rgbKey] || features[i].properties.rgb_h;
      features[i].properties._opacity = 0.76;
    }
  }

  state.map.getSource("hexes").setData(state.geojson);
  updateOverlayHighlights();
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
      if (btn.dataset.model === "multimodal" && !state.embeddings.multimodal) return;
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
      document.getElementById("influence-controls").style.display = state.mode === "influence" ? "flex" : "none";
      document.getElementById("cluster-legend-card").style.display = state.mode === "clusters" ? "block" : "none";
      updateMapStyling();
    });
  });

  document.querySelectorAll("#influence-lens-pills .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.influenceLens = btn.dataset.lens;
      document.querySelectorAll("#influence-lens-pills .pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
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
    const baseUrls = [
      "./data/hexes.geojson",
      "./data/metadata.json",
      "./data/embeddings_hetero.bin",
      "./data/embeddings_baseline.bin",
    ];
    const [geoRes, metaRes, heteroBinRes, baseBinRes] = await Promise.all(
      baseUrls.map((u) => fetch(u, { credentials: "same-origin" }))
    );
    const failed = [geoRes, metaRes, heteroBinRes, baseBinRes]
      .map((r, i) => (r.ok ? null : `${baseUrls[i]} (HTTP ${r.status})`))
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

    if (meta.has_multimodal) {
      const mmRes = await fetch("./data/embeddings_multimodal.bin", { credentials: "same-origin" });
      if (mmRes.ok) {
        state.embeddings.multimodal = decodeInt16Embeddings(await mmRes.arrayBuffer());
      }
    }
    if (!state.embeddings.multimodal) {
      state.model = "hetero";
      document.querySelectorAll("#model-toggle .seg-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.model === "hetero");
      });
    }

    const n = state.geojson.features.length;
    state.lats = new Float32Array(n);
    state.lons = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const p = state.geojson.features[i].properties;
      state.lats[i] = p.lat;
      state.lons[i] = p.lon;
      p._color = p.rgb_m || p.rgb_h;
      p._opacity = 0.65;
    }

    state.bundle.landmarks.forEach((lm) => state.landmarkByIdx.set(lm.idx, lm));

    renderHypothesesCard();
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
      const firstSymbolLayer = map.getStyle().layers.find((layer) => layer.type === "symbol");
      const beforeLabelsId = firstSymbolLayer ? firstSymbolLayer.id : undefined;

      map.addSource("hexes", { type: "geojson", data: state.geojson });
      map.addLayer(
        {
          id: "hex-fill",
          type: "fill",
          source: "hexes",
          paint: { "fill-color": ["get", "_color"], "fill-opacity": ["get", "_opacity"] },
        },
        beforeLabelsId
      );
      map.addLayer(
        {
          id: "hex-outline",
          type: "line",
          source: "hexes",
          paint: { "line-color": "rgba(255,255,255,0.12)", "line-width": 0.5 },
        },
        beforeLabelsId
      );

      map.addSource("highlights", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addLayer({
        id: "hl-stroke",
        type: "line",
        source: "highlights",
        paint: {
          "line-color": ["match", ["get", "hl_role"], "selected", "#ffffff", "compare", "#34d399", "#fde047"],
          "line-width": ["match", ["get", "hl_role"], "selected", 3.5, "compare", 3.0, 2.2],
        },
      });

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
        let extra = "";
        if (state.mode === "influence") {
          const cfg = INFLUENCE_LENSES[state.influenceLens];
          extra = `<br/>${cfg.label}: <b>${cfg.fmt(p[state.influenceLens] || 0)}</b>`;
        } else if (state.lastSims && state.selectedIdx !== null) {
          extra = `<br/>Similarity: <b>${state.lastSims[p.idx].toFixed(3)}</b>`;
        }
        const geoTxt = p.elev !== undefined ? ` · ${Math.round(p.elev)}m` : "";
        const incTxt = p.inc_k !== undefined ? ` · $${Math.round(p.inc_k)}k` : "";
        popup
          .setLngLat(e.lngLat)
          .setHTML(
            `<div style="color:#0f172a;font-size:12px;line-height:1.35;">
              <b>${describeHexShort(p)}</b>${extra}
              <br/>Bldg ${(p.bldg_r * 100).toFixed(1)}%${geoTxt}${incTxt}
            </div>`
          )
          .addTo(map);
      });
      map.on("mouseleave", "hex-fill", () => {
        map.getCanvas().style.cursor = "";
        popup.remove();
      });

      map.on("click", "hex-fill", (e) => selectHex(e.features[0].properties.idx, false));

      const defaultLm = state.bundle.landmarks.find((l) => l.id === "clarendon") || state.bundle.landmarks[0];
      selectHex(defaultLm ? defaultLm.idx : 0, false);
      document.getElementById("loading").classList.add("hidden");
    });
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
    console.error(err);
  }
}

init();
