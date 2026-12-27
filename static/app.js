/* Big Data ML-Based Fake Product Detection — Animated Universal Dashboard Frontend */

const state = {
  metadata: null,
  catalog: null,
  metrics: null,
  batchResult: null,
  batchFilter: "all",
  activeTab: "analyze",
};

const MODEL_COLORS = {
  ensemble: "#22d3ee",
  gradient_boosting: "#34d399",
  random_forest: "#a78bfa",
  extra_trees: "#818cf8",
  neural_net_mlp: "#f472b6",
  svm_linear: "#fbbf24",
  logistic_regression: "#60a5fa",
  isolation_forest: "#fb7185",
};

const ARCHETYPE_LABELS = {
  genuine_standard: "Genuine Standard",
  genuine_clearance: "Genuine Clearance",
  obvious_fake: "Obvious Counterfeit",
  super_fake: "Super-Fake (Subtle)",
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtPct(v, d = 1) {
  return `${(Number(v) * 100).toFixed(d)}%`;
}

function riskColor(score) {
  if (score >= 65) return "#fb7185";
  if (score >= 35) return "#fbbf24";
  return "#34d399";
}

/* ---- Toast Notifications ---- */
function toast(message) {
  const stack = $("toastStack");
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => {
    el.classList.add("out");
    setTimeout(() => el.remove(), 260);
  }, 2600);
}

/* ---- Smooth Number Count-Up ---- */
function animateNumber(el, target, decimals = 0, duration = 650, suffix = "") {
  if (!el) return;
  const start = performance.now();
  const from = 0;
  function step(now) {
    const t = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    const val = from + (target - from) * eased;
    el.textContent = (decimals > 0 ? val.toFixed(decimals) : Math.round(val).toLocaleString()) + suffix;
    if (t < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

/* ---- Sliding Tab Indicator ---- */
function updateNavIndicator() {
  const active = document.querySelector(".nav-tab.active");
  const nav = $("navTabs");
  const ind = $("navIndicator");
  if (!active || !nav || !ind) return;
  const navRect = nav.getBoundingClientRect();
  const actRect = active.getBoundingClientRect();
  ind.style.width = `${actRect.width}px`;
  ind.style.transform = `translateX(${actRect.left - navRect.left - 4}px)`;
}

/* ---- Mouse Spotlight Glow ---- */
function bindSpotlights() {
  document.addEventListener("pointermove", (e) => {
    const card = e.target.closest?.(".spotlight");
    if (!card) return;
    const r = card.getBoundingClientRect();
    card.style.setProperty("--mx", `${e.clientX - r.left}px`);
    card.style.setProperty("--my", `${e.clientY - r.top}px`);
  });
}

/* ---- Init ---- */
async function init() {
  bindTabs();
  bindEvents();
  bindSpotlights();
  window.addEventListener("resize", updateNavIndicator);

  const [metaRes, metricsRes, catRes] = await Promise.all([
    fetch("/api/metadata"),
    fetch("/api/metrics"),
    fetch("/api/catalog"),
  ]);
  state.metadata = await metaRes.json();
  state.metrics = await metricsRes.json();
  state.catalog = await catRes.json();

  // Animate hero database stats
  animateNumber($("statListings"), state.metrics.dataset_summary.total_listings, 0, 900);
  animateNumber($("statBrands"), state.metadata.catalog_summary.brand_count, 0, 800);
  animateNumber($("statCategories"), state.metadata.catalog_summary.category_count, 0, 700);
  animateNumber($("statModels"), state.metrics.models.length, 0, 600);

  populateSelectors();
  renderPresets();
  renderCatalog();
  renderBenchmarks();
  renderDatasetDashboard();
  await loadDatasetRows();

  requestAnimationFrame(updateNavIndicator);

  if (state.metadata.presets.length) {
    fillForm(state.metadata.presets[0].data);
    await runAnalyze(true);
  }
}

function bindTabs() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      state.activeTab = target;
      document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
      requestAnimationFrame(updateNavIndicator);
      if (target === "models") renderRocCurves(); // replay line-draw animation
    });
  });
}

function switchTab(name) {
  const btn = document.querySelector(`.nav-tab[data-tab="${name}"]`);
  if (btn) btn.click();
}

function bindEvents() {
  $("analyzeForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runAnalyze(false);
  });
  $("liveThreshold").addEventListener("input", (e) => {
    $("liveThresholdVal").textContent = Number(e.target.value).toFixed(2);
  });
  $("liveThreshold").addEventListener("change", () => runAnalyze(false));

  $("f_brand").addEventListener("change", () => {
    const val = $("f_brand").value;
    const b = state.metadata?.brands.find((x) => x.name === val);
    if (b) {
      $("f_category").value = b.category;
      $("f_msrp").value = b.msrp;
      $("f_shipping_origin").value = b.origin;
    }
  });
  $("f_category").addEventListener("change", () => {
    if ($("f_brand").value === "Auto-Detect") {
      const est = state.metadata?.category_default_msrp?.[$("f_category").value];
      if (est) $("f_msrp").value = est;
    }
  });

  $("fetchUrlBtn").addEventListener("click", handleFetchUrl);
  $("runSampleBatchBtn").addEventListener("click", runSampleBatch);
  $("batchFileInput").addEventListener("change", handleBatchUpload);
  $("exportBatchBtn").addEventListener("click", exportBatchCsv);
  $("retrainBtn").addEventListener("click", handleRetrain);
  $("catalogSearch").addEventListener("input", debounce(renderCatalog, 160));

  $("batchFilterPills").querySelectorAll(".pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.batchFilter = pill.dataset.filter;
      $("batchFilterPills").querySelectorAll(".pill").forEach((p) => p.classList.toggle("active", p === pill));
      renderBatchTable();
    });
  });

  $("cmModelSelect").addEventListener("change", () => renderConfusionMatrix($("cmModelSelect").value));
  $("tunerSlider").addEventListener("input", (e) => updateTuner(Number(e.target.value)));
  $("distSelect").addEventListener("change", () => renderDistributionChart($("distSelect").value));

  $("dsSearch").addEventListener("input", debounce(loadDatasetRows, 200));
  $("dsLabelFilter").addEventListener("change", loadDatasetRows);
  $("dsCategoryFilter").addEventListener("change", loadDatasetRows);
}

function debounce(fn, ms) {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

function populateSelectors() {
  const brandOpts = [
    `<option value="Auto-Detect">★ Auto-Detect / Any Unknown Brand</option>`,
    ...state.metadata.brands.map(
      (b) => `<option value="${escapeHtml(b.name)}">${escapeHtml(b.name)} — ${escapeHtml(b.category)} ($${b.msrp})</option>`
    ),
  ];
  $("f_brand").innerHTML = brandOpts.join("");

  const catOpts = state.metadata.categories.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
  $("f_category").innerHTML = `<option value="Auto-Detect">Auto-Detect Category</option>` + catOpts;
  $("dsCategoryFilter").innerHTML = `<option value="all">All 18 Categories</option>` + catOpts;
}

function renderPresets() {
  $("presetButtons").innerHTML = state.metadata.presets
    .map((p) => {
      const cls = p.tag.includes("Authentic") || p.tag.includes("Legit") || p.tag.includes("Auto-Detect") ? "preset-success" : "preset-danger";
      return `<button type="button" class="preset-btn ${cls}" data-preset="${escapeHtml(p.id)}">
        <div class="p-top"><span class="p-cat">${escapeHtml(p.category_badge || "Demo")}</span></div>
        <strong>${escapeHtml(p.label)}</strong>
        <small>${escapeHtml(p.tag)}</small>
      </button>`;
    })
    .join("");

  $("presetButtons").querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = state.metadata.presets.find((x) => x.id === btn.dataset.preset);
      if (p) {
        fillForm(p.data);
        runAnalyze(false);
        toast(`Loaded preset: ${p.label}`);
      }
    });
  });
}

function renderCatalog() {
  const q = ($("catalogSearch").value || "").trim().toLowerCase();
  const byCat = state.catalog?.by_category || {};
  const html = Object.entries(byCat)
    .map(([cat, brands], idx) => {
      const filteredBrands = brands.filter(
        (b) =>
          !q ||
          cat.toLowerCase().includes(q) ||
          b.name.toLowerCase().includes(q) ||
          b.models.some((m) => m.toLowerCase().includes(q))
      );
      if (!filteredBrands.length) return "";
      return `<div class="cat-card spotlight" style="animation-delay:${Math.min(idx * 35, 350)}ms">
        <h4>${escapeHtml(cat)} <span>${filteredBrands.length} brands</span></h4>
        ${filteredBrands
          .map(
            (b) => `<div class="brand-item">
              <div class="brand-head"><span>${escapeHtml(b.name)}</span><small>MSRP $${b.msrp} · ${escapeHtml(b.origin)}</small></div>
              <div class="sku-chips">
                ${b.models
                  .map(
                    (m) => `<button type="button" class="sku-chip" data-brand="${escapeHtml(b.name)}" data-cat="${escapeHtml(cat)}" data-msrp="${b.msrp}" data-origin="${escapeHtml(b.origin)}" data-model="${escapeHtml(m)}">${escapeHtml(m)}</button>`
                  )
                  .join("")}
              </div>
            </div>`
          )
          .join("")}
      </div>`;
    })
    .join("");

  $("catalogGrid").innerHTML = html || `<p class="muted">No matching brands or models found.</p>`;

  $("catalogGrid").querySelectorAll(".sku-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const d = chip.dataset;
      fillForm({
        title: `${d.brand} ${d.model}`,
        brand: d.brand,
        category: d.cat,
        price: Number(d.msrp),
        msrp: Number(d.msrp),
        shipping_origin: d.origin,
      });
      switchTab("analyze");
      runAnalyze(false);
      toast(`Loaded ${d.brand} ${d.model} into Scanner`);
    });
  });
}

function fillForm(d) {
  const fields = [
    "title", "brand", "category", "price", "msrp", "url", "description", "review_sample",
    "seller_age_days", "seller_rating", "seller_total_sales", "return_policy_days",
    "cancellation_rate", "shipping_origin", "review_count", "avg_rating",
    "verified_purchase_ratio", "five_star_ratio", "one_star_ratio",
    "review_burst_score", "duplicate_review_ratio", "avg_review_length", "image_count",
  ];
  fields.forEach((f) => {
    const el = $(`f_${f}`);
    if (el && d[f] !== undefined && d[f] !== null) el.value = d[f];
  });
  ["is_authorized_seller", "has_verified_badge", "has_stock_photo_only"].forEach((c) => {
    const el = $(`f_${c}`);
    if (el && d[c] !== undefined) el.checked = Boolean(d[c]);
  });
}

function readFormPayload() {
  return {
    title: $("f_title").value.trim(),
    brand: $("f_brand").value,
    category: $("f_category").value,
    price: Number($("f_price").value || 0),
    msrp: Number($("f_msrp").value || 0),
    url: $("f_url").value.trim(),
    description: $("f_description").value.trim(),
    review_sample: $("f_review_sample").value.trim(),
    seller_age_days: Number($("f_seller_age_days").value || 1),
    seller_rating: Number($("f_seller_rating").value || 4),
    seller_total_sales: Number($("f_seller_total_sales").value || 0),
    return_policy_days: Number($("f_return_policy_days").value || 0),
    cancellation_rate: Number($("f_cancellation_rate").value || 0),
    shipping_origin: $("f_shipping_origin").value,
    is_authorized_seller: $("f_is_authorized_seller").checked ? 1 : 0,
    has_verified_badge: $("f_has_verified_badge").checked ? 1 : 0,
    has_stock_photo_only: $("f_has_stock_photo_only").checked ? 1 : 0,
    review_count: Number($("f_review_count").value || 0),
    avg_rating: Number($("f_avg_rating").value || 4),
    verified_purchase_ratio: Number($("f_verified_purchase_ratio").value || 0),
    five_star_ratio: Number($("f_five_star_ratio").value || 0),
    one_star_ratio: Number($("f_one_star_ratio").value || 0),
    review_burst_score: Number($("f_review_burst_score").value || 0),
    duplicate_review_ratio: Number($("f_duplicate_review_ratio").value || 0),
    avg_review_length: Number($("f_avg_review_length").value || 10),
    image_count: Number($("f_image_count").value || 0),
    threshold: Number($("liveThreshold").value || 0.5),
  };
}

async function handleFetchUrl() {
  const url = $("fetchUrlInput").value.trim();
  const status = $("fetchStatus");
  if (!url) {
    status.className = "fetch-note error";
    status.textContent = "Enter an http:// or https:// product URL first.";
    return;
  }
  status.className = "fetch-note";
  status.textContent = "Extracting public metadata...";
  $("fetchUrlBtn").disabled = true;
  try {
    const res = await fetch("/api/fetch-url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    const data = await res.json();
    if (!data.ok) {
      status.className = "fetch-note error";
      status.textContent = data.error || "Could not extract metadata.";
      $("f_url").value = url;
    } else {
      const ex = data.extracted;
      $("f_url").value = ex.url || url;
      if (ex.title) $("f_title").value = ex.title;
      if (ex.description) $("f_description").value = ex.description;
      if (ex.price) $("f_price").value = ex.price;
      $("f_brand").value = ex.brand || "Auto-Detect";
      if (ex.category) $("f_category").value = ex.category;
      if (ex.image_count !== undefined) $("f_image_count").value = ex.image_count;
      status.className = "fetch-note ok";
      status.textContent = `Extracted (HTTP ${data.status_code}, URL risk ${ex.suspicious_url_score}). Running 8-model analysis...`;
      toast("Metadata fetched — analyzing!");
      await runAnalyze(false);
    }
  } catch (err) {
    status.className = "fetch-note error";
    status.textContent = `Network error: ${err.message}`;
  } finally {
    $("fetchUrlBtn").disabled = false;
  }
}

async function runAnalyze(silent = false) {
  const payload = readFormPayload();
  if (!payload.title && !payload.brand) return;

  const btn = $("analyzeSubmitBtn");
  const col = $("resultsCol");
  btn.classList.add("loading");
  btn.disabled = true;
  btn.querySelector(".btn-text").textContent = "Scanning...";
  if (!silent) col.classList.add("scanning");

  try {
    const [res] = await Promise.all([
      fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
      silent ? Promise.resolve() : new Promise((r) => setTimeout(r, 420)),
    ]);
    const data = await res.json();
    if (res.ok) {
      renderAnalysisResult(data);
      if (!silent) toast(`Verdict: ${data.verdict} (${data.risk_score.toFixed(1)}/100)`);
    }
  } finally {
    btn.classList.remove("loading");
    btn.disabled = false;
    btn.querySelector(".btn-text").textContent = "Analyze With 8 ML Models";
    col.classList.remove("scanning");
  }
}

function renderGaugeSvg(score) {
  const color = riskColor(score);
  const r = 56;
  const c = Math.PI * r;
  return `
    <svg viewBox="0 0 140 92" width="152" height="98">
      <defs>
        <filter id="glowArc"><feGaussianBlur stdDeviation="2.5" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
      </defs>
      <path d="M 14 74 A 56 56 0 0 1 126 74" fill="none" stroke="rgba(148,130,255,0.16)" stroke-width="12" stroke-linecap="round"/>
      <path id="gaugeArcPath" class="gauge-arc" d="M 14 74 A 56 56 0 0 1 126 74" fill="none" stroke="${color}" stroke-width="12" stroke-linecap="round"
        filter="url(#glowArc)" stroke-dasharray="0 ${c.toFixed(1)}"/>
      <text id="gaugeNumber" x="70" y="61" text-anchor="middle" fill="${color}" font-size="27" font-weight="800" font-family="ui-monospace, monospace">0.0</text>
      <text x="70" y="80" text-anchor="middle" fill="#989ec4" font-size="9.5" font-weight="700" letter-spacing="1.2">RISK / 100</text>
    </svg>
  `;
}

function renderAnalysisResult(res) {
  $("verdictCard").className = `glass verdict-card spotlight level-${res.verdict_level}`;
  $("riskGauge").innerHTML = renderGaugeSvg(res.risk_score);

  // Trigger smooth arc + count-up animation
  requestAnimationFrame(() => {
    const r = 56, c = Math.PI * r;
    const filled = (Math.max(0, Math.min(100, res.risk_score)) / 100) * c;
    const arc = $("gaugeArcPath");
    if (arc) arc.setAttribute("stroke-dasharray", `${filled.toFixed(1)} ${c.toFixed(1)}`);
    animateNumber($("gaugeNumber"), res.risk_score, 1, 700);
  });

  const badge = $("verdictBadge");
  badge.className = `verdict-badge ${res.verdict_level}`;
  badge.textContent = res.verdict;

  $("verdictTitle").textContent = res.listing_summary.title;
  const msrp = res.listing_summary.msrp, price = res.listing_summary.price;
  const disc = msrp > 0 ? Math.max(0, ((msrp - price) / msrp) * 100).toFixed(0) : 0;
  $("verdictMeta").textContent = `${res.listing_summary.brand} · ${res.listing_summary.category} · $${price.toFixed(2)} vs MSRP $${msrp.toFixed(2)} (${disc}% off)`;

  $("consensusBox").innerHTML = `
    <span class="mini-chip"><strong>${res.consensus.counterfeit_votes}/${res.consensus.total_models}</strong> supervised say Fake</span>
    <span class="mini-chip">Agreement: <strong>${res.consensus.agreement_pct}%</strong></span>
    <span class="mini-chip">Threshold: <strong>${res.threshold_used.toFixed(2)}</strong></span>
  `;
  $("recommendationBox").textContent = res.recommendation;

  // Animated consensus bars
  $("modelVotesChart").innerHTML = res.model_votes
    .map((m) => `<div class="bar-row">
      <span class="bar-label">${escapeHtml(m.name)}</span>
      <div class="bar-track"><div class="bar-fill" data-w="${m.risk_score}" style="background:${riskColor(m.risk_score)}"></div></div>
      <span class="bar-val" style="color:${riskColor(m.risk_score)}">${m.risk_score.toFixed(1)}%</span>
    </div>`)
    .join("");
  requestAnimationFrame(() => {
    $("modelVotesChart").querySelectorAll(".bar-fill").forEach((el, idx) => {
      setTimeout(() => { el.style.width = `${el.dataset.w}%`; }, idx * 45);
    });
  });

  // Animated feature contribution bars
  const contribs = res.feature_contributions.filter((c) => Math.abs(c.contribution) > 0.01).slice(0, 10);
  const maxAbs = Math.max(0.2, ...contribs.map((c) => Math.abs(c.contribution)));
  $("contributionChart").innerHTML = contribs.length
    ? contribs
        .map((c) => {
          const pct = (Math.abs(c.contribution) / maxAbs) * 48;
          const isRisk = c.contribution >= 0;
          const endLeft = isRisk ? 50 : 50 - pct;
          return `<div class="contrib-row" title="Value: ${c.value} | Genuine avg: ${c.genuine_mean} | Fake avg: ${c.fake_mean}">
            <span class="bar-label">${escapeHtml(c.label)}</span>
            <div class="contrib-axis"><div class="contrib-center"></div><div class="contrib-bar ${isRisk ? "risk" : "trust"}" data-left="${endLeft.toFixed(1)}" data-width="${pct.toFixed(1)}" style="left:50%;width:0%"></div></div>
            <span class="contrib-val ${isRisk ? "text-danger" : "text-success"}">${isRisk ? "+" : ""}${c.contribution.toFixed(2)}</span>
          </div>`;
        })
        .join("")
    : `<p class="muted">No strong numeric deviations detected.</p>`;
  requestAnimationFrame(() => {
    $("contributionChart").querySelectorAll(".contrib-bar").forEach((el, idx) => {
      setTimeout(() => {
        el.style.left = `${el.dataset.left}%`;
        el.style.width = `${el.dataset.width}%`;
      }, idx * 35);
    });
  });

  // Staggered red & green flags
  $("redFlagsList").innerHTML = res.red_flags.length
    ? res.red_flags.map((f, i) => `<div class="flag-item red" style="animation-delay:${i * 50}ms"><strong>${escapeHtml(f.title)}</strong><span>${escapeHtml(f.detail)}</span></div>`).join("")
    : `<p class="muted">No major counterfeit red flags triggered.</p>`;
  $("greenFlagsList").innerHTML = res.green_flags.length
    ? res.green_flags.map((f, i) => `<div class="flag-item green" style="animation-delay:${i * 50}ms"><strong>${escapeHtml(f.title)}</strong><span>${escapeHtml(f.detail)}</span></div>`).join("")
    : `<p class="muted">Few authenticity/trust signals present.</p>`;
}

/* ---- Bulk Scan ---- */
async function runSampleBatch() {
  const btn = $("runSampleBatchBtn");
  btn.disabled = true;
  btn.textContent = "Scanning 24 items...";
  try {
    const res = await fetch(`/api/batch/sample?threshold=${Number($("liveThreshold").value || 0.5)}`);
    state.batchResult = await res.json();
    renderBatchResults();
    toast(`Scanned ${state.batchResult.total} universal listings!`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Scan 24 Universal Items";
  }
}

async function handleBatchUpload(e) {
  const file = e.target.files?.[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  fd.append("threshold", $("liveThreshold").value || "0.5");
  const res = await fetch("/api/batch/upload", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) { toast(data.error || "Upload failed"); return; }
  state.batchResult = data;
  renderBatchResults();
  toast(`Scanned ${data.total} uploaded rows!`);
  e.target.value = "";
}

function renderBatchResults() {
  const br = state.batchResult;
  if (!br) return;
  $("batchKpis").style.display = "grid";
  $("batchTableCard").style.display = "block";
  $("exportBatchBtn").disabled = false;
  $("batchKpis").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Scanned</div><div class="kpi-value">${br.total}</div><div class="kpi-sub">8-model ensemble</div></div>
    <div class="kpi-card"><div class="kpi-label">High Risk</div><div class="kpi-value text-danger">${br.high_risk}</div><div class="kpi-sub">${((br.high_risk / Math.max(1, br.total)) * 100).toFixed(0)}% flagged</div></div>
    <div class="kpi-card"><div class="kpi-label">Suspicious</div><div class="kpi-value text-warning">${br.medium_risk}</div><div class="kpi-sub">Manual review</div></div>
    <div class="kpi-card"><div class="kpi-label">Authentic</div><div class="kpi-value text-success">${br.low_risk}</div><div class="kpi-sub">Cleared</div></div>
    <div class="kpi-card"><div class="kpi-label">Avg Risk</div><div class="kpi-value">${br.avg_risk_score}</div><div class="kpi-sub">0 – 100 scale</div></div>
  `;
  renderBatchTable();
}

function renderBatchTable() {
  const br = state.batchResult;
  if (!br) return;
  const rows = state.batchFilter === "all" ? br.results : br.results.filter((r) => r.verdict_level === state.batchFilter);
  $("batchTableBody").innerHTML = rows
    .map((r, idx) => `<tr class="clickable" data-idx="${idx}">
      <td><code>${escapeHtml(r.listing_id)}</code></td>
      <td>${escapeHtml(r.title)}</td>
      <td class="muted">${escapeHtml(r.category)}</td>
      <td>$${r.price.toFixed(2)} <span class="muted">/ $${r.msrp.toFixed(0)}</span></td>
      <td><strong style="color:${riskColor(r.risk_score)}">${r.risk_score.toFixed(1)}</strong></td>
      <td><span class="status-tag ${r.verdict_level}">${escapeHtml(r.verdict)}</span></td>
      <td>${escapeHtml(r.consensus)}</td>
      <td class="muted">${escapeHtml(r.top_flag)}</td>
    </tr>`)
    .join("");
  $("batchTableBody").querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      const r = rows[Number(tr.dataset.idx)];
      if (r?.details) {
        const ef = r.details.engineered_features;
        fillForm({
          ...r.details.listing_summary,
          seller_age_days: ef.seller_age_days, seller_rating: ef.seller_rating,
          seller_total_sales: ef.seller_total_sales, is_authorized_seller: ef.is_authorized_seller,
          return_policy_days: ef.return_policy_days, has_verified_badge: ef.has_verified_badge,
          cancellation_rate: ef.cancellation_rate, review_count: ef.review_count,
          avg_rating: ef.avg_rating, five_star_ratio: ef.five_star_ratio, one_star_ratio: ef.one_star_ratio,
          verified_purchase_ratio: ef.verified_purchase_ratio, avg_review_length: ef.avg_review_length,
          review_burst_score: ef.review_burst_score, duplicate_review_ratio: ef.duplicate_review_ratio,
          image_count: ef.image_count, has_stock_photo_only: ef.has_stock_photo_only,
        });
        renderAnalysisResult(r.details);
        switchTab("analyze");
      }
    });
  });
}

function exportBatchCsv() {
  if (!state.batchResult) return;
  const header = ["listing_id", "title", "brand", "category", "price", "msrp", "risk_score", "verdict", "consensus", "top_flag"];
  const lines = [header.join(","), ...state.batchResult.results.map((r) => header.map((h) => `"${String(r[h] ?? "").replaceAll('"', '""')}"`).join(","))];
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" }));
  a.download = "big_data_ml_fake_product_scored.csv";
  a.click();
  toast("Exported scored CSV!");
}

/* ---- ML Arena ---- */
function renderBenchmarks() {
  const rep = state.metrics;
  const ens = rep.models.find((m) => m.key === "ensemble") || rep.models[0];
  const topSingle = rep.models.find((m) => m.key === rep.top_single_model_key) || rep.models[0];

  $("modelHeroKpis").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Ensemble ROC-AUC</div><div class="kpi-value" style="color:var(--cyan)">${ens.roc_auc.toFixed(4)}</div><div class="kpi-sub">Holdout test (n=${rep.test_size.toLocaleString()})</div></div>
    <div class="kpi-card"><div class="kpi-label">Ensemble F1</div><div class="kpi-value text-success">${fmtPct(ens.f1, 2)}</div><div class="kpi-sub">Accuracy ${fmtPct(ens.accuracy, 2)}</div></div>
    <div class="kpi-card"><div class="kpi-label">Best Single Model</div><div class="kpi-value" style="font-size:1.12rem;padding-top:6px">${escapeHtml(topSingle.name)}</div><div class="kpi-sub">AUC ${topSingle.roc_auc.toFixed(4)} · F1 ${fmtPct(topSingle.f1, 1)}</div></div>
    <div class="kpi-card"><div class="kpi-label">Training Corpus</div><div class="kpi-value">${rep.train_size.toLocaleString()}</div><div class="kpi-sub">18 categories · 75 brands</div></div>
    <div class="kpi-card"><div class="kpi-label">ML Detectors</div><div class="kpi-value">${rep.models.length}</div><div class="kpi-sub">Incl. Neural Net MLP</div></div>
  `;

  $("benchmarkTableBody").innerHTML = rep.models
    .map((m) => `<tr class="${m.key === "ensemble" ? "row-highlight" : ""}">
      <td><span class="swatch" style="background:${MODEL_COLORS[m.key] || "#22d3ee"}"></span><strong>${escapeHtml(m.name)}</strong></td>
      <td class="muted">${escapeHtml(m.family)}</td>
      <td>${fmtPct(m.accuracy, 2)}</td>
      <td>${fmtPct(m.precision, 2)}</td>
      <td>${fmtPct(m.recall, 2)}</td>
      <td><strong>${fmtPct(m.f1, 2)}</strong></td>
      <td><strong>${m.roc_auc.toFixed(4)}</strong></td>
      <td>${m.pr_auc.toFixed(4)}</td>
      <td>${m.cv_f1_mean !== null ? `${fmtPct(m.cv_f1_mean, 2)}` : "<span class='muted'>Unsup.</span>"}</td>
      <td class="muted">${m.train_time_ms.toFixed(0)} ms</td>
    </tr>`)
    .join("");

  $("cmModelSelect").innerHTML = rep.models.map((m) => `<option value="${m.key}">${escapeHtml(m.name)}</option>`).join("");
  $("cmModelSelect").value = "ensemble";

  renderRocCurves();
  renderConfusionMatrix("ensemble");
  renderThresholdChart();
  updateTuner(0.5);
  renderGlobalImportance();
}

function renderRocCurves() {
  const w = 520, h = 285, padL = 44, padR = 16, padT = 16, padB = 34;
  const pw = w - padL - padR, ph = h - padT - padB;
  const sx = (x) => padL + x * pw, sy = (y) => padT + (1 - y) * ph;
  const grid = [0, 0.25, 0.5, 0.75, 1]
    .map((v) => `<line x1="${padL}" y1="${sy(v)}" x2="${w - padR}" y2="${sy(v)}" stroke="rgba(148,130,255,0.12)" stroke-dasharray="3 3"/>
      <text x="${padL - 7}" y="${sy(v) + 4}" text-anchor="end" fill="#989ec4" font-size="10">${v.toFixed(2)}</text>
      <text x="${sx(v)}" y="${h - padB + 15}" text-anchor="middle" fill="#989ec4" font-size="10">${v.toFixed(2)}</text>`)
    .join("");
  const lines = state.metrics.models
    .map((m, i) => `<polyline class="roc-line" style="animation-delay:${i * 75}ms" fill="none" stroke="${MODEL_COLORS[m.key] || "#22d3ee"}" stroke-width="${m.key === "ensemble" ? 2.6 : 1.7}" points="${m.roc_curve.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(" ")}"/>`)
    .join("");
  const legend = state.metrics.models
    .map((m) => `<span style="margin-right:10px;font-size:0.71rem;color:#d6dcff"><i class="swatch" style="background:${MODEL_COLORS[m.key] || "#22d3ee"}"></i>${escapeHtml(m.name)} (${m.roc_auc.toFixed(3)})</span>`)
    .join("");
  $("rocChartContainer").innerHTML = `<svg viewBox="0 0 ${w} ${h}">${grid}<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}" stroke="#475569" stroke-dasharray="4 4"/>${lines}</svg><div style="margin-top:8px;line-height:1.7">${legend}</div>`;
}

function renderConfusionMatrix(key) {
  const m = state.metrics.models.find((x) => x.key === key);
  if (!m) return;
  const cm = m.confusion_matrix;
  $("confusionMatrixBox").innerHTML = `
    <div></div><div class="cm-head">Pred: Genuine</div><div class="cm-head">Pred: Fake</div>
    <div class="cm-head" style="text-align:right;padding-right:6px">Actual:<br>Genuine</div>
    <div class="cm-cell cm-tn"><strong>${cm.tn}</strong><span>True Neg</span></div>
    <div class="cm-cell cm-fp"><strong>${cm.fp}</strong><span>False Pos</span></div>
    <div class="cm-head" style="text-align:right;padding-right:6px">Actual:<br>Fake</div>
    <div class="cm-cell cm-fn"><strong>${cm.fn}</strong><span>False Neg</span></div>
    <div class="cm-cell cm-tp"><strong>${cm.tp}</strong><span>True Pos</span></div>
  `;
  $("archetypeAccuracyBox").innerHTML =
    `<div class="form-section-title" style="border:none;margin:0 0 8px;padding:0">Accuracy by Archetype</div>` +
    Object.entries(m.archetype_accuracy || {})
      .map(([k, v]) => {
        const pct = v * 100;
        const col = pct >= 92 ? "#34d399" : pct >= 80 ? "#fbbf24" : "#fb7185";
        return `<div class="arch-row"><span>${escapeHtml(ARCHETYPE_LABELS[k] || k)}</span><div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${col}"></div></div><span class="bar-val">${pct.toFixed(1)}%</span></div>`;
      })
      .join("");
}

function updateTuner(th) {
  $("tunerLabel").textContent = `Threshold: ${th.toFixed(2)}`;
  const entry = state.metrics.threshold_sweep.reduce((b, c) => Math.abs(c.threshold - th) < Math.abs(b.threshold - th) ? c : b);
  $("tunerMetrics").innerHTML = `
    <div class="tuner-chip"><small>Precision</small><strong>${fmtPct(entry.precision, 1)}</strong></div>
    <div class="tuner-chip"><small>Recall</small><strong>${fmtPct(entry.recall, 1)}</strong></div>
    <div class="tuner-chip"><small>F1</small><strong>${fmtPct(entry.f1, 1)}</strong></div>
    <div class="tuner-chip"><small>Accuracy</small><strong>${fmtPct(entry.accuracy, 1)}</strong></div>
  `;
  renderThresholdChart(entry.threshold);
}

function renderThresholdChart(activeTh = 0.5) {
  const sweep = state.metrics.threshold_sweep;
  const w = 520, h = 195, padL = 40, padR = 14, padT = 14, padB = 26;
  const pw = w - padL - padR, ph = h - padT - padB;
  const sx = (t) => padL + ((t - 0.1) / 0.8) * pw, sy = (v) => padT + (1 - v) * ph;
  const line = (f, c) => `<polyline fill="none" stroke="${c}" stroke-width="2" points="${sweep.map((s) => `${sx(s.threshold).toFixed(1)},${sy(s[f]).toFixed(1)}`).join(" ")}"/>`;
  $("thresholdChartContainer").innerHTML = `<svg viewBox="0 0 ${w} ${h}">
    <line x1="${sx(activeTh)}" y1="${padT}" x2="${sx(activeTh)}" y2="${h - padB}" stroke="#22d3ee" stroke-dasharray="4 3" stroke-width="1.6"/>
    ${line("precision", "#34d399")}${line("recall", "#fb7185")}${line("f1", "#22d3ee")}
    <text x="${padL}" y="${h - 7}" fill="#989ec4" font-size="10">0.10</text>
    <text x="${sx(0.5)}" y="${h - 7}" text-anchor="middle" fill="#989ec4" font-size="10">0.50</text>
    <text x="${w - padR}" y="${h - 7}" text-anchor="end" fill="#989ec4" font-size="10">0.90</text>
  </svg><div class="legend-row"><span><i class="swatch" style="background:#34d399"></i>Precision</span><span><i class="swatch" style="background:#fb7185"></i>Recall</span><span><i class="swatch" style="background:#22d3ee"></i>F1</span></div>`;
}

function renderGlobalImportance() {
  const feats = state.metrics.feature_importance.slice(0, 12);
  const maxVal = Math.max(...feats.map((f) => f.importance));
  $("globalImportanceChart").innerHTML = feats
    .map((f) => `<div class="bar-row"><span class="bar-label">${escapeHtml(f.label)}</span><div class="bar-track"><div class="bar-fill" style="width:${((f.importance / maxVal) * 100).toFixed(1)}%;background:linear-gradient(90deg,#8b5cf6,#22d3ee)"></div></div><span class="bar-val">${(f.importance * 100).toFixed(1)}%</span></div>`)
    .join("");
}

async function handleRetrain() {
  const btn = $("retrainBtn");
  btn.textContent = "Training 8 models (10k rows)...";
  btn.disabled = true;
  try {
    const res = await fetch("/api/retrain", { method: "POST" });
    const data = await res.json();
    if (data.ok) {
      state.metrics = data.report;
      renderBenchmarks();
      renderDatasetDashboard();
      await loadDatasetRows();
      toast("All 8 ML models retrained on 10,000 listings!");
    }
  } finally {
    btn.textContent = "Re-Train All 8 Models";
    btn.disabled = false;
  }
}

/* ---- Dataset Explorer ---- */
function renderDatasetDashboard() {
  const ds = state.metrics.dataset_summary;
  $("datasetHeroKpis").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Universal Corpus</div><div class="kpi-value">${ds.total_listings.toLocaleString()}</div><div class="kpi-sub">4&times; expanded database</div></div>
    <div class="kpi-card"><div class="kpi-label">Genuine</div><div class="kpi-value text-success">${ds.genuine_count.toLocaleString()}</div><div class="kpi-sub">${(100 - ds.counterfeit_rate).toFixed(1)}% share</div></div>
    <div class="kpi-card"><div class="kpi-label">Counterfeit</div><div class="kpi-value text-danger">${ds.counterfeit_count.toLocaleString()}</div><div class="kpi-sub">${ds.counterfeit_rate.toFixed(1)}% share</div></div>
    <div class="kpi-card"><div class="kpi-label">Categories</div><div class="kpi-value" style="color:var(--cyan)">${ds.category_count || ds.categories.length}</div><div class="kpi-sub">${ds.brand_count || 75} global brands</div></div>
  `;
  $("distSelect").innerHTML = ds.distributions.map((d) => `<option value="${d.feature}">${escapeHtml(d.label)}</option>`).join("");
  renderDistributionChart(ds.distributions[0].feature);

  $("categoryChart").innerHTML = ds.categories
    .map((c) => `<div class="bar-row"><span class="bar-label">${escapeHtml(c.category)}</span><div class="bar-track"><div class="bar-fill" style="width:${c.fake_rate}%;background:linear-gradient(90deg,#8b5cf6,#fb7185)"></div></div><span class="bar-val">${c.fake_rate.toFixed(1)}%</span></div>`)
    .join("");

  const maxCorr = Math.max(...ds.top_correlations.map((c) => Math.abs(c.correlation)));
  $("corrChart").innerHTML = ds.top_correlations
    .map((c) => {
      const pct = (Math.abs(c.correlation) / maxCorr) * 48;
      const pos = c.correlation >= 0;
      return `<div class="contrib-row"><span class="bar-label">${escapeHtml(c.label)}</span><div class="contrib-axis"><div class="contrib-center"></div><div class="contrib-bar ${pos ? "risk" : "trust"}" style="left:${pos ? 50 : 50 - pct}%;width:${pct}%"></div></div><span class="contrib-val ${pos ? "text-danger" : "text-success"}">${pos ? "+" : ""}${c.correlation.toFixed(2)}</span></div>`;
    })
    .join("");

  const desc = { genuine_standard: "Authorized retail listings near MSRP", genuine_clearance: "Legit open-box & deep discounts", obvious_fake: "Severe discount, hype copy, new seller", super_fake: "Higher price, hijacked sellers" };
  $("archetypesSummary").innerHTML = Object.entries(ds.archetypes)
    .map(([k, v]) => `<div class="arch-card"><div class="kpi-label">${escapeHtml(ARCHETYPE_LABELS[k] || k)}</div><strong>${v.toLocaleString()}</strong><small>${escapeHtml(desc[k] || "")}</small></div>`)
    .join("");
}

function renderDistributionChart(key) {
  const dist = state.metrics.dataset_summary.distributions.find((d) => d.feature === key);
  if (!dist) return;
  const w = 520, h = 230, padL = 40, padR = 12, padT = 16, padB = 34;
  const pw = w - padL - padR, ph = h - padT - padB;
  const n = dist.labels.length, maxY = Math.max(...dist.genuine, ...dist.counterfeit, 1);
  const gw = pw / n, bw = gw * 0.4;
  const bars = dist.labels
    .map((lbl, i) => {
      const x0 = padL + i * gw + gw * 0.08;
      const gh = (dist.genuine[i] / maxY) * ph, fh = (dist.counterfeit[i] / maxY) * ph;
      return `<rect x="${x0.toFixed(1)}" y="${(padT + ph - gh).toFixed(1)}" width="${bw.toFixed(1)}" height="${gh.toFixed(1)}" fill="#34d399" rx="2" opacity="0.9"/>
        <rect x="${(x0 + bw + 2).toFixed(1)}" y="${(padT + ph - fh).toFixed(1)}" width="${bw.toFixed(1)}" height="${fh.toFixed(1)}" fill="#fb7185" rx="2" opacity="0.9"/>
        ${i % 2 === 0 ? `<text x="${(x0 + bw).toFixed(1)}" y="${h - 12}" text-anchor="middle" fill="#989ec4" font-size="9">${lbl}</text>` : ""}`;
    })
    .join("");
  $("distChartContainer").innerHTML = `<svg viewBox="0 0 ${w} ${h}"><line x1="${padL}" y1="${padT + ph}" x2="${w - padR}" y2="${padT + ph}" stroke="rgba(148,130,255,0.2)"/>${bars}</svg><p class="hint" style="margin:0">Mean — Genuine: <strong class="text-success">${dist.genuine_mean}</strong> · Counterfeit: <strong class="text-danger">${dist.counterfeit_mean}</strong></p>`;
}

async function loadDatasetRows() {
  const q = encodeURIComponent($("dsSearch").value.trim());
  const label = $("dsLabelFilter").value;
  const cat = encodeURIComponent($("dsCategoryFilter").value);
  const res = await fetch(`/api/dataset/samples?label=${label}&category=${cat}&q=${q}&limit=25`);
  const data = await res.json();
  $("datasetTableBody").innerHTML = data.rows
    .map((r) => `<tr>
      <td><code>${escapeHtml(r.listing_id)}</code></td>
      <td>${escapeHtml(r.title)}</td>
      <td>${escapeHtml(r.brand)}</td>
      <td class="muted">${escapeHtml(r.category)}</td>
      <td>$${Number(r.price).toFixed(2)} <span class="muted">/ $${Number(r.msrp).toFixed(0)}</span></td>
      <td>${Math.round(r.seller_age_days)}d</td>
      <td>${(Number(r.verified_purchase_ratio) * 100).toFixed(0)}%</td>
      <td>${Number(r.review_burst_score).toFixed(2)}</td>
      <td><span class="status-tag ${r.is_fake ? "high" : "low"}">${r.is_fake ? "Fake" : "Genuine"}</span></td>
    </tr>`)
    .join("");
}

init().catch((err) => console.error("Big Data ML-Based Fake Product Detection init error:", err));
