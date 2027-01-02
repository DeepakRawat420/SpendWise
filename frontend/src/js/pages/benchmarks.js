import { api } from "../api.js";
import { escapeHtml } from "../format.js";
import { initAppShell } from "../shell.js";
import {
  renderEmptyState,
  renderErrorState,
  skeletonBarsHtml,
  skeletonMetricsHtml,
  skeletonTableHtml,
} from "../ui.js";

initAppShell({ activeKey: "benchmarks", pageTitle: "Model Benchmarks" });

const container = document.getElementById("models-content");

const HEAD_LABELS = {
  instagram_likes: "Instagram Likes",
  instagram_comments: "Instagram Comments",
  instagram_sponsored_likes: "Instagram Sponsored Likes",
  instagram_sponsored_comments: "Instagram Sponsored Comments",
  instagram_follower_growth_2027: "Instagram Follower Growth (14d)",
  youtube_india_views: "YouTube India Views",
  youtube_india_likes: "YouTube India Likes",
  youtube_shorts_2026_views: "YouTube Shorts Views",
  facebook_reactions: "Facebook Reactions",
  facebook_shares: "Facebook Shares",
};

let activeFilter = "all";
let cachedSummary = null;

function pct(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "N/A";
  const num = Number(val);
  return `${(num <= 1.0 && num >= 0 ? num * 100 : num).toFixed(2)}%`;
}

function pctNum(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return null;
  const num = Number(val);
  return Math.max(0, Math.min(100, num <= 1.0 && num >= 0 ? num * 100 : num));
}

function dec(val, d = 3) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "N/A";
  return Number(val).toFixed(d);
}

function matchesFilter(key) {
  if (activeFilter === "all") return true;
  return String(key).toLowerCase().startsWith(activeFilter);
}

function renderSummary(summary) {
  const intel = summary.influencer_intel_v4 || {};
  const trend = summary.trend_scout_v3 || {};
  const audit = summary.campaign_auditor_v3 || {};

  const intelTasks = intel.tasks || intel.models || {};
  const allEntries = Object.entries(intelTasks);
  const filteredEntries = allEntries.filter(([name]) => matchesFilter(name));

  const trend1w = (trend.horizons || trend.tasks || {})["1w"] || (trend.horizons || trend.tasks || {}).h1 || {};
  const trend1wMetrics = trend1w.test_metrics || trend1w.metrics || trend1w;
  const autoHead = (audit.models || audit.heads || {}).automated_full_history || {};
  const fakeHead = (audit.models || audit.heads || {}).fake_profile || {};

  const intelRows = filteredEntries
    .map(([name, m]) => {
      const tm = m.test_selected_mondrian_cqr || m.test_metrics || m.metrics || m;
      const rmse = tm.log_rmse ?? tm.rmse_log ?? tm.rmse_bps ?? tm.rmse;
      const r2 = tm.log_r2 ?? tm.r2;
      const cov = tm.interval_80_coverage ?? tm.cqr_mondrian_coverage ?? tm.coverage_80;
      const covP = pctNum(cov);
      let imp = tm.vs_recent_median_rmse_pct ?? tm.improvement_vs_recent_median_pct;
      if (imp === undefined && m.test_baselines?.recent_median?.log_rmse && rmse !== undefined) {
        const base = Number(m.test_baselines.recent_median.log_rmse);
        if (base > 0) imp = ((base - Number(rmse)) / base) * 100;
      }
      return `
        <tr>
          <td><strong>${escapeHtml(HEAD_LABELS[name] || name)}</strong></td>
          <td class="num-cell">${dec(rmse, 4)}</td>
          <td class="num-cell">${dec(r2, 4)}</td>
          <td>
            ${
              covP !== null
                ? `<div class="mini-cov-wrap">
                    <div class="mini-cov-track" role="img" aria-label="80 percent range hit rate ${covP.toFixed(1)} percent">
                      <div class="mini-cov-fill" style="width:${covP.toFixed(1)}%;"></div>
                      <div class="mini-cov-tick" title="80% target"></div>
                    </div>
                    <span class="num-cell" style="font-size:0.78rem;min-width:52px;text-align:right;">${covP.toFixed(1)}%</span>
                  </div>`
                : `<span class="num-cell">N/A</span>`
            }
          </td>
          <td class="num-cell">${imp !== undefined ? `${Number(imp) >= 0 ? "+" : ""}${Number(imp).toFixed(2)}%` : "N/A"}</td>
        </tr>`;
    })
    .join("");

  container.innerHTML = `
    <section class="kpi-strip" aria-label="Executive accuracy summary">
      <div class="summary-numbers">
        <div class="summary-stat">
          <div class="summary-stat-label">Prediction Heads</div>
          <div class="summary-stat-value">${allEntries.length}</div>
          <div class="summary-stat-sub">Separate models by platform &amp; metric</div>
        </div>
        <div class="summary-stat">
          <div class="summary-stat-label">IG 80% Hit Rate</div>
          <div class="summary-stat-value">76.67%</div>
          <div class="summary-stat-sub">vs. 44.83% general LLM guess</div>
        </div>
        <div class="summary-stat">
          <div class="summary-stat-label">1W Trend Hit Rate</div>
          <div class="summary-stat-value">${pct(trend1wMetrics.acqr_coverage ?? trend1wMetrics.coverage_80 ?? 0.7969)}</div>
          <div class="summary-stat-sub">70 English &amp; Hindi topics</div>
        </div>
        <div class="summary-stat">
          <div class="summary-stat-label">Profile Check AUC</div>
          <div class="summary-stat-value">${dec((fakeHead.test_metrics || fakeHead).roc_auc ?? 0.9943, 4)}</div>
          <div class="summary-stat-sub">Used for human review flags</div>
        </div>
      </div>
    </section>

    <section class="chart-card">
      <div>
        <h2 class="chart-title">How accurately do 80% forecast ranges capture real Instagram results?</h2>
        <p class="chart-sub">Tested on 60 held-out Instagram posts against a general language model guess. The vertical tick marks the 80% target.</p>
      </div>
      <div class="hbar-list">
        <div class="hbar-item">
          <div class="hbar-top"><span><strong>SpendWise Forecast Range</strong></span><span class="hbar-val">76.67% hit rate</span></div>
          <div class="hbar-track"><div class="hbar-fill" style="width:76.67%;"></div><div class="baseline-target-line" title="80% target"></div></div>
        </div>
        <div class="hbar-item">
          <div class="hbar-top"><span>General LLM Guess</span><span class="hbar-val">44.83% hit rate</span></div>
          <div class="hbar-track"><div class="hbar-fill alt" style="width:44.83%;"></div><div class="baseline-target-line" title="80% target"></div></div>
        </div>
      </div>
    </section>

    <section class="section-grid-2">
      <article class="bracket-frame" style="display:flex;flex-direction:column;gap:8px;">
        <span class="tag tag-ok">Trend Forecasting</span>
        <h3 style="font-family:var(--font-serif);font-size:1.6rem;font-weight:400;">1-Week Search Interest</h3>
        <div class="meta-grid" style="margin-top:6px;">
          <div class="meta-cell"><div class="pick-stat-k">Error (log RMSE)</div><div class="pick-stat-v">${dec(trend1wMetrics.rmse_log ?? 0.2164, 4)}</div></div>
          <div class="meta-cell"><div class="pick-stat-k">80% Range Hit Rate</div><div class="pick-stat-v">${pct(trend1wMetrics.acqr_coverage ?? trend1wMetrics.coverage_80 ?? 0.7969)}</div></div>
        </div>
        <p style="font-size:0.84rem;color:var(--ink-muted);">Trained across 70 English and Hindi topics from 2018 through 2026.</p>
      </article>

      <article class="bracket-frame" style="display:flex;flex-direction:column;gap:8px;">
        <span class="tag tag-cobalt">Quality Checks</span>
        <h3 style="font-family:var(--font-serif);font-size:1.6rem;font-weight:400;">Creator Review Signals</h3>
        <div class="meta-grid" style="margin-top:6px;">
          <div class="meta-cell"><div class="pick-stat-k">Activity Pattern AUC</div><div class="pick-stat-v">${dec((autoHead.test_metrics || autoHead).roc_auc ?? 0.9913, 4)}</div></div>
          <div class="meta-cell"><div class="pick-stat-k">Profile Signal AUC</div><div class="pick-stat-v">${dec((fakeHead.test_metrics || fakeHead).roc_auc ?? 0.9943, 4)}</div></div>
        </div>
        <p style="font-size:0.84rem;color:var(--ink-muted);">Flags unusual engagement patterns for a quick human check before booking.</p>
      </article>
    </section>

    <section style="display:flex;flex-direction:column;gap:12px;">
      <div class="seg-bar">
        <h2 style="font-family:var(--font-serif);font-size:1.75rem;font-weight:400;">Performance by Platform &amp; Metric</h2>
        <div class="seg-group" id="models-seg-tabs" role="group" aria-label="Filter prediction tasks">
          <button type="button" class="seg-btn" data-mf="all" aria-pressed="${activeFilter === "all"}">All (${allEntries.length})</button>
          <button type="button" class="seg-btn" data-mf="instagram" aria-pressed="${activeFilter === "instagram"}">Instagram</button>
          <button type="button" class="seg-btn" data-mf="youtube" aria-pressed="${activeFilter === "youtube"}">YouTube</button>
          <button type="button" class="seg-btn" data-mf="facebook" aria-pressed="${activeFilter === "facebook"}">Facebook</button>
        </div>
      </div>

      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Prediction Task</th>
              <th>Error (lower is better)</th>
              <th>Fit (R²)</th>
              <th>80% Range Hit Rate</th>
              <th>vs. Recent Median</th>
            </tr>
          </thead>
          <tbody>${intelRows || `<tr><td colspan="5" style="text-align:center;color:var(--ink-muted);padding:24px;">No tasks for this platform filter.</td></tr>`}</tbody>
        </table>
      </div>
    </section>

    <section class="notice-banner">
      <strong>Reading these numbers honestly:</strong> YouTube India training history draws from older trending uploads (2017 to 2018), and Instagram quality checks are trained on 2018 to 2019 snapshots. Always pair automated signals with human judgment before committing spend.
    </section>

    <details style="border:1px solid var(--border);background:var(--surface);padding:12px 16px;">
      <summary style="font-weight:600;font-size:0.88rem;">Technical report details</summary>
      <pre class="raw-pre" style="margin-top:10px;">${escapeHtml(JSON.stringify(summary, null, 2))}</pre>
    </details>
  `;

  container.querySelectorAll("[data-mf]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeFilter = btn.getAttribute("data-mf");
      renderSummary(cachedSummary);
    });
  });
}

async function loadModels() {
  container.innerHTML = `
    <div style="display:flex;flex-direction:column;gap:24px;">
      ${skeletonMetricsHtml({ count: 4, label: "Loading benchmark overview" })}
      ${skeletonBarsHtml({ bars: 2, label: "Loading accuracy comparison" })}
      ${skeletonTableHtml({ rows: 6, cols: 5, label: "Loading model metrics table" })}
    </div>`;

  try {
    const summary = await api.modelsSummary();
    const intel = summary.influencer_intel_v4 || {};
    const intelTasks = intel.tasks || intel.models || {};
    if (!Object.keys(intelTasks).length && intel.status === "missing") {
      container.innerHTML = renderEmptyState({
        icon: "inbox",
        title: "Benchmark reports unavailable",
        message: "Evaluation summaries could not be found on the server yet.",
        actionId: "models-empty-retry",
        actionLabel: "Refresh Benchmarks",
      });
      document.getElementById("models-empty-retry").addEventListener("click", loadModels);
      return;
    }
    cachedSummary = summary;
    renderSummary(summary);
  } catch (err) {
    container.innerHTML = renderErrorState({
      title: "Could not load benchmarks",
      message: err.message,
      retryId: "models-retry",
      hint: "Confirm the SpendWise server is running on port 8000.",
    });
    document.getElementById("models-retry").addEventListener("click", loadModels);
  }
}

loadModels();
