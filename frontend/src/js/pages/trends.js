import { api } from "../api.js";
import { escapeHtml } from "../format.js";
import { initAppShell } from "../shell.js";
import {
  renderEmptyState,
  renderErrorState,
  setFieldError,
  showToast,
  skeletonBarsHtml,
} from "../ui.js";
import {
  WORKSPACE_EVENT,
  getPinnedTrends,
  patchActiveBrief,
  togglePinnedTrend,
} from "../workspace.js";

initAppShell({ activeKey: "trends", pageTitle: "Trend Signals" });

const el = (id) => document.getElementById(id);
let activeTopic = "";

const CATEGORY_MAP = [
  { match: ["skin", "sun", "serum", "beauty", "makeup"], id: "skincare sunscreen" },
  { match: ["fashion", "apparel", "style", "ethnic", "wear"], id: "fashion lifestyle" },
  { match: ["tech", "gadget", "phone", "laptop", "ai"], id: "tech gadgets" },
  { match: ["fit", "gym", "well", "protein", "health"], id: "fitness wellness" },
  { match: ["food", "snack", "coffee", "recipe", "drink"], id: "food beverage" },
  { match: ["edu", "finance", "invest", "course"], id: "education finance" },
  { match: ["game", "gaming", "comedy", "meme"], id: "gaming entertainment" },
  { match: ["travel", "trip", "vlog", "stay"], id: "travel lifestyle" },
];

function mapTopicToCategory(topic) {
  const s = String(topic || "").toLowerCase();
  const hit = CATEGORY_MAP.find((c) => c.match.some((m) => s.includes(m)));
  return hit ? hit.id : "skincare sunscreen";
}

function signalTagClass(sig) {
  const s = String(sig || "").toLowerCase();
  if (s.includes("emerging") || s.includes("rising")) return "tag-ok";
  if (s.includes("declin")) return "tag-risk";
  if (s.includes("stable")) return "tag-cobalt";
  return "tag-warn";
}

function syncTopicChips() {
  const current = el("trend-category-input").value.trim().toLowerCase();
  document.querySelectorAll("[data-cat]").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(btn.getAttribute("data-cat").toLowerCase() === current));
  });

  const pinBtn = el("trend-pin-btn");
  if (activeTopic) {
    const pinned = getPinnedTrends().some((t) => t.toLowerCase() === activeTopic.toLowerCase());
    pinBtn.classList.remove("hidden");
    pinBtn.setAttribute("aria-pressed", String(pinned));
    pinBtn.textContent = pinned ? "Pinned" : "Pin Topic";
  } else {
    pinBtn.classList.add("hidden");
  }
}

function renderPinnedStrip() {
  const pinned = getPinnedTrends();
  const strip = el("trend-pinned-strip");
  if (!pinned.length) {
    strip.classList.add("hidden");
    strip.innerHTML = "";
    return;
  }
  strip.classList.remove("hidden");
  strip.innerHTML =
    `<span class="field-label" style="margin:0;">Pinned:</span>` +
    pinned
      .map((t) => `<button type="button" class="select-chip" data-pin-jump="${escapeHtml(t)}">${escapeHtml(t)}</button>`)
      .join("");
  strip.querySelectorAll("[data-pin-jump]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const topic = btn.getAttribute("data-pin-jump");
      el("trend-category-input").value = topic;
      queryTrend(topic);
    });
  });
}

async function queryTrend(category) {
  const out = el("trend-output");
  const input = el("trend-category-input");
  const cat = String(category || "").trim();
  if (!cat) {
    setFieldError(input, "trend-input-err", "Enter a category or topic keyword to check interest.");
    out.innerHTML = renderEmptyState({
      icon: "trend",
      title: "Enter a topic to check trends",
      message: "Try a product category such as skincare, fashion, fitness, food, or tech.",
      actionId: "trend-sample-btn",
      actionLabel: "Check Skincare & Sunscreen",
    });
    const sb = el("trend-sample-btn");
    if (sb) {
      sb.addEventListener("click", () => {
        input.value = "skincare sunscreen";
        queryTrend("skincare sunscreen");
      });
    }
    return;
  }
  setFieldError(input, "trend-input-err", "");
  activeTopic = cat;
  syncTopicChips();

  const submitBtn = el("trend-submit-btn");
  submitBtn.disabled = true;
  submitBtn.classList.add("is-busy");
  out.innerHTML = `
    <div style="display:flex;flex-direction:column;gap:20px;">
      <div class="bracket-frame" style="display:flex;flex-direction:column;gap:10px;">
        <div class="skeleton" style="height:12px;width:130px;"></div>
        <div class="skeleton" style="height:14px;width:92%;"></div>
        <div class="skeleton" style="height:14px;width:64%;"></div>
      </div>
      ${skeletonBarsHtml({ bars: 5, label: `Loading trend signals for ${cat}` })}
    </div>`;

  try {
    const data = await api.trends(cat);
    const topics = data.relevant_topics || [];
    const maxAbs = Math.max(1, ...topics.map((t) => Math.abs(Number(t.near_term_1w_pct || 0))));
    const topMover = topics.slice().sort((a, b) => Number(b.near_term_1w_pct || 0) - Number(a.near_term_1w_pct || 0))[0];

    const cleanEvidence = (data.evidence || [])
      .join(" ")
      .replace(/Trend Scout v3/gi, "Trend data")
      .replace(/EN\+HI Wikimedia Pageviews/gi, "English and Hindi public search interest")
      .replace(/near-term 1-week/gi, "near-term");

    out.innerHTML = `
      <section class="kpi-strip" aria-label="Trend signal summary">
        <div class="summary-numbers">
          <div class="summary-stat">
            <div class="summary-stat-label">Signal Status</div>
            <div class="summary-stat-value">${data.muted ? "Limited" : "Active"}</div>
            <div class="summary-stat-sub">Near-term Indian interest check</div>
          </div>
          <div class="summary-stat">
            <div class="summary-stat-label">Related Topics</div>
            <div class="summary-stat-value">${topics.length}</div>
            <div class="summary-stat-sub">Matched for "${escapeHtml(cat)}"</div>
          </div>
          <div class="summary-stat">
            <div class="summary-stat-label">Top Mover</div>
            <div class="summary-stat-value" style="font-size:clamp(1.2rem,2vw,1.65rem);">${topMover ? escapeHtml(topMover.topic) : "None"}</div>
            <div class="summary-stat-sub">${topMover ? escapeHtml(topMover.signal || topMover.direction || "Stable") : "No strong topic found"}</div>
          </div>
          <div class="summary-stat">
            <div class="summary-stat-label">Strongest Weekly Move</div>
            <div class="summary-stat-value">${topMover ? `${Number(topMover.near_term_1w_pct || 0) >= 0 ? "+" : ""}${Number(topMover.near_term_1w_pct || 0).toFixed(1)}%` : "N/A"}</div>
            <div class="summary-stat-sub">Public search momentum</div>
          </div>
        </div>
      </section>

      <section class="bracket-frame" style="display:flex;flex-direction:column;gap:12px;margin-top:20px;">
        <div class="brief-head">
          <span class="brief-title">Trend Overview</span>
          <span class="tag ${data.muted ? "tag-warn" : "tag-ok"}">${data.muted ? "Limited Signal" : "Active Signal"}</span>
        </div>
        <div style="font-size:0.95rem;color:var(--ink);">${escapeHtml(cleanEvidence)}</div>
      </section>

      ${
        topics.length
          ? `<section class="chart-card" style="margin-top:20px;">
              <div>
                <h2 class="chart-title">Which related topics are moving this week for "${escapeHtml(cat)}"?</h2>
                <p class="chart-sub">Based on public English and Hindi search interest across India.</p>
              </div>
              <div class="hbar-list">
                ${topics
                  .map((t) => {
                    const pct = Number(t.near_term_1w_pct ?? 0);
                    const w = Math.max(3, (Math.abs(pct) / maxAbs) * 100);
                    const neg = pct < 0;
                    const sigLabel = t.signal || t.direction || "Stable";
                    return `
                      <div class="hbar-item">
                        <div class="hbar-top">
                          <span><strong>${escapeHtml(t.topic)}</strong> · ${escapeHtml(t.market || String(t.lang || "en").toUpperCase())}</span>
                          <span style="display:inline-flex;align-items:center;gap:8px;">
                            <span class="tag ${signalTagClass(sigLabel)}">${escapeHtml(sigLabel)}</span>
                            <span class="hbar-val">${pct >= 0 ? "+" : ""}${pct.toFixed(1)}%</span>
                          </span>
                        </div>
                        <div class="hbar-track">
                          <div class="hbar-fill ${neg ? "alt" : ""}" style="width:${w.toFixed(1)}%;"></div>
                        </div>
                      </div>`;
                  })
                  .join("")}
              </div>
            </section>`
          : `<div style="margin-top:20px;">${renderEmptyState({
              icon: "trend",
              title: `No strong signal for "${cat}"`,
              message: "There is not enough recent search activity on this exact keyword. Try a broader category below.",
              actionId: "trend-fallback-skincare",
              actionLabel: "Try Skincare & Sunscreen",
            })}</div>`
      }`;
    const fb = el("trend-fallback-skincare");
    if (fb) {
      fb.addEventListener("click", () => {
        el("trend-category-input").value = "skincare sunscreen";
        queryTrend("skincare sunscreen");
      });
    }
  } catch (err) {
    out.innerHTML = renderErrorState({
      title: "Could not check trend signals",
      message: err.message,
      retryId: "trend-retry",
      hint: "Make sure the SpendWise server is running on port 8000.",
    });
    el("trend-retry").addEventListener("click", () => queryTrend(cat));
  } finally {
    submitBtn.disabled = false;
    submitBtn.classList.remove("is-busy");
  }
}

el("trend-form").addEventListener("submit", (e) => {
  e.preventDefault();
  queryTrend(el("trend-category-input").value);
});
document.querySelectorAll("[data-cat]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const cat = btn.getAttribute("data-cat");
    el("trend-category-input").value = cat;
    queryTrend(cat);
  });
});

el("trend-pin-btn").addEventListener("click", () => {
  if (!activeTopic) return;
  const added = togglePinnedTrend(activeTopic);
  showToast(added ? `Pinned "${activeTopic}".` : `Unpinned "${activeTopic}".`, added ? "ok" : "info");
  syncTopicChips();
  renderPinnedStrip();
});

el("trend-plan-btn").addEventListener("click", () => {
  const topic = el("trend-category-input").value.trim() || "skincare sunscreen";
  patchActiveBrief({ category: mapTopicToCategory(topic), name: `${topic.replace(/\b\w/g, (c) => c.toUpperCase())} Launch` });
  window.location.href = "/planner.html";
});

window.addEventListener(WORKSPACE_EVENT, () => {
  syncTopicChips();
  renderPinnedStrip();
});

renderPinnedStrip();
queryTrend(el("trend-category-input").value);
