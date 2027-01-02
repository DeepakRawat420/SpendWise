import { api } from "../api.js";
import { escapeHtml, fmtCompact, fmtINR, fmtNum, fmtPlatform } from "../format.js";
import { initAppShell } from "../shell.js";
import { renderErrorState, setFieldError, showToast } from "../ui.js";

initAppShell({ activeKey: "estimator", pageTitle: "Deal Estimator" });

const el = (id) => document.getElementById(id);
let platform = "instagram";

const PRESETS = {
  ig_mid: {
    platform: "instagram",
    followers: 85000,
    priorPosts: 12,
    avgLikes: 3200,
    avgComments: 140,
    avgViews: 45000,
    quote: 45000,
    sponsored: true,
    isVideo: true,
    modelVersion: "influencer-intel-v4",
  },
  yt_mid: {
    platform: "youtube_india",
    followers: 420000,
    priorPosts: 10,
    avgLikes: 4200,
    avgComments: 180,
    avgViews: 95000,
    quote: 120000,
    sponsored: true,
    isVideo: true,
    modelVersion: "influencer-intel-v4",
  },
  cold_start: {
    platform: "instagram",
    followers: 32000,
    priorPosts: 0,
    avgLikes: "",
    avgComments: "",
    avgViews: "",
    quote: 18000,
    sponsored: true,
    isVideo: false,
    modelVersion: "influencer-intel-v5-exp",
  },
};

function syncPlatformUI() {
  const isYt = platform === "youtube_india";
  el("est-platform-seg").querySelectorAll("[data-est-plat]").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(btn.getAttribute("data-est-plat") === platform));
  });
  el("est-followers-label").textContent = isYt ? "Subscribers" : "Followers";
  el("est-comments-wrap").classList.toggle("hidden", isYt);
  el("est-views-wrap").classList.toggle("hidden", !isYt);
  el("est-ig-extras").classList.toggle("hidden", isYt);
}

function renderLoading() {
  el("est-output").innerHTML = `
    <div class="bracket-frame" style="display:flex;flex-direction:column;gap:14px;">
      <div class="skeleton" style="height:12px;width:130px;"></div>
      <div class="skeleton" style="height:40px;width:54%;"></div>
      <div class="skeleton" style="height:14px;width:100%;"></div>
      <div class="skeleton" style="height:14px;width:82%;"></div>
      <div class="skeleton" style="height:64px;width:100%;"></div>
    </div>`;
}

function rangeBarHtml(label, value, lo, hi, formatter) {
  const maxV = Math.max(hi * 1.08, value * 1.08, 1);
  const left = Math.min(100, (lo / maxV) * 100);
  const width = Math.max(4, Math.min(100 - left, ((hi - lo) / maxV) * 100));
  const pin = Math.min(100, Math.max(0, (value / maxV) * 100));
  return `
    <div style="display:flex;flex-direction:column;gap:6px;">
      <div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;">
        <span class="pick-stat-k">${escapeHtml(label)}</span>
        <strong class="num-cell" style="font-size:1.05rem;">${formatter(value)}</strong>
      </div>
      <div class="ci-track" style="height:10px;" role="img" aria-label="${escapeHtml(label)} likely range ${formatter(lo)} to ${formatter(hi)}">
        <div class="ci-fill" style="left:${left.toFixed(1)}%;width:${width.toFixed(1)}%;"></div>
        <div style="position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--ink);left:${pin.toFixed(1)}%;" title="Expected value"></div>
      </div>
      <div class="ci-labels"><span>Low: ${formatter(lo)}</span><span>High: ${formatter(hi)}</span></div>
    </div>
  `;
}

function cleanLimitText(line) {
  return String(line || "")
    .replace(/Zenodo 5082114 \(57,840 posts, 50.6% sponsored\)/gi, "historical sponsored Instagram posts")
    .replace(/INvideos\.csv \(16,307 unique Indian trending videos; skews toward high-reach channels\)/gi, "historical Indian trending YouTube uploads (skews toward larger channels)");
}

async function runEstimate() {
  const followersInput = el("est-followers");
  const followers = Number(followersInput.value);
  if (!Number.isFinite(followers) || followers <= 0) {
    setFieldError(followersInput, "est-followers-err", "Enter a follower or subscriber count greater than 0.");
    followersInput.focus();
    return;
  }
  setFieldError(followersInput, "est-followers-err", "");

  const priorPosts = Math.max(0, Math.floor(Number(el("est-prior-posts").value || 0)));
  const avgLikesRaw = el("est-avg-likes").value.trim();
  const avgCommentsRaw = el("est-avg-comments").value.trim();
  const avgViewsRaw = el("est-avg-views").value.trim();
  const quoteVal = Number(el("est-quote").value || 0);
  const modelVersion = el("est-model-version").value;

  const payload = {
    platform,
    followers,
    prior_post_count: priorPosts,
    is_sponsored: platform === "instagram" ? el("est-sponsored").checked : true,
    is_video: platform === "instagram" ? el("est-is-video").checked : true,
    model_version: modelVersion,
  };
  if (avgLikesRaw !== "" && Number(avgLikesRaw) >= 0) payload.historical_avg_likes = Number(avgLikesRaw);
  if (platform === "instagram" && avgCommentsRaw !== "" && Number(avgCommentsRaw) >= 0) {
    payload.historical_avg_comments = Number(avgCommentsRaw);
  }
  if (platform === "youtube_india" && avgViewsRaw !== "" && Number(avgViewsRaw) >= 0) {
    payload.historical_avg_views = Number(avgViewsRaw);
  }

  const submitBtn = el("est-submit-btn");
  submitBtn.disabled = true;
  submitBtn.classList.add("is-busy");
  renderLoading();

  try {
    const res = await api.predict(payload);
    const u = res.uncertainty || {};
    const likes = Number(res.predicted_likes || 0);
    const likesLo = Number(u.likes_lower ?? likes);
    const likesHi = Number(u.likes_upper ?? likes);
    const hasViews = res.predicted_views !== null && res.predicted_views !== undefined;
    const hasComments = res.predicted_comments !== null && res.predicted_comments !== undefined;

    let dealCheckHtml = "";
    if (quoteVal > 0 && likes > 0) {
      const cpl = (quoteVal / likes) * 1000;
      const cplBest = likesHi > 0 ? (quoteVal / likesHi) * 1000 : cpl;
      const cplWorst = likesLo > 0 ? (quoteVal / likesLo) * 1000 : cpl;
      const viewLine =
        hasViews && Number(res.predicted_views) > 0
          ? `<div style="font-size:0.84rem;color:var(--ink-muted);margin-top:4px;">Cost per 1K projected views: <strong class="num-cell" style="color:var(--ink);">${fmtINR((quoteVal / Number(res.predicted_views)) * 1000)}</strong></div>`
          : "";
      dealCheckHtml = `
        <div class="meta-cell">
          <div class="pick-stat-k">Cost Check vs. ${fmtINR(quoteVal)} Quote</div>
          <div style="font-size:1.3rem;font-family:var(--font-serif);margin-top:4px;">${fmtINR(cpl)} <span style="font-size:0.85rem;font-family:var(--font-sans);color:var(--ink-muted);">per 1K projected likes</span></div>
          <div style="font-size:0.78rem;color:var(--ink-muted);margin-top:2px;">Likely range: ${fmtINR(cplBest)} (high outcome) to ${fmtINR(cplWorst)} (low outcome)</div>
          ${viewLine}
        </div>`;
    }

    const regimeLabel =
      priorPosts === 0
        ? "Cold-Start Estimate"
        : priorPosts < 10
        ? "Limited History"
        : "Full History";

    el("est-output").innerHTML = `
      <section class="bracket-frame" style="display:flex;flex-direction:column;gap:18px;">
        <div class="brief-head">
          <span class="brief-title">${escapeHtml(fmtPlatform(res.platform_routed || platform))} Forecast</span>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <span class="tag tag-cobalt">${escapeHtml(regimeLabel)}</span>
            <span class="tag ${res.input_quality === "good" ? "tag-ok" : "tag-warn"}">${res.model_version === "influencer-intel-v5-exp" ? "Experimental" : "Standard"}</span>
          </div>
        </div>

        <div class="summary-numbers" style="grid-template-columns:repeat(2,minmax(0,1fr));">
          <div class="summary-stat">
            <div class="summary-stat-label">Projected Likes</div>
            <div class="summary-stat-value">${fmtNum(likes)}</div>
            <div class="summary-stat-sub">80% range: ${fmtNum(likesLo)} to ${fmtNum(likesHi)}</div>
          </div>
          <div class="summary-stat">
            <div class="summary-stat-label">${hasViews ? "Projected Views" : hasComments ? "Projected Comments" : "Est. Engagement"}</div>
            <div class="summary-stat-value">${hasViews ? fmtCompact(res.predicted_views) : hasComments ? fmtNum(res.predicted_comments) : res.predicted_engagement_rate ? `${(Number(res.predicted_engagement_rate) * 100).toFixed(2)}%` : "N/A"}</div>
            <div class="summary-stat-sub">${res.predicted_engagement_rate ? `Eng. rate ${(Number(res.predicted_engagement_rate) * 100).toFixed(2)}%` : "Calibrated midpoint forecast"}</div>
          </div>
        </div>

        <div style="display:flex;flex-direction:column;gap:14px;padding-top:12px;border-top:1px dashed var(--border);">
          ${rangeBarHtml("Likes (80% Outcome Range)", likes, likesLo, likesHi, fmtNum)}
          ${hasViews ? rangeBarHtml("Views (80% Outcome Range)", Number(res.predicted_views), Number(u.views_lower ?? res.predicted_views), Number(u.views_upper ?? res.predicted_views), fmtCompact) : ""}
          ${hasComments ? rangeBarHtml("Comments (80% Outcome Range)", Number(res.predicted_comments), Number(u.comments_lower ?? res.predicted_comments), Number(u.comments_upper ?? res.predicted_comments), fmtNum) : ""}
        </div>

        ${dealCheckHtml}

        ${
          (res.limitations || []).length
            ? `<div style="font-size:0.8rem;color:var(--ink-muted);border-top:1px dashed var(--border);padding-top:10px;">
                <strong>Note:</strong> ${escapeHtml(res.limitations.map(cleanLimitText).join(" "))}
              </div>`
            : ""
        }

        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <a class="btn btn-sm btn-primary" href="/planner.html">Build Full Campaign Plan</a>
          <a class="btn btn-sm" href="/benchmarks.html">View Accuracy Benchmarks</a>
        </div>
      </section>
    `;
  } catch (err) {
    el("est-output").innerHTML = renderErrorState({
      title: "Could not estimate outcome",
      message: err.message,
      retryId: "est-retry-btn",
      hint: "Make sure the SpendWise server is running on port 8000.",
    });
    const rb = el("est-retry-btn");
    if (rb) rb.addEventListener("click", runEstimate);
    showToast("Estimate request failed.", "error");
  } finally {
    submitBtn.disabled = false;
    submitBtn.classList.remove("is-busy");
  }
}

el("est-platform-seg").querySelectorAll("[data-est-plat]").forEach((btn) => {
  btn.addEventListener("click", () => {
    platform = btn.getAttribute("data-est-plat");
    syncPlatformUI();
  });
});

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const p = PRESETS[btn.getAttribute("data-preset")];
    if (!p) return;
    platform = p.platform;
    el("est-followers").value = String(p.followers);
    el("est-prior-posts").value = String(p.priorPosts);
    el("est-avg-likes").value = String(p.avgLikes);
    el("est-avg-comments").value = String(p.avgComments);
    el("est-avg-views").value = String(p.avgViews);
    el("est-quote").value = String(p.quote);
    el("est-sponsored").checked = p.sponsored;
    el("est-is-video").checked = p.isVideo;
    el("est-model-version").value = p.modelVersion;
    syncPlatformUI();
    runEstimate();
  });
});

el("est-form").addEventListener("submit", (e) => {
  e.preventDefault();
  runEstimate();
});

syncPlatformUI();
runEstimate();
