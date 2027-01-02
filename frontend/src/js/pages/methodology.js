import { api } from "../api.js";
import {
  escapeHtml,
  fmtCompact,
  fmtDate,
  fmtINR,
  fmtNum,
  fmtPlatform,
  initialsOf,
  safeHttpsUrl,
} from "../format.js";
import { initAppShell } from "../shell.js";
import { renderEmptyState, renderErrorState, showToast, skeletonMetricsHtml, skeletonTableHtml } from "../ui.js";
import {
  WORKSPACE_EVENT,
  downloadCsv,
  getChecklistState,
  getDirectoryView,
  isShortlisted,
  setChecklistItem,
  setDirectoryView,
  toggleShortlist,
} from "../workspace.js";

initAppShell({ activeKey: "methodology", pageTitle: "Methodology & Data" });

const el = (id) => document.getElementById(id);

/* ---------- ARIA Tabs ---------- */
const tabBtns = [el("tab-overview"), el("tab-pool")];
function activateTab(tabId) {
  const showPool = tabId === "pool";
  el("tab-overview").setAttribute("aria-selected", String(!showPool));
  el("tab-pool").setAttribute("aria-selected", String(showPool));
  el("panel-overview").classList.toggle("hidden", showPool);
  el("panel-pool").classList.toggle("hidden", !showPool);
}
el("tab-overview").addEventListener("click", () => activateTab("overview"));
el("tab-pool").addEventListener("click", () => activateTab("pool"));
tabBtns.forEach((btn, idx) => {
  btn.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      const next = tabBtns[(idx + 1) % tabBtns.length];
      activateTab(next.id === "tab-pool" ? "pool" : "overview");
      next.focus();
    }
  });
});

/* ---------- Checklist ---------- */
const CHECKLIST_ITEMS = [
  { id: "chk_quote", title: "Request written creator quotes", detail: "Estimated fee ranges in SpendWise are planning assumptions (-25% to +35%), not asking prices." },
  { id: "chk_ig", title: "Replace sample Instagram profiles", detail: "Verify real Instagram handles, Reel views, and audience locations before moving budget live." },
  { id: "chk_audit", title: "Manually review flagged accounts", detail: "Quality-check warnings flag unusual patterns for review, never automatic fraud decisions." },
  { id: "chk_cap", title: "Check upper-range budget overage", detail: "Confirm your total stays within budget even if quotes land near the upper estimate." },
  { id: "chk_reserve", title: "Confirm Wave-2 reserve release rules", detail: "Hold follow-up budget until Wave-1 results cross your expected range baseline." },
];

function renderChecklist() {
  const wrap = el("prov-checklist-items");
  const prog = el("prov-checklist-progress");
  if (!wrap || !prog) return;
  const state = getChecklistState();
  const doneCount = CHECKLIST_ITEMS.filter((i) => state[i.id]).length;
  prog.textContent = `${doneCount} / ${CHECKLIST_ITEMS.length} checked`;
  prog.className = `tag ${doneCount === CHECKLIST_ITEMS.length ? "tag-ok" : "tag-cobalt"}`;

  wrap.innerHTML = CHECKLIST_ITEMS.map((item) => {
    const checked = Boolean(state[item.id]);
    return `
      <label class="checklist-item ${checked ? "is-checked" : ""}">
        <input type="checkbox" data-chk-id="${item.id}" ${checked ? "checked" : ""} />
        <span style="display:flex;flex-direction:column;gap:2px;">
          <strong style="font-size:0.9rem;">${escapeHtml(item.title)}</strong>
          <span style="font-size:0.82rem;color:var(--ink-muted);">${escapeHtml(item.detail)}</span>
        </span>
      </label>`;
  }).join("");

  wrap.querySelectorAll("[data-chk-id]").forEach((input) => {
    input.addEventListener("change", (e) => {
      setChecklistItem(e.currentTarget.getAttribute("data-chk-id"), e.currentTarget.checked);
      renderChecklist();
    });
  });
}

el("prov-export-fees").addEventListener("click", () => {
  downloadCsv(
    "SpendWise_Fee_Guide.csv",
    ["Platform", "Methodology", "Starting Floor INR", "Planning Range", "Confidence"],
    [
      ["Instagram", "Audience tier blended with recent engagement rate (sub-linear scaling)", 3000, "-25% to +35%", "Planning estimate"],
      ["YouTube India", "Conservative scaling from average recent video views", 15000, "-25% to +35%", "Planning estimate"],
    ]
  );
  showToast("Exported fee guide CSV.", "ok");
});

/* ---------- Reference Pool Table / Cards ---------- */
let allRows = [];
let lastFiltered = [];
let activeSeg = "all";
let viewMode = getDirectoryView();
let lastFocused = null;

function syncSegAndView() {
  el("dir-seg-tabs").querySelectorAll("[data-seg]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.getAttribute("data-seg") === activeSeg));
  });
  el("dir-view-toggle").querySelectorAll("[data-view]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.getAttribute("data-view") === viewMode));
  });
}

function handleSaveToggle(creator) {
  const added = toggleShortlist(creator);
  showToast(
    added ? `Saved ${creator.creator_name || creator.creator_id} to shortlist.` : `Removed ${creator.creator_name || creator.creator_id}.`,
    added ? "ok" : "info"
  );
}

function renderPool() {
  syncSegAndView();
  const q = el("dir-search").value.trim().toLowerCase();
  const prov = el("dir-provenance").value;
  const sort = el("dir-sort").value;

  const filtered = allRows.filter((c) => {
    if (activeSeg === "youtube_india" && c.platform !== "youtube_india") return false;
    if (activeSeg === "instagram" && c.platform !== "instagram") return false;
    if (activeSeg === "shortlisted" && !isShortlisted(c.creator_id)) return false;

    const cls = c.provenance?.metrics_classification || "simulated_or_estimated";
    if (prov !== "all" && cls !== prov) return false;
    if (q) {
      const hay = `${c.creator_name || ""} ${c.creator_id || ""} ${c.verified_handle || ""} ${c.category || ""} ${c.language || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  filtered.sort((a, b) => {
    if (sort === "followers_asc") return Number(a.followers || 0) - Number(b.followers || 0);
    if (sort === "fee_asc") {
      const aHas = !(a.provenance?.is_verified_public && !a.is_verified_quote);
      const bHas = !(b.provenance?.is_verified_public && !b.is_verified_quote);
      if (aHas !== bHas) return aHas ? -1 : 1;
      return Number(a.estimated_fee_inr || 0) - Number(b.estimated_fee_inr || 0);
    }
    if (sort === "views_desc") return Number(b.historical_avg_views || 0) - Number(a.historical_avg_views || 0);
    return Number(b.followers || 0) - Number(a.followers || 0);
  });

  lastFiltered = filtered;
  el("dir-count-line").textContent = `Showing ${filtered.length} of ${allRows.length} reference profiles`;

  if (!allRows.length) {
    el("dir-content").innerHTML = renderEmptyState({
      icon: "inbox",
      title: "Reference pool unavailable",
      message: "No profiles were returned from the server. Refresh to try again.",
      actionId: "dir-empty-reload",
      actionLabel: "Refresh",
    });
    el("dir-empty-reload").addEventListener("click", loadAllData);
    return;
  }

  if (!filtered.length) {
    const isSlEmpty = activeSeg === "shortlisted" && !q && prov === "all";
    el("dir-content").innerHTML = renderEmptyState({
      icon: isSlEmpty ? "inbox" : "search",
      title: isSlEmpty ? "No shortlisted creators yet" : "No matching profiles",
      message: isSlEmpty ? "Click Save on any profile to collect them in your workspace shortlist." : "Reset filters to view the full reference pool.",
      actionId: "dir-reset-filters",
      actionLabel: "Reset Filters",
    });
    el("dir-reset-filters").addEventListener("click", () => {
      el("dir-search").value = "";
      activeSeg = "all";
      el("dir-provenance").value = "all";
      renderPool();
    });
    return;
  }

  if (viewMode === "cards") {
    el("dir-content").innerHTML = `
      <div class="picks-grid">
        ${filtered
          .map((c, idx) => {
            const isYt = c.platform === "youtube_india";
            const isVer = Boolean(c.provenance?.is_verified_public);
            const saved = isShortlisted(c.creator_id);
            const name = c.creator_name || c.creator_id;
            return `
              <article class="pick-card">
                <div class="pick-head">
                  <div class="pick-id-group">
                    <span class="monogram-avatar ${isYt ? "yt" : ""}" aria-hidden="true">${escapeHtml(initialsOf(name))}</span>
                    <div style="min-width:0;">
                      <div class="pick-name">${escapeHtml(name)}</div>
                      <div class="pick-platform">${escapeHtml(c.verified_handle || "Sample creator")}</div>
                    </div>
                  </div>
                  <span class="tag ${isVer ? "tag-ok" : "tag-warn"}">${isVer ? "Verified" : "Sample"}</span>
                </div>
                <div class="pick-tags">
                  <span class="tag tag-cobalt">${escapeHtml(isYt ? "YouTube India" : "Instagram")}</span>
                  <span class="tag">${escapeHtml(c.category || "General")}</span>
                </div>
                <div class="pick-stats">
                  <div>
                    <div class="pick-stat-k">Audience</div>
                    <div class="pick-stat-v">${fmtCompact(c.followers)} ${isYt ? "subs" : "fol."}</div>
                    <div style="font-size:0.7rem;color:var(--ink-muted);">${isYt ? `${fmtCompact(c.historical_avg_views)} avg views` : `${fmtNum(c.historical_avg_likes)} avg likes`}</div>
                  </div>
                  <div>
                    <div class="pick-stat-k">${isVer && !c.is_verified_quote ? "Pricing" : "Est. Fee"}</div>
                    <div class="pick-stat-v">${isVer && !c.is_verified_quote ? "Quote required" : fmtINR(c.estimated_fee_inr)}</div>
                    <div style="font-size:0.7rem;color:var(--ink-muted);">${isVer && !c.is_verified_quote ? "Request direct quote" : `${fmtINR(c.fee_min_inr)} to ${fmtINR(c.fee_max_inr)}`}</div>
                  </div>
                </div>
                <div class="pick-footer">
                  <button type="button" class="btn btn-sm btn-save" data-dir-save="${idx}" aria-pressed="${saved}">${saved ? "Saved" : "Save"}</button>
                  <button type="button" class="btn btn-sm" data-dir-idx="${idx}">View Profile</button>
                </div>
              </article>`;
          })
          .join("")}
      </div>`;
  } else {
    el("dir-content").innerHTML = `
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Creator</th>
              <th>Platform</th>
              <th>Category</th>
              <th>Audience</th>
              <th>Recent Avg</th>
              <th>Est. Fee</th>
              <th>Profile</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            ${filtered
              .map((c, idx) => {
                const isYt = c.platform === "youtube_india";
                const isVer = Boolean(c.provenance?.is_verified_public);
                const saved = isShortlisted(c.creator_id);
                const name = c.creator_name || c.creator_id;
                const avgLine = isYt
                  ? `${fmtCompact(c.historical_avg_views)} views<br /><span class="pick-platform">${fmtNum(c.historical_avg_likes)} likes</span>`
                  : `${fmtNum(c.historical_avg_likes)} likes<br /><span class="pick-platform">${fmtNum(c.historical_avg_comments)} cmts</span>`;
                return `
                  <tr>
                    <td>
                      <div style="display:flex;align-items:center;gap:8px;">
                        <span class="monogram-avatar ${isYt ? "yt" : ""}" style="width:34px;height:34px;font-size:0.72rem;" aria-hidden="true">${escapeHtml(initialsOf(name))}</span>
                        <div>
                          <strong>${escapeHtml(name)}</strong>
                          <div class="pick-platform">${escapeHtml(c.verified_handle || "Sample creator")}</div>
                        </div>
                      </div>
                    </td>
                    <td>${escapeHtml(isYt ? "YouTube" : "Instagram")}<div class="pick-platform">${escapeHtml((c.language || "").toUpperCase())}</div></td>
                    <td>${escapeHtml(c.category || "General")}</td>
                    <td class="num-cell" style="white-space:nowrap;">${fmtCompact(c.followers)} ${isYt ? "subs" : "fol."}</td>
                    <td class="num-cell">${avgLine}</td>
                    <td class="num-cell">
                      ${
                        isVer && !c.is_verified_quote
                          ? `<span>Quote required</span><div class="pick-platform">Public stats only</div>`
                          : `${fmtINR(c.estimated_fee_inr)}<div class="pick-platform">${fmtINR(c.fee_min_inr)} to ${fmtINR(c.fee_max_inr)}</div>`
                      }
                    </td>
                    <td><span class="tag ${isVer ? "tag-ok" : "tag-warn"}">${isVer ? "Verified" : "Sample"}</span></td>
                    <td>
                      <div style="display:flex;gap:6px;">
                        <button type="button" class="btn btn-sm btn-save" data-dir-save="${idx}" aria-pressed="${saved}">${saved ? "Saved" : "Save"}</button>
                        <button type="button" class="btn btn-sm" data-dir-idx="${idx}">View</button>
                      </div>
                    </td>
                  </tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>`;
  }

  el("dir-content").querySelectorAll("[data-dir-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      openDirModal(filtered[Number(btn.getAttribute("data-dir-idx"))], btn);
    });
  });
  el("dir-content").querySelectorAll("[data-dir-save]").forEach((btn) => {
    btn.addEventListener("click", () => {
      handleSaveToggle(filtered[Number(btn.getAttribute("data-dir-save"))]);
    });
  });
}

function openDirModal(c, triggerEl) {
  lastFocused = triggerEl || document.activeElement;
  const isYt = c.platform === "youtube_india";
  const prov = c.provenance || {};
  const profileUrl = safeHttpsUrl(c.profile_url);
  const saved = isShortlisted(c.creator_id);

  el("dir-modal-title").textContent = c.creator_name || c.creator_id;
  el("dir-modal-sub").textContent = `${fmtPlatform(c.platform)}${c.verified_handle ? ` · ${c.verified_handle}` : ""}`;

  const videos = Array.isArray(c.recent_content) ? c.recent_content : [];
  el("dir-modal-body").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
      <div class="pick-tags">
        <span class="tag ${prov.is_verified_public ? "tag-ok" : "tag-warn"}">${prov.is_verified_public ? "Verified Public Profile" : "Sample Planning Profile"}</span>
        <span class="tag">${c.is_verified_quote ? "Confirmed Quote" : prov.is_verified_public ? "Quote Required" : "Sample Tier"}</span>
      </div>
      <button type="button" class="btn btn-sm btn-save" id="dir-modal-save-btn" aria-pressed="${saved}">${saved ? "Saved to Shortlist" : "Save to Shortlist"}</button>
    </div>
    <div class="meta-grid">
      <div class="meta-cell"><div class="pick-stat-k">Audience</div><div style="font-size:0.88rem;margin-top:4px;">${fmtNum(c.followers)} ${isYt ? "subscribers" : "followers"}</div></div>
      <div class="meta-cell"><div class="pick-stat-k">Category</div><div style="font-size:0.88rem;margin-top:4px;">${escapeHtml(c.category || "General")}</div></div>
      <div class="meta-cell"><div class="pick-stat-k">Location</div><div style="font-size:0.84rem;margin-top:4px;">India${c.language ? ` · Language: ${escapeHtml(c.language.toUpperCase())}` : ""}</div></div>
      <div class="meta-cell"><div class="pick-stat-k">Updated</div><div style="font-size:0.84rem;margin-top:4px;">${escapeHtml(prov.observation_timestamp ? fmtDate(prov.observation_timestamp) : "Sample record")}</div></div>
    </div>
    <div class="notice-banner">
      ${
        prov.is_verified_public && !c.is_verified_quote
          ? `<strong>Pricing:</strong> Quote required directly from the creator. SpendWise never attaches estimated fees to named public creators.`
          : `<strong>Sample planning estimate:</strong> ${fmtINR(c.estimated_fee_inr)} (range ${fmtINR(c.fee_min_inr)} to ${fmtINR(c.fee_max_inr)}) for budgeting demos.`
      }
    </div>
    ${
      videos.length
        ? `<div style="display:flex;flex-direction:column;gap:8px;">
            <div class="field-label" style="margin:0;">Recent Videos (${videos.length})</div>
            ${videos
              .map((v) => {
                const vUrl = safeHttpsUrl(v.content_url);
                return `
                  <div class="video-item">
                    <div class="video-item-top">
                      <strong style="font-size:0.86rem;">${escapeHtml(v.title_or_caption || "Video")}</strong>
                      ${vUrl ? `<a class="btn btn-sm" href="${escapeHtml(vUrl)}" target="_blank" rel="noopener noreferrer">Watch</a>` : ""}
                    </div>
                    <div class="video-stats">
                      <span>${fmtDate(v.published_at_utc)}</span>
                      <span>${fmtNum(v.views)} views</span>
                      <span>${fmtNum(v.likes)} likes</span>
                      <span>${fmtNum(v.comments)} comments</span>
                    </div>
                  </div>`;
              })
              .join("")}
          </div>`
        : `<div class="notice-banner">This is a sample Instagram profile included for campaign budgeting demos.</div>`
    }
    ${profileUrl ? `<div><a class="btn btn-primary btn-sm" href="${escapeHtml(profileUrl)}" target="_blank" rel="noopener noreferrer">Open Channel on YouTube</a></div>` : ""}
  `;

  el("dir-modal-save-btn").addEventListener("click", (e) => {
    const added = toggleShortlist(c);
    e.currentTarget.setAttribute("aria-pressed", String(added));
    e.currentTarget.textContent = added ? "Saved to Shortlist" : "Save to Shortlist";
    showToast(added ? `Saved ${c.creator_name || c.creator_id}.` : `Removed ${c.creator_name || c.creator_id}.`, added ? "ok" : "info");
  });

  el("dir-modal").classList.remove("hidden");
  el("dir-modal-close").focus();
}

function closeDirModal() {
  const modal = el("dir-modal");
  if (modal.classList.contains("hidden")) return;
  modal.classList.add("hidden");
  if (lastFocused && typeof lastFocused.focus === "function") lastFocused.focus();
}

el("dir-modal-close").addEventListener("click", closeDirModal);
el("dir-modal").addEventListener("click", (e) => {
  if (e.target === el("dir-modal")) closeDirModal();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeDirModal();
});

el("dir-seg-tabs").querySelectorAll("[data-seg]").forEach((btn) => {
  btn.addEventListener("click", () => {
    activeSeg = btn.getAttribute("data-seg");
    renderPool();
  });
});

el("dir-view-toggle").querySelectorAll("[data-view]").forEach((btn) => {
  btn.addEventListener("click", () => {
    viewMode = btn.getAttribute("data-view");
    setDirectoryView(viewMode);
    renderPool();
  });
});

el("dir-export-btn").addEventListener("click", () => {
  if (!lastFiltered.length) {
    showToast("No profiles to export.", "info");
    return;
  }
  downloadCsv(
    "SpendWise_Reference_Pool.csv",
    ["Creator", "Handle", "Platform", "Category", "Language", "Audience", "Fee Status", "Sample Estimate INR", "Profile Type", "Profile URL"],
    lastFiltered.map((c) => {
      const hideFee = Boolean(c.provenance?.is_verified_public && !c.is_verified_quote);
      return [
        c.creator_name || c.creator_id,
        c.verified_handle || "",
        fmtPlatform(c.platform),
        c.category || "",
        c.language || "",
        c.followers || 0,
        hideFee ? "Quote required" : "Sample tier estimate",
        hideFee ? "" : c.estimated_fee_inr || 0,
        c.provenance?.is_verified_public ? "Verified Public Profile" : "Sample Profile",
        c.profile_url || "",
      ];
    })
  );
  showToast(`Exported ${lastFiltered.length} profile${lastFiltered.length === 1 ? "" : "s"}.`, "ok");
});

["dir-search", "dir-provenance", "dir-sort"].forEach((id) => {
  el(id).addEventListener("input", renderPool);
  el(id).addEventListener("change", renderPool);
});

window.addEventListener(WORKSPACE_EVENT, (e) => {
  if (e.detail?.kind === "shortlist" && allRows.length) renderPool();
});

async function loadAllData() {
  el("prov-live-counts").innerHTML = skeletonMetricsHtml({ count: 4, label: "Loading catalog summary" });
  el("dir-content").innerHTML = skeletonTableHtml({ rows: 6, cols: 8, label: "Loading reference pool" });
  try {
    const dir = await api.creatorsDirectory();
    const yt = dir.youtube_india_creators || [];
    const ig = dir.instagram_creators || [];
    allRows = [...yt, ...ig];

    el("prov-live-counts").innerHTML = `
      <div class="summary-numbers">
        <div class="summary-stat">
          <div class="summary-stat-label">Verified YouTube India</div>
          <div class="summary-stat-value">${yt.length}</div>
          <div class="summary-stat-sub">Checked ${escapeHtml(fmtDate(dir.updated_at_utc))}</div>
        </div>
        <div class="summary-stat">
          <div class="summary-stat-label">Sample Instagram</div>
          <div class="summary-stat-value">${ig.length}</div>
          <div class="summary-stat-sub">For campaign planning demos</div>
        </div>
        <div class="summary-stat">
          <div class="summary-stat-label">Confirmed Quotes</div>
          <div class="summary-stat-value">0</div>
          <div class="summary-stat-sub">Current fees are estimates</div>
        </div>
        <div class="summary-stat">
          <div class="summary-stat-label">Planning Range</div>
          <div class="summary-stat-value">-25% / +35%</div>
          <div class="summary-stat-sub">Shown around every fee midpoint</div>
        </div>
      </div>
    `;
    el("tab-pool").textContent = `Reference Pool (${allRows.length})`;
    el("directory-banner").textContent = `Showing ${yt.length} verified public YouTube India channels (public stats only, Quote required) and ${ig.length} anonymized sample Instagram profiles. No estimated fees are attached to named creators.`;
    renderPool();
  } catch (err) {
    el("prov-live-counts").innerHTML = renderErrorState({
      title: "Could not load summary",
      message: err.message,
      retryId: "prov-retry",
      hint: "Confirm the SpendWise server is running on port 8000.",
    });
    el("prov-retry").addEventListener("click", loadAllData);
    el("dir-content").innerHTML = "";
  }
}

renderChecklist();
if (new URLSearchParams(window.location.search).get("tab") === "pool") {
  activateTab("pool");
}
loadAllData();
