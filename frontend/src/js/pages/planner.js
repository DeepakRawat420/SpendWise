import { api } from "../api.js";
import {
  escapeHtml,
  fmtBudgetShort,
  fmtCompact,
  fmtDate,
  fmtINR,
  fmtNum,
  fmtPlatform,
  initialsOf,
  safeHttpsUrl,
} from "../format.js";
import { initAppShell } from "../shell.js";
import {
  renderEmptyState,
  renderErrorState,
  setFieldError,
  showToast,
  skeletonPlannerHtml,
} from "../ui.js";
import {
  WORKSPACE_EVENT,
  downloadCsv,
  isShortlisted,
  toggleShortlist,
} from "../workspace.js";

initAppShell({ activeKey: "planner", pageTitle: "Campaign Planner" });

const BRIEF_STORAGE_KEY = "spendwise-campaign-brief-v1";

const CATEGORIES = [
  { id: "skincare sunscreen", label: "Skincare & Beauty", sub: "Serums, SPF, makeup" },
  { id: "fashion lifestyle", label: "Fashion & Apparel", sub: "Ethnic, streetwear, D2C" },
  { id: "tech gadgets", label: "Tech & Gadgets", sub: "Phones, audio, apps" },
  { id: "fitness wellness", label: "Fitness & Wellness", sub: "Nutrition, gym, health" },
  { id: "food beverage", label: "Food & Beverage", sub: "Snacks, coffee, recipes" },
  { id: "education finance", label: "Education & Finance", sub: "Courses, fintech, apps" },
  { id: "gaming entertainment", label: "Gaming & Comedy", sub: "Youth & mass reach" },
  { id: "travel lifestyle", label: "Travel & Lifestyle", sub: "Vlogs, stays, culture" },
];

const AUDIENCES = [
  "College students",
  "Young professionals",
  "Gen Z shoppers",
  "Parents & families",
  "Fitness enthusiasts",
  "Tech buyers",
];

const AGES = ["18-24", "25-34", "18-34", "35-44", "All ages"];
const LANGUAGES = ["Any", "Hindi", "English", "Hinglish", "Regional"];
const REGIONS = ["Pan-India", "Mumbai", "Delhi NCR", "Bengaluru", "Tier 2 & 3"];

const DEFAULT_BRIEF = {
  name: "",
  category: "skincare sunscreen",
  objective: "awareness",
  audience: "College students",
  audienceCustom: "",
  age: "18-24",
  language: "Any",
  region: "Pan-India",
  platforms: ["instagram", "youtube_india"],
  budget: 1000000,
  reservePct: 0,
  riskMode: "balanced",
  modelVersion: "influencer-intel-v4",
  pricePreset: "standard",
};

let brief = loadSavedBrief();
let step = 1;
let currentPlan = null;
let showAllCards = false;
let lastFocusedEl = null;
const directoryMap = new Map();

const el = (id) => document.getElementById(id);

function loadSavedBrief() {
  try {
    const raw = localStorage.getItem(BRIEF_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_BRIEF, platforms: [...DEFAULT_BRIEF.platforms] };
    const parsed = JSON.parse(raw);
    return {
      ...DEFAULT_BRIEF,
      ...parsed,
      platforms:
        Array.isArray(parsed.platforms) && parsed.platforms.length
          ? parsed.platforms
          : [...DEFAULT_BRIEF.platforms],
    };
  } catch {
    return { ...DEFAULT_BRIEF, platforms: [...DEFAULT_BRIEF.platforms] };
  }
}

function saveBrief() {
  try {
    localStorage.setItem(BRIEF_STORAGE_KEY, JSON.stringify(brief));
  } catch {
    // Storage unavailable
  }
  window.dispatchEvent(new CustomEvent(WORKSPACE_EVENT, { detail: { kind: "brief" } }));
}

function hasSavedBrief() {
  try {
    return Boolean(localStorage.getItem(BRIEF_STORAGE_KEY));
  } catch {
    return false;
  }
}

function categoryLabel(id) {
  return CATEGORIES.find((c) => c.id === id)?.label || id;
}

function activeAudience() {
  return (brief.audienceCustom || "").trim() || brief.audience;
}

function buildGoalText() {
  const parts = [
    brief.name ? `${brief.name}:` : "",
    `${brief.region === "Pan-India" ? "Indian" : brief.region} ${categoryLabel(brief.category).toLowerCase()} launch`,
    `targeting ${activeAudience().toLowerCase()}`,
    brief.age && brief.age !== "All ages" ? `aged ${brief.age}` : "",
    brief.language && brief.language !== "Any" ? `in ${brief.language}` : "",
    `${fmtINR(brief.budget)} budget`,
    `${brief.objective} objective`,
  ].filter(Boolean);

  const hasIg = brief.platforms.includes("instagram");
  const hasYt = brief.platforms.includes("youtube_india");
  const platClause =
    hasIg && hasYt ? "Instagram and YouTube." : hasYt ? "YouTube only." : "Instagram only.";
  return `${parts.join(", ")}. Platforms: ${platClause}`;
}

function buildGuardrailPushback() {
  const clauses = [];
  if (brief.riskMode === "low_only") clauses.push("Only low-risk creators");
  if (brief.riskMode === "micro_safe") clauses.push("Only low-risk micro creators");
  if (brief.reservePct > 0) clauses.push(`Hold at least ${brief.reservePct}% in reserve`);
  return clauses.length ? clauses.join(". ") : null;
}

/* ---------- Onboarding Wizard Rendering ---------- */
function renderWizardOptions() {
  el("ob-categories").innerHTML = CATEGORIES.map(
    (c) => `
    <button type="button" class="choice-card" data-cat="${escapeHtml(c.id)}" aria-pressed="${brief.category === c.id}">
      <span class="choice-title">${escapeHtml(c.label)}</span>
      <span class="choice-sub">${escapeHtml(c.sub)}</span>
    </button>`
  ).join("");
  el("ob-categories").querySelectorAll("[data-cat]").forEach((btn) => {
    btn.addEventListener("click", () => {
      brief.category = btn.getAttribute("data-cat");
      syncWizardUI();
    });
  });

  el("ob-audiences").innerHTML = AUDIENCES.map(
    (a) => `<button type="button" class="select-chip" data-aud="${escapeHtml(a)}" aria-pressed="${brief.audience === a && !brief.audienceCustom}">${escapeHtml(a)}</button>`
  ).join("");
  el("ob-audiences").querySelectorAll("[data-aud]").forEach((btn) => {
    btn.addEventListener("click", () => {
      brief.audience = btn.getAttribute("data-aud");
      brief.audienceCustom = "";
      el("ob-audience-custom").value = "";
      syncWizardUI();
    });
  });

  el("ob-ages").innerHTML = AGES.map(
    (a) => `<button type="button" class="select-chip" data-age="${escapeHtml(a)}" aria-pressed="${brief.age === a}">${escapeHtml(a)}</button>`
  ).join("");
  el("ob-ages").querySelectorAll("[data-age]").forEach((btn) => {
    btn.addEventListener("click", () => {
      brief.age = btn.getAttribute("data-age");
      syncWizardUI();
    });
  });

  el("ob-languages").innerHTML = LANGUAGES.map(
    (l) => `<button type="button" class="select-chip" data-lang="${escapeHtml(l)}" aria-pressed="${brief.language === l}">${escapeHtml(l)}</button>`
  ).join("");
  el("ob-languages").querySelectorAll("[data-lang]").forEach((btn) => {
    btn.addEventListener("click", () => {
      brief.language = btn.getAttribute("data-lang");
      syncWizardUI();
    });
  });

  el("ob-regions").innerHTML = REGIONS.map(
    (r) => `<button type="button" class="select-chip" data-reg="${escapeHtml(r)}" aria-pressed="${brief.region === r}">${escapeHtml(r)}</button>`
  ).join("");
  el("ob-regions").querySelectorAll("[data-reg]").forEach((btn) => {
    btn.addEventListener("click", () => {
      brief.region = btn.getAttribute("data-reg");
      syncWizardUI();
    });
  });
}

function syncWizardUI() {
  el("ob-name").value = brief.name || "";
  el("ob-audience-custom").value = brief.audienceCustom || "";
  el("ob-budget-number").value = String(brief.budget);
  el("ob-budget-slider").value = String(Math.min(5000000, Math.max(100000, brief.budget)));
  el("ob-budget-readout").textContent = fmtINR(brief.budget);
  el("ob-reserve-slider").value = String(brief.reservePct);
  el("ob-reserve-pct-label").textContent = `${brief.reservePct}%`;
  const resInr = Math.round((brief.budget * brief.reservePct) / 100);
  el("ob-reserve-readout").textContent =
    brief.reservePct > 0
      ? `Hold at least ${fmtINR(resInr)} for Wave-2 follow-ups`
      : "No minimum reserve floor (optimizer balances spend naturally)";
  el("ob-model-version").value = brief.modelVersion;
  el("ob-price-preset").value = brief.pricePreset;

  el("ob-categories").querySelectorAll("[data-cat]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.getAttribute("data-cat") === brief.category));
  });
  el("ob-objectives").querySelectorAll("[data-obj]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.getAttribute("data-obj") === brief.objective));
  });
  el("ob-audiences").querySelectorAll("[data-aud]").forEach((b) => {
    b.setAttribute("aria-pressed", String(!brief.audienceCustom && b.getAttribute("data-aud") === brief.audience));
  });
  el("ob-ages").querySelectorAll("[data-age]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.getAttribute("data-age") === brief.age));
  });
  el("ob-languages").querySelectorAll("[data-lang]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.getAttribute("data-lang") === brief.language));
  });
  el("ob-regions").querySelectorAll("[data-reg]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.getAttribute("data-reg") === brief.region));
  });
  el("ob-platforms").querySelectorAll("[data-plat]").forEach((b) => {
    b.setAttribute("aria-pressed", String(brief.platforms.includes(b.getAttribute("data-plat"))));
  });
  el("ob-budget-presets").querySelectorAll("[data-budget]").forEach((b) => {
    b.setAttribute("aria-pressed", String(Number(b.getAttribute("data-budget")) === Number(brief.budget)));
  });
  el("ob-risk").querySelectorAll("[data-risk]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.getAttribute("data-risk") === brief.riskMode));
  });

  // Review grid
  const riskLabel =
    brief.riskMode === "low_only"
      ? "Strict (Low-risk only)"
      : brief.riskMode === "micro_safe"
      ? "Micro & Safe (<=100K)"
      : "Balanced";
  el("ob-review-summary").innerHTML = `
    <div class="review-row"><span class="review-k">Campaign</span><span class="review-v">${escapeHtml(brief.name || `${categoryLabel(brief.category)} Campaign`)}</span></div>
    <div class="review-row"><span class="review-k">Objective</span><span class="review-v">${brief.objective === "awareness" ? "Awareness & Reach" : "Engagement & Conversions"}</span></div>
    <div class="review-row"><span class="review-k">Audience</span><span class="review-v">${escapeHtml(activeAudience())} (${escapeHtml(brief.age)})</span></div>
    <div class="review-row"><span class="review-k">Market &amp; Language</span><span class="review-v">${escapeHtml(brief.region)} · ${escapeHtml(brief.language)}</span></div>
    <div class="review-row"><span class="review-k">Platforms</span><span class="review-v">${escapeHtml(brief.platforms.map(fmtPlatform).join(", ") || "None selected")}</span></div>
    <div class="review-row"><span class="review-k">Budget &amp; Reserve</span><span class="review-v">${fmtINR(brief.budget)}${brief.reservePct > 0 ? ` (${brief.reservePct}% reserve floor)` : ""}</span></div>
    <div class="review-row"><span class="review-k">Risk Screening</span><span class="review-v">${escapeHtml(riskLabel)}</span></div>
    <div class="review-row"><span class="review-k">Rates &amp; Model</span><span class="review-v">${escapeHtml(brief.pricePreset === "lean" ? "Lower (-25%)" : brief.pricePreset === "premium" ? "Peak (+30%)" : "Standard")} · ${brief.modelVersion === "influencer-intel-v5-exp" ? "Experimental" : "Standard"}</span></div>
  `;
}

function goToStep(nextStep) {
  step = Math.max(1, Math.min(4, nextStep));
  document.querySelectorAll("[data-step-pane]").forEach((pane) => {
    pane.classList.toggle("hidden", Number(pane.getAttribute("data-step-pane")) !== step);
  });
  document.querySelectorAll("[data-step-go]").forEach((tab) => {
    const idx = Number(tab.getAttribute("data-step-go"));
    if (idx === step) {
      tab.setAttribute("aria-current", "step");
      tab.classList.remove("is-done");
    } else {
      tab.removeAttribute("aria-current");
      tab.classList.toggle("is-done", idx < step);
    }
  });
  el("ob-step-indicator").textContent = `Step ${step} of 4`;
  el("ob-back-btn").classList.toggle("hidden", step === 1);
  el("ob-next-btn").classList.toggle("hidden", step === 4);
  el("ob-generate-btn").classList.toggle("hidden", step !== 4);
  syncWizardUI();
}

function showWizard(startStep = 1) {
  el("onboarding-wizard").classList.remove("hidden");
  el("active-brief-bar").classList.add("hidden");
  el("btn-new-campaign").classList.add("hidden");
  el("btn-load-example").classList.remove("hidden");
  el("page-intro-sub").textContent =
    "Walk through four quick steps to configure your Indian creator campaign, budget guardrails, and platform mix.";
  goToStep(startStep);
}

function showResultsShell() {
  el("onboarding-wizard").classList.add("hidden");
  el("active-brief-bar").classList.remove("hidden");
  el("btn-new-campaign").classList.remove("hidden");
  el("btn-load-example").classList.add("hidden");
  el("page-intro-sub").textContent =
    "Review your balanced creator lineup, adjust guardrails cleanly, or edit your campaign brief anytime.";
  renderActiveBriefBar();
}

function renderActiveBriefBar() {
  el("active-campaign-title").textContent =
    brief.name || `${categoryLabel(brief.category)} Campaign`;
  el("active-brief-chips").innerHTML = [
    categoryLabel(brief.category),
    brief.objective === "awareness" ? "Awareness" : "Conversions",
    `${activeAudience()} (${brief.age})`,
    brief.region,
    ...brief.platforms.map(fmtPlatform),
    fmtINR(brief.budget),
  ]
    .map((txt) => `<span class="tag">${escapeHtml(txt)}</span>`)
    .join("");

  el("btn-safe-only").setAttribute("aria-pressed", String(brief.riskMode !== "balanced"));
  el("btn-reserve-30").setAttribute("aria-pressed", String(brief.reservePct >= 30));
  el("quick-preset-select").value = brief.pricePreset;
}

/* ---------- Helper Formatters (anonymizes real creator names next to estimated fees) ---------- */
const slotLabelMap = new Map();

function getSlotLabel(c) {
  const cid = String(c?.creator_id || "creator");
  if (slotLabelMap.has(cid)) return slotLabelMap.get(cid);
  const dirEntry = directoryMap.get(cid) || {};
  const catRaw = String(dirEntry.category || c?.category || "Creator").split(/[&/,]/)[0].trim();
  const cat = catRaw ? catRaw.replace(/\b\w/g, (ch) => ch.toUpperCase()) : "Creator";
  const prefix = c?.platform === "youtube_india" ? "YT" : "IG";
  const num = String(slotLabelMap.size + 1).padStart(2, "0");
  const label = `${cat} Slot ${prefix}-${num}`;
  slotLabelMap.set(cid, label);
  return label;
}

function isAnonymizedEstimate(c) {
  return Boolean(
    c?.platform === "youtube_india" &&
      (c?.provenance?.is_verified_public || directoryMap.has(c?.creator_id)) &&
      !c?.is_verified_quote
  );
}

function displayName(c) {
  if (isAnonymizedEstimate(c)) return getSlotLabel(c);
  const dirEntry = directoryMap.get(c.creator_id);
  if (dirEntry?.creator_name && c.is_verified_quote) return dirEntry.creator_name;
  if (c.creator_name && c.is_verified_quote) return c.creator_name;
  const raw = String(c.creator_id || "Creator");
  if (raw.startsWith("yt_")) return getSlotLabel(c);
  return c.creator_name || raw;
}

function displaySub(c) {
  const isYt = c.platform === "youtube_india";
  const aud = escapeHtml(`${fmtCompact(c.followers)} ${isYt ? "subs" : "followers"}`);
  if (isAnonymizedEstimate(c)) {
    const lang = (directoryMap.get(c.creator_id)?.language || c.language || "IN").toUpperCase();
    return `Anonymized tier · ${escapeHtml(lang)}<br />${aud}`;
  }
  return `${escapeHtml(fmtPlatform(c.platform))} · ${aud}`;
}

function parseOverrideJson() {
  const raw = el("override-json").value.trim();
  if (!raw) return null;
  const parsed = JSON.parse(raw);
  if (!Array.isArray(parsed)) {
    throw new Error("Please enter a valid JSON list of creators.");
  }
  return parsed;
}

function computeCutBudget(currentBudget) {
  const target = Number(currentBudget || 1000000) * 0.6;
  if (target >= 100000) return Math.max(100000, Math.round(target / 50000) * 50000);
  if (target >= 10000) return Math.round(target / 5000) * 5000;
  return Math.max(1000, Math.round(target / 1000) * 1000);
}

function provTag(c) {
  const prov = c.provenance || {};
  if (prov.is_verified_public) return `<span class="tag tag-ok">Verified Profile</span>`;
  if (prov.is_historical) return `<span class="tag tag-warn">Archive Record</span>`;
  return `<span class="tag tag-warn">Sample Profile</span>`;
}

function feeTag(c) {
  if (c.is_verified_quote) return `<span class="tag tag-ok">Confirmed Quote</span>`;
  if (c.fee_type === "licensed_third_party_pricing") return `<span class="tag tag-cobalt">Market Rate</span>`;
  return `<span class="tag">Estimated Fee</span>`;
}

function badgeToneClass(tone) {
  if (tone === "ok") return "tag-ok";
  if (tone === "warn") return "tag-warn";
  if (tone === "risk") return "tag-risk";
  return "";
}

function shortBadge(label) {
  const s = String(label || "");
  if (s.includes("Hold & Cap")) return "Hold & Cap";
  if (s.includes("Flagged")) return "Needs Review";
  if (s.includes("Aligned")) return "Good Fit";
  if (s.includes("Muted")) return "Low Signal";
  return "Review";
}

function scrubNamedCreators(input) {
  let text = String(input || "");
  for (const [cid, entry] of directoryMap.entries()) {
    const slot = getSlotLabel({ ...entry, creator_id: cid, platform: entry.platform || "youtube_india" });
    if (cid) text = text.replace(new RegExp(cid.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi"), slot);
    if (entry.creator_name) {
      text = text.replace(new RegExp(entry.creator_name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi"), slot);
    }
    if (entry.verified_handle) {
      text = text.replace(new RegExp(entry.verified_handle.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi"), slot);
    }
  }
  return text.replace(/\byt_[a-z0-9_]+\b/gi, (m) => getSlotLabel({ creator_id: m, platform: "youtube_india" }));
}

function formatReadableNote(note) {
  return scrubNamedCreators(note || "Plan ready.")
    .replace(/internal heuristic (?:estimated )?fee(?:s| estimates)?/gi, "estimated fees")
    .replace(/internal heuristic estimated fee range/gi, "estimated fee range")
    .replace(/ML model-generated performance predictions/gi, "Model forecasts")
    .replace(/ML model-generated predictions/gi, "Model forecasts")
    .replace(/simulated Instagram creator records/gi, "sample Instagram profiles")
    .replace(/simulated Instagram records/gi, "sample Instagram profiles")
    .replace(/Trend Scout v3/gi, "Trend data");
}

/* ---------- Results Rendering ---------- */
function setPlannerState(mode, title = "", body = "") {
  const box = el("planner-state");
  const results = el("planner-results");
  if (mode === "loading") {
    box.innerHTML = skeletonPlannerHtml();
    results.classList.add("hidden");
  } else if (mode === "error") {
    box.innerHTML = renderErrorState({
      title: title || "Could not generate plan",
      message: body,
      retryId: "retry-plan-btn",
      hint: "Make sure the SpendWise server is running on port 8000, then retry.",
    });
    results.classList.add("hidden");
    const retry = el("retry-plan-btn");
    if (retry) retry.addEventListener("click", () => runPlan(buildGuardrailPushback(), null));
  } else if (mode === "empty") {
    box.innerHTML = renderEmptyState({
      icon: "scale",
      title: title || "Complete setup to see recommendations",
      message: body,
    });
    results.classList.add("hidden");
  } else {
    box.innerHTML = "";
    results.classList.remove("hidden");
  }
}

function renderBrief(data) {
  const prov = data.provenance_summary || {};
  const platTags = Object.entries(data.platform_coverage || {})
    .map(([plat, info]) => {
      const cls = info.status === "ok" ? "tag-ok" : "tag-warn";
      return `<span class="tag ${cls}">${escapeHtml(fmtPlatform(plat))}: ${escapeHtml(info.selected_count)} selected</span>`;
    })
    .join("");

  el("brief-section").innerHTML = `
    <div class="brief-head">
      <span class="brief-title">Campaign Summary</span>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">${platTags}</div>
    </div>
    <p class="brief-prose">${escapeHtml(formatReadableNote(data.co_pilot_note))}</p>
    ${
      data.clarifying_question
        ? `<div class="brief-question"><strong>Quick note:</strong> ${escapeHtml(data.clarifying_question)}</div>`
        : ""
    }
    <div class="prov-summary-strip">
      ${prov.verified_public_count ? `<span class="tag tag-ok">${prov.verified_public_count} verified-tier slot${prov.verified_public_count === 1 ? "" : "s"}</span>` : ""}
      ${prov.simulated_or_estimated_count ? `<span class="tag tag-warn">${prov.simulated_or_estimated_count} sample Instagram profile${prov.simulated_or_estimated_count === 1 ? "" : "s"}</span>` : ""}
      <span class="tag tag-cobalt">Creator names hidden beside estimated fees</span>
    </div>
  `;
}

function renderBudget(data) {
  const d = data.decision;
  const perf = d.expected_campaign_performance;
  const jr = perf.joint_uncertainty_range || {};
  const feeRange = d.estimated_fee_range_total || {};
  const budget = Math.max(1, Number(d.total_budget || 0));
  const alloc = Number(d.allocated_budget || 0);
  const reserve = Number(d.remaining_budget || 0);
  const maxFee = Number(feeRange.max_inr || alloc);
  const scaleMax = Math.max(budget, maxFee);

  const allocPct = Math.min(100, (alloc / scaleMax) * 100);
  const reservePct = Math.min(100 - allocPct, (reserve / scaleMax) * 100);
  const overPct = feeRange.max_fee_exceeds_budget ? Math.max(0, 100 - allocPct - reservePct) : 0;

  const byPlat = perf.by_platform || {};
  const ytViews = Number(perf.expected_total_youtube_views || 0);
  const igLikes = byPlat.instagram ? Number(byPlat.instagram.expected_likes || 0) : null;
  const ytLikes = byPlat.youtube_india ? Number(byPlat.youtube_india.expected_likes || 0) : null;
  const outcomeSub = [
    igLikes !== null ? `Instagram: ${fmtNum(igLikes)} likes` : null,
    ytLikes !== null ? `YouTube: ${fmtNum(ytLikes)} likes` : null,
    ytViews > 0 ? `${fmtCompact(ytViews)} views` : null,
  ]
    .filter(Boolean)
    .join(" · ");

  el("budget-section").innerHTML = `
    <div class="summary-numbers">
      <div class="summary-stat">
        <div class="summary-stat-label">Total Budget</div>
        <div class="summary-stat-value">${fmtINR(budget)}</div>
        <div class="summary-stat-sub">${d.selected_creators.length} selected · ${d.rejected_creators.length} not selected</div>
      </div>
      <div class="summary-stat">
        <div class="summary-stat-label">Planned Spend</div>
        <div class="summary-stat-value">${fmtINR(alloc)}</div>
        <div class="summary-stat-sub">Est. range ${fmtINR(feeRange.min_inr)} to ${fmtINR(feeRange.max_inr)}</div>
      </div>
      <div class="summary-stat">
        <div class="summary-stat-label">Wave-2 Reserve</div>
        <div class="summary-stat-value">${fmtINR(reserve)}</div>
        <div class="summary-stat-sub">${Math.round((reserve / budget) * 100)}% held back</div>
      </div>
      <div class="summary-stat">
        <div class="summary-stat-label">Projected Likes</div>
        <div class="summary-stat-value">${fmtNum(perf.expected_total_likes)}</div>
        <div class="summary-stat-sub">Likely range: ${fmtNum(jr.likes_lower)} to ${fmtNum(jr.likes_upper)}</div>
      </div>
    </div>

    <div class="budget-bar-block">
      <div class="budget-bar-track" role="img" aria-label="Budget allocation showing planned spend ${fmtINR(alloc)}, reserve ${fmtINR(reserve)}, and upper estimate ${fmtINR(maxFee)} against budget ${fmtINR(budget)}">
        <div class="budget-seg-alloc" style="width:${allocPct.toFixed(1)}%;"></div>
        <div class="budget-seg-reserve" style="width:${reservePct.toFixed(1)}%;"></div>
        ${overPct > 0 ? `<div class="budget-seg-over" style="width:${overPct.toFixed(1)}%;"></div>` : ""}
      </div>
      <div class="budget-bar-legend">
        <span>Planned Spend: ${fmtINR(alloc)} · Reserve: ${fmtINR(reserve)}</span>
        <span>${escapeHtml(outcomeSub || "Forecasted outcomes")}</span>
      </div>
    </div>

    ${
      feeRange.max_fee_exceeds_budget
        ? `<div class="overage-banner" role="status">Note: At the high end of estimated fees (${fmtINR(feeRange.max_inr)}), this lineup could exceed your ${fmtINR(budget)} budget by ${fmtINR(feeRange.max_fee_overage_inr)}. Confirm creator quotes before booking.</div>`
        : `<div style="font-size:0.84rem; color:var(--ink-muted);">Even at the high end of estimated fees (${fmtINR(feeRange.max_inr)}), this plan stays inside your ${fmtINR(budget)} budget.</div>`
    }
  `;
}

function renderPicks(selected) {
  const grid = el("picks-grid");
  const btn = el("toggle-show-all-btn");
  el("picks-heading").textContent = `Recommended Creators (${selected.length})`;
  btn.classList.toggle("hidden", selected.length <= 6);
  btn.textContent = showAllCards ? "Show top 6" : `Show all (${selected.length})`;

  if (!selected.length) {
    grid.innerHTML = renderEmptyState({
      icon: "scale",
      title: "No creators fit this brief",
      message: "Your current budget or risk guardrails excluded all candidates. Edit your brief to increase budget or relax filters.",
      actionId: "empty-edit-brief",
      actionLabel: "Edit Brief",
    });
    grid.style.display = "block";
    el("empty-edit-brief").addEventListener("click", () => showWizard(3));
    return;
  }
  grid.style.display = "";

  const visible = showAllCards ? selected : selected.slice(0, 6);
  grid.innerHTML = visible
    .map((c, idx) => {
      const name = displayName(c);
      const isYt = c.platform === "youtube_india";
      const lo = Number(c.uncertainty?.likes_lower || 0);
      const hi = Number(c.uncertainty?.likes_upper || 0);
      const maxV = Math.max(hi * 1.08, 1);
      const left = Math.min(100, (lo / maxV) * 100);
      const width = Math.max(4, Math.min(100 - left, ((hi - lo) / maxV) * 100));
      const metric2Label = isYt ? "Projected Views" : "Projected Comments";
      const metric2Val = isYt ? fmtCompact(c.predicted_views) : fmtNum(c.predicted_comments);
      const origIndex = selected.indexOf(c);

      return `
        <article class="pick-card">
          <div class="pick-head">
            <div class="pick-id-group">
              <span class="monogram-avatar ${isYt ? "yt" : ""}" aria-hidden="true">${escapeHtml(initialsOf(name))}</span>
              <div style="min-width:0;">
                <div class="pick-name">${escapeHtml(name)}</div>
                <div class="pick-platform">${displaySub(c)}</div>
              </div>
            </div>
            <span class="tag ${badgeToneClass(c.tension_badge?.tone)}">${escapeHtml(shortBadge(c.tension_badge?.label))}</span>
          </div>

          <div class="pick-tags">${provTag(c)}${feeTag(c)}</div>

          <div class="pick-stats">
            <div>
              <div class="pick-stat-k">Est. Fee</div>
              <div class="pick-stat-v">${fmtINR(c.allocated_budget)}</div>
              <div style="font-size:0.7rem;color:var(--ink-muted);">${fmtINR(c.fee_min_inr)} to ${fmtINR(c.fee_max_inr)}</div>
            </div>
            <div>
              <div class="pick-stat-k">Projected Likes</div>
              <div class="pick-stat-v">${fmtNum(c.predicted_likes)}</div>
              <div style="font-size:0.7rem;color:var(--ink-muted);">${metric2Label}: ${metric2Val}</div>
            </div>
          </div>

          <div class="ci-block">
            <div class="ci-track" role="img" aria-label="Likely likes range from ${fmtNum(lo)} to ${fmtNum(hi)}">
              <div class="ci-fill" style="left:${left.toFixed(1)}%;width:${width.toFixed(1)}%;"></div>
            </div>
            <div class="ci-labels"><span>Range: ${fmtNum(lo)}</span><span>${fmtNum(hi)}</span></div>
          </div>

          <p class="pick-reason"><strong>Why picked:</strong> ${escapeHtml(scrubNamedCreators(c.reason_picked || c.one_line_reason || "Strong value for this budget."))}</p>
          <p class="pick-reason"><strong>Keep in mind:</strong> ${escapeHtml(scrubNamedCreators(c.what_could_prove_wrong || "Confirm final quote before booking."))}</p>

          <div class="pick-footer">
            <button type="button" class="btn btn-sm btn-save" data-save-idx="${origIndex >= 0 ? origIndex : idx}" aria-pressed="${isShortlisted(c.creator_id)}">${isShortlisted(c.creator_id) ? "Saved" : "Save"}</button>
            <button type="button" class="btn btn-sm" data-inspect-idx="${origIndex >= 0 ? origIndex : idx}">View Details</button>
          </div>
        </article>`;
    })
    .join("");

  grid.querySelectorAll("[data-inspect-idx]").forEach((btnEl) => {
    btnEl.addEventListener("click", () => {
      openCreatorModal(selected[Number(btnEl.getAttribute("data-inspect-idx"))], btnEl);
    });
  });
  grid.querySelectorAll("[data-save-idx]").forEach((btnEl) => {
    btnEl.addEventListener("click", () => {
      const c = selected[Number(btnEl.getAttribute("data-save-idx"))];
      if (!c) return;
      const dirEntry = directoryMap.get(c.creator_id) || {};
      const added = toggleShortlist({
        ...c,
        creator_name: displayName(c),
        verified_handle: "",
        category: dirEntry.category || c.category || "General",
        is_anonymized_slot: isAnonymizedEstimate(c),
        profile_url: "",
      });
      showToast(added ? `Saved ${displayName(c)} to shortlist.` : `Removed ${displayName(c)}.`, added ? "ok" : "info");
      renderPicks(selected);
    });
  });
}

function renderExcluded(data) {
  const rej = data.decision.rejected_creators || [];
  const cfMap = Object.fromEntries((data.counterfactuals || []).map((cf) => [cf.creator_id, cf.recovery_path]));
  if (!rej.length) {
    el("panel-excluded").innerHTML = renderEmptyState({
      icon: "inbox",
      title: "Every creator was selected",
      message: "No eligible creators were left out under your current budget and guardrails.",
    });
    return;
  }

  el("panel-excluded").innerHTML = `
    <div class="table-wrap">
      <table class="data-table">
        <thead><tr><th>Creator</th><th>Platform</th><th>Est. Fee (Range)</th><th>Why Not Selected</th></tr></thead>
        <tbody>
          ${rej
            .map(
              (c) => `
            <tr>
              <td><strong>${escapeHtml(displayName(c))}</strong><div style="margin-top:4px;">${provTag(c)}</div></td>
              <td>${escapeHtml(fmtPlatform(c.platform))}</td>
              <td class="num-cell">${fmtINR(c.estimated_fee_inr)}<div style="font-size:0.72rem;color:var(--ink-muted);">${fmtINR(c.fee_min_inr)} to ${fmtINR(c.fee_max_inr)}</div></td>
              <td>
                <div>${escapeHtml(scrubNamedCreators(c.rejection_reason))}</div>
                ${
                  cfMap[c.creator_id]
                    ? `<div style="font-size:0.8rem;color:var(--ink-muted);margin-top:4px;">What would change this: ${escapeHtml(scrubNamedCreators(String(cfMap[c.creator_id]).replace(/^or\s+/i, "")))}</div>`
                    : ""
                }
              </td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>`;
}

function renderTimeMachine(data) {
  const perf = data.decision.expected_campaign_performance;
  const tm = data.time_machine || {};
  const swLikes = Number(perf.expected_total_likes || 0);
  const tmLikes = Number(tm.expected_total_likes || 0);
  const maxLikes = Math.max(swLikes, tmLikes, 1);

  el("panel-tm").innerHTML = `
    <div class="chart-card">
      <div>
        <h3 class="chart-title">How does this plan compare with picking the most-followed creators?</h3>
        <p class="chart-sub">Both options stay inside the same ${fmtINR(data.decision.total_budget)} budget.</p>
      </div>
      <div class="hbar-list">
        <div class="hbar-item">
          <div class="hbar-top"><span><strong>SpendWise Plan</strong> (${data.decision.selected_creators.length} creators)</span><span class="hbar-val">${fmtNum(swLikes)} likes</span></div>
          <div class="hbar-track"><div class="hbar-fill" style="width:${((swLikes / maxLikes) * 100).toFixed(1)}%;"></div></div>
        </div>
        <div class="hbar-item">
          <div class="hbar-top"><span>Most-Followed Strategy (${tm.selected_count || 0} creators, ${tm.flagged_or_moderate_count || 0} flagged for review)</span><span class="hbar-val">${fmtNum(tmLikes)} likes</span></div>
          <div class="hbar-track"><div class="hbar-fill alt" style="width:${((tmLikes / maxLikes) * 100).toFixed(1)}%;"></div></div>
        </div>
      </div>
    </div>`;
}

function renderWave2(data) {
  const w2 = data.wave2_checkin;
  if (!w2) return;
  const cls = w2.action === "Hold" ? "tag-ok" : "tag-warn";
  el("wave2-result").innerHTML = `
    <div class="notice-banner" style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
      <span class="tag ${cls}">${escapeHtml(w2.action)}</span>
      <span>${escapeHtml(w2.message)}</span>
    </div>`;
}

function renderNotesAndRaw(data) {
  const ts = data.trend_scout || {};
  el("agent-notes-box").innerHTML = `
    <div><strong>Trend Signal Summary:</strong> ${escapeHtml((ts.evidence || []).join(" "))}</div>
    <div style="margin-top:6px;"><strong>Note:</strong> ${escapeHtml((ts.limitations || []).join(" "))}</div>
  `;
  el("raw-json-pre").textContent = scrubNamedCreators(JSON.stringify(data, null, 2));
}

function renderAll(data) {
  currentPlan = data;
  renderActiveBriefBar();
  renderBrief(data);
  renderBudget(data);

  const diffEl = el("diff-section");
  if (data.diff_summary) {
    const ds = data.diff_summary;
    diffEl.classList.remove("hidden");
    diffEl.innerHTML =
      `<strong>What changed:</strong> ${escapeHtml(scrubNamedCreators(ds.what_changed))} ${escapeHtml(scrubNamedCreators(ds.what_dropped))}` +
      (ds.spotlight_counterfactual
        ? `<div style="margin-top:6px;"><strong>${escapeHtml(displayName(ds.spotlight_counterfactual))}:</strong> ${escapeHtml(scrubNamedCreators(String(ds.spotlight_counterfactual.recovery_path || "").replace(/^or\s+/i, "")))}</div>`
        : "");
  } else {
    diffEl.classList.add("hidden");
  }

  const cutTarget = computeCutBudget(data.decision.total_budget);
  el("btn-cut-budget").textContent = `Cut to ${fmtBudgetShort(cutTarget)}`;
  const rej = data.decision.rejected_creators || [];
  const whyBtn = el("btn-why-not");
  if (rej.length) {
    whyBtn.textContent = `Why not ${displayName(rej[0])}?`;
    whyBtn.disabled = false;
  } else {
    whyBtn.textContent = "All selected";
    whyBtn.disabled = true;
  }

  renderPicks(data.decision.selected_creators || []);
  renderExcluded(data);
  renderTimeMachine(data);
  renderWave2(data);
  renderNotesAndRaw(data);
  setPlannerState("ok");
}

/* ---------- Modal ---------- */
function openCreatorModal(c, triggerEl) {
  if (!c) return;
  lastFocusedEl = triggerEl || document.activeElement;
  const dirEntry = directoryMap.get(c.creator_id) || {};
  const prov = c.provenance || {};
  const assessment = (currentPlan?.creator_assessments || []).find((a) => a.creator_id === c.creator_id) || {};
  const audit = assessment.audit || {};
  const modal = el("creator-modal");
  const name = displayName(c);

  el("creator-modal-title").textContent = name;
  el("creator-modal-sub").textContent = `${fmtPlatform(c.platform)} · ${fmtCompact(c.followers)} ${c.platform === "youtube_india" ? "subs" : "followers"} · Review: ${c.risk_level}`;

  const profileUrl = isAnonymizedEstimate(c) ? "" : safeHttpsUrl(dirEntry.profile_url || c.profile_url);
  el("creator-modal-body").innerHTML = `
    <div class="pick-tags">${provTag(c)}${feeTag(c)}<span class="tag ${badgeToneClass(c.tension_badge?.tone)}">${escapeHtml(shortBadge(c.tension_badge?.label))}</span></div>
    <div class="meta-grid">
      <div class="meta-cell"><div class="pick-stat-k">Audience</div><div style="font-size:0.88rem;margin-top:4px;">${fmtNum(c.followers)} ${c.platform === "youtube_india" ? "subscribers" : "followers"}</div></div>
      <div class="meta-cell"><div class="pick-stat-k">Last Checked</div><div style="font-size:0.88rem;margin-top:4px;">${escapeHtml(prov.observation_timestamp ? fmtDate(prov.observation_timestamp) : "Sample profile")}</div></div>
      <div class="meta-cell"><div class="pick-stat-k">Planning Fee Range</div><div style="font-size:0.88rem;margin-top:4px;">${fmtINR(c.estimated_fee_inr)} (${fmtINR(c.fee_min_inr)} to ${fmtINR(c.fee_max_inr)})</div><div style="font-size:0.74rem;color:var(--ink-muted);margin-top:2px;">Anonymized planning estimate; confirm real creator quotes before booking.</div></div>
      <div class="meta-cell"><div class="pick-stat-k">Projected Outcome</div><div style="font-size:0.88rem;margin-top:4px;">${fmtNum(c.predicted_likes)} likes${c.platform === "youtube_india" ? ` · ${fmtCompact(c.predicted_views)} views` : ` · ${fmtNum(c.predicted_comments)} comments`}</div></div>
    </div>
    <div class="notice-banner"><strong>Why SpendWise picked this slot:</strong> ${escapeHtml(scrubNamedCreators(c.reason_picked || c.one_line_reason || "Strong risk-adjusted value for your budget."))}</div>
    ${(audit.evidence || []).length ? `<div style="font-size:0.84rem;color:var(--ink-muted);"><strong>Quality check:</strong> ${escapeHtml(scrubNamedCreators(audit.evidence.join(" ")))}</div>` : ""}
    ${
      profileUrl
        ? `<div><a class="btn btn-sm btn-primary" href="${escapeHtml(profileUrl)}" target="_blank" rel="noopener noreferrer">Open Channel Profile</a> <a class="btn btn-sm" href="/methodology.html?tab=pool">View 5 Recent Videos</a></div>`
        : isAnonymizedEstimate(c)
        ? `<div style="font-size:0.82rem;color:var(--ink-muted);">Real creator identity is hidden beside estimated planning budgets. Visit <a href="/methodology.html?tab=pool">Methodology &amp; Data</a> to inspect public profiles separately (labeled Quote required).</div>`
        : `<div style="font-size:0.82rem;color:var(--ink-muted);">Sample Instagram profile used for planning demonstrations.</div>`
    }
  `;

  modal.classList.remove("hidden");
  el("creator-modal-close").focus();
}

function closeCreatorModal() {
  const modal = el("creator-modal");
  if (modal.classList.contains("hidden")) return;
  modal.classList.add("hidden");
  if (lastFocusedEl && typeof lastFocusedEl.focus === "function") lastFocusedEl.focus();
}

el("creator-modal-close").addEventListener("click", closeCreatorModal);
el("creator-modal").addEventListener("click", (e) => {
  if (e.target === el("creator-modal")) closeCreatorModal();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeCreatorModal();
});

/* ---------- ARIA Tabs ---------- */
const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
const activateTab = (tab) => {
  tabs.forEach((t) => {
    const selected = t === tab;
    t.setAttribute("aria-selected", String(selected));
    const panel = el(t.getAttribute("aria-controls"));
    if (panel) panel.classList.toggle("hidden", !selected);
  });
};
tabs.forEach((t, idx) => {
  t.addEventListener("click", () => activateTab(t));
  t.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") {
      e.preventDefault();
      const next = tabs[(idx + 1) % tabs.length];
      activateTab(next);
      next.focus();
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
      activateTab(prev);
      prev.focus();
    }
  });
});

/* ---------- Plan Runner ---------- */
async function runPlan(pushback = null, wave2Likes = null, { toastMsg = "" } = {}) {
  if (!brief.platforms.length) {
    showWizard(3);
    setFieldError(el("ob-plat-error"), "ob-plat-err", "Select at least one platform to continue.");
    showToast("Select at least one platform first.", "warn");
    return;
  }

  let overrides = null;
  try {
    overrides = parseOverrideJson();
    setFieldError(el("override-json"), "override-json-err", "");
    el("override-feedback").textContent = "";
  } catch (err) {
    setFieldError(el("override-json"), "override-json-err", err.message);
    el("override-feedback").textContent = err.message;
    activateTab(el("tab-debug"));
    showToast("Check your custom creator JSON.", "error");
    return;
  }

  saveBrief();
  showResultsShell();

  const genBtn = el("ob-generate-btn");
  genBtn.disabled = true;
  genBtn.classList.add("is-busy");
  setPlannerState("loading");

  try {
    const hadPlan = Boolean(currentPlan);
    const data = await api.goalPlan({
      goal_text: buildGoalText(),
      pushback_text: pushback,
      price_preset: brief.pricePreset,
      wave2_observed_likes: wave2Likes,
      previous_plan: pushback ? currentPlan : null,
      override_creators: overrides,
      model_version: brief.modelVersion,
    });
    renderAll(data);
    if (toastMsg) showToast(toastMsg, "ok");
    else if (pushback && hadPlan) showToast("Plan updated with your adjustment.", "ok");
    else if (wave2Likes !== null) showToast("Wave-2 check updated.", "ok");
  } catch (err) {
    setPlannerState("error", "Could not generate plan", err.message);
    showToast("Could not build plan. Check server connection.", "error");
  } finally {
    genBtn.disabled = false;
    genBtn.classList.remove("is-busy");
  }
}

/* ---------- Wire Onboarding Controls ---------- */
renderWizardOptions();

el("ob-name").addEventListener("input", (e) => {
  brief.name = e.target.value;
});
el("ob-audience-custom").addEventListener("input", (e) => {
  brief.audienceCustom = e.target.value;
  syncWizardUI();
});
el("ob-objectives").querySelectorAll("[data-obj]").forEach((btn) => {
  btn.addEventListener("click", () => {
    brief.objective = btn.getAttribute("data-obj");
    syncWizardUI();
  });
});
el("ob-platforms").querySelectorAll("[data-plat]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const p = btn.getAttribute("data-plat");
    if (brief.platforms.includes(p)) {
      brief.platforms = brief.platforms.filter((x) => x !== p);
    } else {
      brief.platforms = [...brief.platforms, p];
    }
    setFieldError(el("ob-plat-error"), "ob-plat-err", brief.platforms.length ? "" : "Choose at least one platform.");
    syncWizardUI();
  });
});
el("ob-budget-slider").addEventListener("input", (e) => {
  brief.budget = Number(e.target.value);
  syncWizardUI();
});
el("ob-budget-number").addEventListener("input", (e) => {
  const val = Number(e.target.value);
  if (val > 0) {
    brief.budget = val;
    el("ob-budget-readout").textContent = fmtINR(brief.budget);
    el("ob-budget-slider").value = String(Math.min(5000000, Math.max(100000, brief.budget)));
    el("ob-budget-presets").querySelectorAll("[data-budget]").forEach((b) => {
      b.setAttribute("aria-pressed", String(Number(b.getAttribute("data-budget")) === brief.budget));
    });
    const resInr = Math.round((brief.budget * brief.reservePct) / 100);
    el("ob-reserve-readout").textContent =
      brief.reservePct > 0
        ? `Hold at least ${fmtINR(resInr)} for Wave-2 follow-ups`
        : "No minimum reserve floor (optimizer balances spend naturally)";
  }
});
el("ob-budget-presets").querySelectorAll("[data-budget]").forEach((btn) => {
  btn.addEventListener("click", () => {
    brief.budget = Number(btn.getAttribute("data-budget"));
    syncWizardUI();
  });
});
el("ob-reserve-slider").addEventListener("input", (e) => {
  brief.reservePct = Number(e.target.value);
  syncWizardUI();
});
el("ob-risk").querySelectorAll("[data-risk]").forEach((btn) => {
  btn.addEventListener("click", () => {
    brief.riskMode = btn.getAttribute("data-risk");
    syncWizardUI();
  });
});
el("ob-model-version").addEventListener("change", (e) => {
  brief.modelVersion = e.target.value;
  syncWizardUI();
});
el("ob-price-preset").addEventListener("change", (e) => {
  brief.pricePreset = e.target.value;
  syncWizardUI();
});

document.querySelectorAll("[data-step-go]").forEach((tab) => {
  tab.addEventListener("click", () => {
    const target = Number(tab.getAttribute("data-step-go"));
    if (target > 3 && !brief.platforms.length) {
      setFieldError(el("ob-plat-error"), "ob-plat-err", "Choose at least one platform before continuing.");
      goToStep(3);
      return;
    }
    goToStep(target);
  });
});
el("ob-back-btn").addEventListener("click", () => goToStep(step - 1));
el("ob-next-btn").addEventListener("click", () => {
  if (step === 3 && !brief.platforms.length) {
    setFieldError(el("ob-plat-error"), "ob-plat-err", "Choose at least one platform before continuing.");
    showToast("Select Instagram, YouTube India, or both.", "warn");
    return;
  }
  goToStep(step + 1);
});
el("ob-generate-btn").addEventListener("click", () => {
  runPlan(buildGuardrailPushback(), null, { toastMsg: "Campaign plan ready." });
});

el("btn-load-example").addEventListener("click", () => {
  brief = { ...DEFAULT_BRIEF, name: "College Skincare Launch", platforms: ["instagram", "youtube_india"] };
  syncWizardUI();
  runPlan(null, null, { toastMsg: "Loaded example skincare campaign." });
});
el("btn-new-campaign").addEventListener("click", () => {
  brief = { ...DEFAULT_BRIEF, platforms: [...DEFAULT_BRIEF.platforms] };
  currentPlan = null;
  try {
    localStorage.removeItem(BRIEF_STORAGE_KEY);
  } catch {
    // ignore
  }
  setPlannerState("ok");
  el("planner-results").classList.add("hidden");
  showWizard(1);
});
el("btn-edit-brief").addEventListener("click", () => {
  el("planner-results").classList.add("hidden");
  showWizard(1);
});

el("btn-export-plan").addEventListener("click", () => {
  if (!currentPlan?.decision?.selected_creators?.length) {
    showToast("Generate a campaign plan first.", "info");
    return;
  }
  const rows = currentPlan.decision.selected_creators.map((c) => [
    displayName(c),
    fmtPlatform(c.platform),
    c.followers || 0,
    c.allocated_budget || 0,
    c.fee_min_inr || 0,
    c.fee_max_inr || 0,
    c.predicted_likes || 0,
    c.predicted_views || "",
    c.risk_level || "",
    c.provenance?.is_verified_public ? "Verified Public Profile" : "Sample Profile",
  ]);
  downloadCsv(
    "SpendWise_Campaign_Plan.csv",
    ["Creator", "Platform", "Audience", "Planned Spend INR", "Fee Min INR", "Fee Max INR", "Projected Likes", "Projected Views", "Risk Check", "Profile Type"],
    rows
  );
  showToast(`Exported ${rows.length} selected creators to CSV.`, "ok");
});

el("btn-copy-plan").addEventListener("click", async () => {
  if (!currentPlan?.decision) {
    showToast("Generate a campaign plan first.", "info");
    return;
  }
  const d = currentPlan.decision;
  const text = [
    `SpendWise Campaign Plan: ${brief.name || `${categoryLabel(brief.category)} Campaign`}`,
    `Budget: ${fmtINR(d.total_budget)} | Planned Spend: ${fmtINR(d.allocated_budget)} | Wave-2 Reserve: ${fmtINR(d.remaining_budget)}`,
    `Selected Creators (${d.selected_creators.length}):`,
    ...d.selected_creators.map((c) => `- ${displayName(c)} (${fmtPlatform(c.platform)}): est. ${fmtINR(c.allocated_budget)}, proj. ${fmtNum(c.predicted_likes)} likes`),
    `Note: Fees are planning estimates, not confirmed quotes.`,
  ].join("\n");
  try {
    await navigator.clipboard.writeText(text);
    showToast("Copied campaign summary to clipboard.", "ok");
  } catch {
    showToast("Clipboard unavailable. Use Export CSV instead.", "warn");
  }
});

window.addEventListener(WORKSPACE_EVENT, (e) => {
  if (e.detail?.kind === "shortlist" && currentPlan?.decision?.selected_creators) {
    renderPicks(currentPlan.decision.selected_creators);
  }
});

/* ---------- Wire Structured Refinement Bar ---------- */
el("btn-cut-budget").addEventListener("click", () => {
  const active = currentPlan ? currentPlan.decision.total_budget : brief.budget;
  const target = computeCutBudget(active);
  brief.budget = target;
  runPlan(`Cut to ${fmtINR(target)}`, null, { toastMsg: `Budget adjusted to ${fmtINR(target)}.` });
});
el("btn-safe-only").addEventListener("click", () => {
  brief.riskMode = brief.riskMode === "low_only" ? "balanced" : "low_only";
  runPlan(buildGuardrailPushback(), null, {
    toastMsg: brief.riskMode === "low_only" ? "Filtered to low-risk creators only." : "Restored balanced risk screening.",
  });
});
el("btn-reserve-30").addEventListener("click", () => {
  brief.reservePct = brief.reservePct >= 30 ? 0 : 30;
  runPlan(buildGuardrailPushback(), null, {
    toastMsg: brief.reservePct >= 30 ? "Holding at least 30% in reserve." : "Removed minimum reserve floor.",
  });
});
el("btn-why-not").addEventListener("click", () => {
  const rej = currentPlan?.decision?.rejected_creators || [];
  if (rej.length) runPlan(`Why not ${rej[0].creator_id}?`, null);
});
el("quick-preset-select").addEventListener("change", (e) => {
  brief.pricePreset = e.target.value;
  runPlan(buildGuardrailPushback(), null, { toastMsg: "Updated rate assumption." });
});
el("pushback-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const input = el("pushback-input");
  const val = input.value.trim();
  if (!val) {
    setFieldError(input, "pushback-input-err", "Type an adjustment first, such as 'Cut to ₹6 lakh'.");
    input.focus();
    return;
  }
  setFieldError(input, "pushback-input-err", "");
  input.value = "";
  runPlan(val, null);
});

el("toggle-show-all-btn").addEventListener("click", () => {
  showAllCards = !showAllCards;
  if (currentPlan) renderPicks(currentPlan.decision.selected_creators || []);
});
el("wave2-check-btn").addEventListener("click", () => {
  const input = el("wave2-input");
  const v = input.value.trim();
  if (v === "" || Number(v) < 0 || Number.isNaN(Number(v))) {
    setFieldError(input, "wave2-input-err", "Enter your observed Wave-1 likes (0 or higher).");
    input.focus();
    return;
  }
  setFieldError(input, "wave2-input-err", "");
  runPlan(buildGuardrailPushback(), Number(v));
});
document.querySelectorAll("[data-w2]").forEach((btnEl) => {
  btnEl.addEventListener("click", () => {
    if (!currentPlan) return;
    const jr = currentPlan.decision.expected_campaign_performance.joint_uncertainty_range;
    const kind = btnEl.getAttribute("data-w2");
    const val =
      kind === "low"
        ? Math.max(0, Math.round(jr.likes_lower * 0.7))
        : kind === "high"
        ? Math.round(jr.likes_upper * 1.25)
        : Math.round((jr.likes_lower + jr.likes_upper) / 2);
    el("wave2-input").value = String(val);
    runPlan(buildGuardrailPushback(), val);
  });
});
el("btn-load-pool").addEventListener("click", async () => {
  const btn = el("btn-load-pool");
  btn.disabled = true;
  btn.textContent = "Loading...";
  try {
    const data = await api.samplePool(brief.pricePreset);
    el("override-json").value = JSON.stringify(data.creators, null, 2);
    el("override-feedback").textContent = "";
    setFieldError(el("override-json"), "override-json-err", "");
    showToast(`Loaded ${data.creators.length} sample Instagram profiles.`, "ok");
  } catch (err) {
    el("override-feedback").textContent = err.message;
    showToast("Could not load sample profiles.", "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Load Sample Instagram List";
  }
});
el("btn-clear-override").addEventListener("click", () => {
  el("override-json").value = "";
  el("override-feedback").textContent = "";
  setFieldError(el("override-json"), "override-json-err", "");
  showToast("Reset to default SpendWise catalog.", "info");
  runPlan(buildGuardrailPushback(), null);
});

/* ---------- Boot Planner ---------- */
api
  .creatorsDirectory()
  .then((dir) => {
    for (const c of dir.youtube_india_creators || []) {
      directoryMap.set(c.creator_id, c);
    }
  })
  .catch(() => {})
  .finally(() => {
    if (hasSavedBrief()) {
      runPlan(buildGuardrailPushback(), null);
    } else {
      showWizard(1);
    }
  });
