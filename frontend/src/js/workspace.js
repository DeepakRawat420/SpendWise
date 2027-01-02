/*
 * SpendWise Shared Workspace State
 * Lightweight localStorage persistence for:
 * - Shortlisted creators across Planner, Directory, and Shortlist Drawer
 * - Pinned trend topics & Trends -> Planner brief handoff
 * - Pre-booking checklist state
 * - Safe client-side CSV export
 */

const SHORTLIST_KEY = "spendwise-shortlist-v1";
const BRIEF_KEY = "spendwise-campaign-brief-v1";
const PINNED_TRENDS_KEY = "spendwise-pinned-trends-v1";
const CHECKLIST_KEY = "spendwise-booking-checklist-v1";
const DIR_VIEW_KEY = "spendwise-dir-view-v1";

export const WORKSPACE_EVENT = "sw-workspace-change";

function readJson(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

function writeJson(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Storage unavailable
  }
}

function emitChange(kind) {
  window.dispatchEvent(new CustomEvent(WORKSPACE_EVENT, { detail: { kind } }));
}

/* ---------- Shortlisted Creators ---------- */
export function getShortlist() {
  const list = readJson(SHORTLIST_KEY, []);
  return Array.isArray(list) ? list : [];
}

export function isShortlisted(creatorId) {
  return getShortlist().some((c) => c.creator_id === creatorId);
}

export function toggleShortlist(creator) {
  if (!creator || !creator.creator_id) return false;
  const list = getShortlist();
  const idx = list.findIndex((c) => c.creator_id === creator.creator_id);
  let added = false;
  if (idx >= 0) {
    list.splice(idx, 1);
  } else {
    const isVerifiedPublic = Boolean(creator.provenance?.is_verified_public ?? creator.is_verified_public);
    const isVerifiedQuote = Boolean(creator.is_verified_quote);
    const hideFee = isVerifiedPublic && !isVerifiedQuote && !creator.is_anonymized_slot;
    list.push({
      creator_id: creator.creator_id,
      creator_name: creator.creator_name || creator.creator_id,
      verified_handle: hideFee ? creator.verified_handle || "" : "",
      platform: creator.platform || "instagram",
      category: creator.category || "General",
      followers: Number(creator.followers || 0),
      estimated_fee_inr: hideFee ? null : Number(creator.estimated_fee_inr || creator.allocated_budget || 0),
      fee_min_inr: hideFee ? null : Number(creator.fee_min_inr || 0),
      fee_max_inr: hideFee ? null : Number(creator.fee_max_inr || 0),
      is_verified_public: isVerifiedPublic,
      is_verified_quote: isVerifiedQuote,
      is_anonymized_slot: Boolean(creator.is_anonymized_slot),
      profile_url: hideFee ? creator.profile_url || "" : "",
    });
    added = true;
  }
  writeJson(SHORTLIST_KEY, list);
  emitChange("shortlist");
  return added;
}

export function removeFromShortlist(creatorId) {
  const next = getShortlist().filter((c) => c.creator_id !== creatorId);
  writeJson(SHORTLIST_KEY, next);
  emitChange("shortlist");
}

export function clearShortlist() {
  writeJson(SHORTLIST_KEY, []);
  emitChange("shortlist");
}

/* ---------- Active Campaign Brief ---------- */
export function getActiveBrief() {
  const b = readJson(BRIEF_KEY, null);
  return b && typeof b === "object" ? b : null;
}

export function patchActiveBrief(patch) {
  const existing = getActiveBrief() || {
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
  const next = { ...existing, ...patch };
  writeJson(BRIEF_KEY, next);
  emitChange("brief");
  return next;
}

export function clearActiveBrief() {
  try {
    localStorage.removeItem(BRIEF_KEY);
  } catch {
    // ignore
  }
  emitChange("brief");
}

/* ---------- Pinned Trend Topics ---------- */
export function getPinnedTrends() {
  const list = readJson(PINNED_TRENDS_KEY, []);
  return Array.isArray(list) ? list : [];
}

export function togglePinnedTrend(topic) {
  const clean = String(topic || "").trim();
  if (!clean) return false;
  const list = getPinnedTrends();
  const key = clean.toLowerCase();
  const idx = list.findIndex((t) => t.toLowerCase() === key);
  let added = false;
  if (idx >= 0) {
    list.splice(idx, 1);
  } else {
    list.unshift(clean);
    added = true;
  }
  writeJson(PINNED_TRENDS_KEY, list.slice(0, 10));
  emitChange("trends");
  return added;
}

/* ---------- Directory View Preference ---------- */
export function getDirectoryView() {
  const v = readJson(DIR_VIEW_KEY, "table");
  return v === "cards" ? "cards" : "table";
}

export function setDirectoryView(view) {
  writeJson(DIR_VIEW_KEY, view === "cards" ? "cards" : "table");
}

/* ---------- Pre-Booking Checklist ---------- */
export function getChecklistState() {
  const state = readJson(CHECKLIST_KEY, {});
  return state && typeof state === "object" ? state : {};
}

export function setChecklistItem(id, checked) {
  const state = getChecklistState();
  state[id] = Boolean(checked);
  writeJson(CHECKLIST_KEY, state);
  emitChange("checklist");
}

/* ---------- Safe CSV Export ---------- */
function csvCell(val) {
  const s = String(val ?? "");
  // Prevent formula injection when opened in spreadsheets
  const safe = /^[=+\-@\t\r]/.test(s) ? `'${s}` : s;
  return `"${safe.replace(/"/g, '""')}"`;
}

export function downloadCsv(filename, headers, rows) {
  const lines = [
    headers.map(csvCell).join(","),
    ...rows.map((row) => row.map(csvCell).join(",")),
  ];
  const blob = new Blob(["\uFEFF" + lines.join("\r\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
