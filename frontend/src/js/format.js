/* Formatting & escaping helpers (Indian lakh/crore grouping, XSS-safe templates). */

export function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function fmtINR(val) {
  const num = Math.round(Number(val || 0));
  return `₹${num.toLocaleString("en-IN")}`;
}

export function fmtNum(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "N/A";
  return Math.round(Number(val)).toLocaleString("en-IN");
}

export function fmtCompact(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "N/A";
  const n = Number(val);
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2).replace(/\.00$/, "")}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1).replace(/\.0$/, "")}K`;
  return String(Math.round(n));
}

export function fmtBudgetShort(amount) {
  const n = Number(amount || 0);
  if (n >= 100_000) {
    const l = n / 100_000;
    return `₹${Number.isInteger(l) ? l : l.toFixed(1)}L`;
  }
  if (n >= 1_000) return `₹${Math.round(n / 1_000)}k`;
  return fmtINR(n);
}

export function fmtDate(isoStr) {
  if (!isoStr) return "Unavailable";
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return String(isoStr);
  return d.toLocaleDateString("en-IN", { day: "2-digit", month: "short", year: "numeric" });
}

export function fmtPlatform(plat) {
  const p = String(plat || "").toLowerCase();
  if (p === "youtube_india" || p === "youtube") return "YouTube India";
  if (p === "instagram") return "Instagram";
  return plat || "Unknown";
}

export function initialsOf(label) {
  const clean = String(label || "SW").replace(/^[@#]/, "").replace(/^yt_/, "").trim();
  const parts = clean.split(/[\s._-]+/).filter(Boolean);
  if (parts.length >= 2) return (parts[0][0] + parts[1][0]).toUpperCase();
  return clean.slice(0, 2).toUpperCase() || "SW";
}

export function safeHttpsUrl(url) {
  const s = String(url || "").trim();
  return s.startsWith("https://") || s.startsWith("http://") ? s : null;
}
