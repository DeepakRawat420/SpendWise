/*
 * SpendWise Shared UI States
 * Skeleton loaders, editorial empty/error states, inline field feedback,
 * non-blocking toast stack, and offline network watcher.
 */

import { escapeHtml } from "./format.js";

const ICONS = {
  search: `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5"/></svg>`,
  scale: `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M12 4v16M6 8h12M7.5 8l-2.5 6.5h5L7.5 8ZM16.5 8l-2.5 6.5h5L16.5 8Z"/></svg>`,
  trend: `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M3 17l5.5-5.5 4 3.5L21 7M16.5 7H21v4.5"/></svg>`,
  alert: `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M12 3.5l9.5 16.5h-19L12 3.5Z"/><path d="M12 9.5v4.5M12 17h.01"/></svg>`,
  inbox: `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><rect x="3" y="4" width="18" height="16"/><path d="M3 13h5l1.5 2.5h5L16 13h5"/></svg>`,
};

export function renderEmptyState({
  icon = "inbox",
  title = "Nothing to show yet",
  message = "",
  actionId = "",
  actionLabel = "",
  secondaryHtml = "",
} = {}) {
  return `
    <div class="state-panel" role="status">
      <div class="state-icon-box" aria-hidden="true">${ICONS[icon] || ICONS.inbox}</div>
      <h3>${escapeHtml(title)}</h3>
      ${message ? `<p>${escapeHtml(message)}</p>` : ""}
      ${
        actionId && actionLabel
          ? `<div class="state-actions">
              <button type="button" class="btn btn-sm btn-primary" id="${escapeHtml(actionId)}">${escapeHtml(actionLabel)}</button>
              ${secondaryHtml}
            </div>`
          : secondaryHtml
          ? `<div class="state-actions">${secondaryHtml}</div>`
          : ""
      }
    </div>
  `;
}

export function renderErrorState({
  title = "Something went wrong",
  message = "We could not load this data right now. Check your connection and try again.",
  retryId = "state-retry-btn",
  retryLabel = "Try Again",
  hint = "",
} = {}) {
  return `
    <div class="state-panel error" role="alert">
      <div class="state-icon-box" aria-hidden="true">${ICONS.alert}</div>
      <h3>${escapeHtml(title)}</h3>
      <p>${escapeHtml(message)}</p>
      ${hint ? `<p style="font-size:0.8rem;opacity:0.85;">${escapeHtml(hint)}</p>` : ""}
      <div class="state-actions">
        <button type="button" class="btn btn-sm" id="${escapeHtml(retryId)}">${escapeHtml(retryLabel)}</button>
      </div>
    </div>
  `;
}

export function skeletonPlannerHtml() {
  const card = `
    <div class="skeleton-card">
      <div style="display:flex;align-items:center;gap:10px;">
        <div class="skeleton" style="width:40px;height:40px;flex-shrink:0;"></div>
        <div style="flex:1;display:flex;flex-direction:column;gap:6px;">
          <div class="skeleton" style="height:14px;width:62%;"></div>
          <div class="skeleton" style="height:10px;width:44%;"></div>
        </div>
      </div>
      <div style="display:flex;gap:6px;">
        <div class="skeleton" style="height:22px;width:88px;"></div>
        <div class="skeleton" style="height:22px;width:82px;"></div>
      </div>
      <div class="skeleton" style="height:56px;width:100%;"></div>
      <div class="skeleton" style="height:8px;width:100%;"></div>
      <div class="skeleton" style="height:12px;width:84%;"></div>
      <div class="skeleton" style="height:12px;width:70%;"></div>
    </div>
  `;
  return `
    <div role="status" aria-live="polite" aria-label="Loading campaign plan" style="display:flex;flex-direction:column;gap:24px;">
      <span class="sr-only">Generating your campaign plan...</span>
      <div class="bracket-frame" style="display:flex;flex-direction:column;gap:12px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;">
          <div class="skeleton" style="height:12px;width:140px;"></div>
          <div class="skeleton" style="height:22px;width:120px;"></div>
        </div>
        <div class="skeleton" style="height:14px;width:96%;"></div>
        <div class="skeleton" style="height:14px;width:88%;"></div>
        <div class="skeleton" style="height:14px;width:54%;"></div>
      </div>
      <div class="budget-panel">
        <div class="summary-numbers">
          ${[1, 2, 3, 4]
            .map(
              () => `
            <div class="summary-stat" style="display:flex;flex-direction:column;gap:8px;">
              <div class="skeleton" style="height:10px;width:72%;"></div>
              <div class="skeleton" style="height:28px;width:80%;"></div>
              <div class="skeleton" style="height:10px;width:58%;"></div>
            </div>`
            )
            .join("")}
        </div>
        <div class="skeleton" style="height:18px;width:100%;"></div>
      </div>
      <div class="picks-grid">${card.repeat(6)}</div>
    </div>
  `;
}

export function skeletonTableHtml({ rows = 7, cols = 6, label = "Loading table" } = {}) {
  return `
    <div class="table-wrap" role="status" aria-live="polite" aria-label="${escapeHtml(label)}">
      <span class="sr-only">${escapeHtml(label)}...</span>
      <table class="data-table">
        <thead>
          <tr>
            ${Array.from({ length: cols }, () => `<th><div class="skeleton" style="height:10px;width:72%;"></div></th>`).join("")}
          </tr>
        </thead>
        <tbody>
          ${Array.from(
            { length: rows },
            () => `
            <tr>
              ${Array.from(
                { length: cols },
                (_, i) => `<td><div class="skeleton" style="height:14px;width:${i === 0 ? "82%" : i === cols - 1 ? "46%" : "68%"};"></div></td>`
              ).join("")}
            </tr>`
          ).join("")}
        </tbody>
      </table>
    </div>
  `;
}

export function skeletonBarsHtml({ bars = 5, label = "Loading chart" } = {}) {
  return `
    <div class="chart-card" role="status" aria-live="polite" aria-label="${escapeHtml(label)}">
      <span class="sr-only">${escapeHtml(label)}...</span>
      <div style="display:flex;flex-direction:column;gap:8px;">
        <div class="skeleton" style="height:22px;width:62%;"></div>
        <div class="skeleton" style="height:12px;width:44%;"></div>
      </div>
      <div class="hbar-list">
        ${[78, 56, 66, 38, 48]
          .slice(0, bars)
          .map(
            (w) => `
          <div class="hbar-item">
            <div class="hbar-top">
              <div class="skeleton" style="height:12px;width:36%;"></div>
              <div class="skeleton" style="height:12px;width:18%;"></div>
            </div>
            <div class="skeleton" style="height:14px;width:${w}%;"></div>
          </div>`
          )
          .join("")}
      </div>
    </div>
  `;
}

export function skeletonMetricsHtml({ count = 4, label = "Loading summary" } = {}) {
  return `
    <div class="summary-numbers" role="status" aria-live="polite" aria-label="${escapeHtml(label)}">
      <span class="sr-only">${escapeHtml(label)}...</span>
      ${Array.from(
        { length: count },
        () => `
        <div class="summary-stat" style="display:flex;flex-direction:column;gap:8px;">
          <div class="skeleton" style="height:10px;width:68%;"></div>
          <div class="skeleton" style="height:30px;width:54%;"></div>
          <div class="skeleton" style="height:10px;width:76%;"></div>
        </div>`
      ).join("")}
    </div>
  `;
}

export function skeletonLiveRowsHtml(count = 4) {
  return Array.from(
    { length: count },
    () => `
    <div class="live-row" aria-hidden="true">
      <div style="display:flex;flex-direction:column;gap:6px;">
        <div class="skeleton on-cobalt" style="height:14px;width:66%;"></div>
        <div class="skeleton on-cobalt" style="height:10px;width:44%;"></div>
      </div>
      <div style="display:flex;flex-direction:column;align-items:flex-end;gap:6px;">
        <div class="skeleton on-cobalt" style="height:13px;width:62px;"></div>
        <div class="skeleton on-cobalt" style="height:10px;width:52px;"></div>
      </div>
    </div>`
  ).join("");
}

/* ---------- Toast Notifications ---------- */
let toastStack = null;
function ensureToastStack() {
  if (toastStack) return toastStack;
  toastStack = document.createElement("div");
  toastStack.className = "sw-toast-stack";
  toastStack.setAttribute("aria-live", "polite");
  toastStack.setAttribute("aria-atomic", "false");
  document.body.appendChild(toastStack);
  return toastStack;
}

export function showToast(message, tone = "info", durationMs = 3400) {
  const stack = ensureToastStack();
  const toast = document.createElement("div");
  toast.className = `sw-toast sw-toast-${tone}`;
  toast.setAttribute("role", tone === "error" ? "alert" : "status");
  toast.innerHTML = `
    <span class="sw-toast-text">${escapeHtml(message)}</span>
    <button type="button" class="sw-toast-close" aria-label="Dismiss notification">Close</button>
  `;
  const dismiss = () => {
    toast.classList.add("is-leaving");
    window.setTimeout(() => toast.remove(), 220);
  };
  toast.querySelector(".sw-toast-close").addEventListener("click", dismiss);
  stack.appendChild(toast);
  if (durationMs > 0) {
    window.setTimeout(dismiss, durationMs);
  }
}

/* ---------- Inline Field Validation ---------- */
export function setFieldError(inputEl, errorElId, message) {
  if (!inputEl) return;
  let errEl = document.getElementById(errorElId);
  if (!message) {
    inputEl.removeAttribute("aria-invalid");
    inputEl.removeAttribute("aria-describedby");
    if (errEl) errEl.remove();
    return;
  }
  if (!errEl) {
    errEl = document.createElement("div");
    errEl.id = errorElId;
    errEl.className = "field-error";
    errEl.setAttribute("role", "alert");
    inputEl.insertAdjacentElement("afterend", errEl);
  }
  errEl.textContent = message;
  inputEl.setAttribute("aria-invalid", "true");
  inputEl.setAttribute("aria-describedby", errorElId);
}

/* ---------- Network / Offline Banner ---------- */
let netInitialized = false;
export function initNetworkWatcher() {
  if (netInitialized) return;
  netInitialized = true;

  let banner = null;
  const sync = () => {
    const offline = navigator.onLine === false;
    if (offline) {
      if (!banner) {
        banner = document.createElement("div");
        banner.className = "offline-banner";
        banner.setAttribute("role", "alert");
        banner.textContent = "You appear to be offline. Live forecasts and creator updates will resume once you reconnect.";
        document.body.prepend(banner);
      }
    } else if (banner) {
      banner.remove();
      banner = null;
      showToast("Back online.", "ok", 2600);
    }
  };
  window.addEventListener("online", sync);
  window.addEventListener("offline", sync);
  sync();
}
