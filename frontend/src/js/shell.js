/* Shared SaaS App Shell: Sidebar + Topbar + Command Palette (Ctrl+K) + Shortlist Drawer. */

import { applyTheme, getPreferredTheme, toggleTheme } from "./theme.js";
import { initTransitions } from "./transitions.js";
import { initNetworkWatcher, showToast } from "./ui.js";
import { initSmoothScroll } from "./scroll.js";
import { api } from "./api.js";
import { escapeHtml, fmtBudgetShort, fmtCompact, fmtINR, fmtPlatform } from "./format.js";
import {
  WORKSPACE_EVENT,
  clearShortlist,
  downloadCsv,
  getActiveBrief,
  getShortlist,
  removeFromShortlist,
} from "./workspace.js";

const NAV_GROUPS = [
  {
    label: "Workspace",
    items: [
      {
        href: "/planner.html",
        key: "planner",
        title: "Campaign Planner",
        icon: `<svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><rect x="2.5" y="2.5" width="13" height="13"/><path d="M2.5 7h13M7 7v8.5"/></svg>`,
      },
      {
        href: "/estimator.html",
        key: "estimator",
        title: "Deal Estimator",
        icon: `<svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M9 2.5v13M4 6.5h10M5.5 6.5L3.5 11h4l-2-4.5ZM12.5 6.5L10.5 11h4l-2-4.5Z"/></svg>`,
      },
      {
        href: "/trends.html",
        key: "trends",
        title: "Trend Signals",
        icon: `<svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M2.5 13l4.2-4.2 3 2.5L15.5 5M12 5h3.5v3.5"/></svg>`,
      },
    ],
  },
  {
    label: "Validation",
    items: [
      {
        href: "/benchmarks.html",
        key: "benchmarks",
        title: "Model Benchmarks",
        icon: `<svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M3 14.5V9M7.2 14.5V5.5M11.4 14.5V7.8M15.5 14.5V3.5"/></svg>`,
      },
      {
        href: "/methodology.html",
        key: "methodology",
        title: "Methodology & Data",
        showShortlistBadge: true,
        icon: `<svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M9 2.2l6 2.3v4.4c0 3.4-2.6 5.9-6 7-3.4-1.1-6-3.6-6-7V4.5L9 2.2Z"/><path d="M6.6 9.2l1.6 1.6 3.2-3.4"/></svg>`,
      },
    ],
  },
];

export const BRAND_GLYPH_SVG = `<svg class="brand-glyph" viewBox="0 0 28 28" fill="none" aria-hidden="true"><rect x="1.5" y="1.5" width="25" height="25" stroke="currentColor" stroke-width="1.5"/><path d="M14 5.5v17M7.5 10h13M9.5 10l-2 6h4l-2-6ZM18.5 10l-2 6h4l-2-6Z" stroke="currentColor" stroke-width="1.35"/></svg>`;

function exportShortlistCsv() {
  const list = getShortlist();
  if (!list.length) {
    showToast("Your shortlist is empty.", "info");
    return;
  }
  downloadCsv(
    "SpendWise_Shortlist.csv",
    ["Creator", "Handle", "Platform", "Category", "Audience", "Fee Status", "Planning Estimate INR", "Range Min INR", "Range Max INR", "Profile Type", "Profile URL"],
    list.map((c) => {
      const hasFee = !(c.is_verified_public && !c.is_verified_quote && !c.is_anonymized_slot) && c.estimated_fee_inr !== null;
      return [
        c.creator_name,
        c.verified_handle || "",
        fmtPlatform(c.platform),
        c.category,
        c.followers,
        hasFee ? (c.is_verified_quote ? "Confirmed Quote" : "Anonymized Estimate") : "Quote required",
        hasFee ? c.estimated_fee_inr : "",
        hasFee ? c.fee_min_inr : "",
        hasFee ? c.fee_max_inr : "",
        c.is_verified_public ? (c.is_anonymized_slot ? "Anonymized Verified Tier" : "Verified Public Profile") : "Sample Profile",
        c.profile_url || "",
      ];
    })
  );
  showToast(`Exported ${list.length} shortlisted creator${list.length === 1 ? "" : "s"}.`, "ok");
}

function mountShortlistDrawer() {
  const backdrop = document.createElement("div");
  backdrop.className = "drawer-backdrop hidden";
  backdrop.id = "shortlist-drawer";
  backdrop.setAttribute("role", "dialog");
  backdrop.setAttribute("aria-modal", "true");
  backdrop.setAttribute("aria-labelledby", "shortlist-drawer-title");
  backdrop.innerHTML = `
    <div class="drawer-sheet">
      <div class="drawer-head">
        <div>
          <h2 id="shortlist-drawer-title" style="font-family:var(--font-serif);font-size:1.75rem;font-weight:400;line-height:1.1;">Saved Shortlist</h2>
          <div class="pick-platform" id="shortlist-drawer-sub" style="margin-top:4px;">0 creators saved</div>
        </div>
        <button type="button" class="btn btn-sm" id="shortlist-close-btn" aria-label="Close shortlist drawer">Close</button>
      </div>
      <div class="drawer-body" id="shortlist-drawer-body"></div>
      <div class="drawer-foot" id="shortlist-drawer-foot"></div>
    </div>
  `;
  document.body.appendChild(backdrop);

  let lastFocus = null;
  const render = () => {
    const list = getShortlist();
    const brief = getActiveBrief();
    const body = backdrop.querySelector("#shortlist-drawer-body");
    const foot = backdrop.querySelector("#shortlist-drawer-foot");
    backdrop.querySelector("#shortlist-drawer-sub").textContent =
      `${list.length} creator${list.length === 1 ? "" : "s"} saved across your workspace`;

    if (!list.length) {
      body.innerHTML = `
        <div class="state-panel" style="padding:36px 20px;">
          <h3 style="font-size:1.3rem;">No creators saved yet</h3>
          <p style="font-size:0.84rem;">Click Save on any creator in the Planner or Directory to compare costs and export a shortlist.</p>
          <div class="state-actions">
            <a class="btn btn-sm btn-primary" href="/methodology.html?tab=pool">Open Reference Pool</a>
          </div>
        </div>`;
      foot.innerHTML = `<a class="btn btn-sm" href="/planner.html">Open Campaign Planner</a>`;
      return;
    }

    const pricedRows = list.filter(
      (c) => !(c.is_verified_public && !c.is_verified_quote && !c.is_anonymized_slot) && Number(c.estimated_fee_inr || 0) > 0
    );
    const unquotedCount = list.length - pricedRows.length;
    const sumMid = pricedRows.reduce((acc, c) => acc + Number(c.estimated_fee_inr || 0), 0);
    const sumMin = pricedRows.reduce((acc, c) => acc + Number(c.fee_min_inr || 0), 0);
    const sumMax = pricedRows.reduce((acc, c) => acc + Number(c.fee_max_inr || 0), 0);
    const budget = Number(brief?.budget || 0);
    const over = budget > 0 && sumMid > budget;

    body.innerHTML = list
      .map((c) => {
        const hasFee = !(c.is_verified_public && !c.is_verified_quote && !c.is_anonymized_slot) && c.estimated_fee_inr !== null;
        return `
        <div class="shortlist-row">
          <div class="shortlist-row-info">
            <span class="shortlist-row-name">${escapeHtml(c.creator_name)}</span>
            <span class="shortlist-row-meta">${escapeHtml(fmtPlatform(c.platform))} · ${fmtCompact(c.followers)} · ${hasFee ? `est. ${fmtINR(c.estimated_fee_inr)}` : "Quote required"}</span>
          </div>
          <button type="button" class="btn btn-sm btn-ghost" data-sl-remove="${escapeHtml(c.creator_id)}" aria-label="Remove ${escapeHtml(c.creator_name)}">Remove</button>
        </div>`;
      })
      .join("");

    body.querySelectorAll("[data-sl-remove]").forEach((btn) => {
      btn.addEventListener("click", () => {
        removeFromShortlist(btn.getAttribute("data-sl-remove"));
      });
    });

    foot.innerHTML = `
      <div style="display:flex;flex-direction:column;gap:4px;">
        <div style="display:flex;justify-content:space-between;font-size:0.86rem;">
          <span>Estimated Total (${pricedRows.length} priced)</span>
          <strong class="num-cell">${pricedRows.length ? fmtINR(sumMid) : "Quote required"}</strong>
        </div>
        ${
          pricedRows.length
            ? `<div style="display:flex;justify-content:space-between;font-size:0.76rem;color:var(--ink-muted);">
                <span>Range</span>
                <span class="num-cell">${fmtINR(sumMin)} to ${fmtINR(sumMax)}</span>
              </div>`
            : ""
        }
        ${unquotedCount > 0 ? `<div style="font-size:0.76rem;color:var(--ink-muted);">${unquotedCount} named public profile${unquotedCount === 1 ? "" : "s"} awaiting direct quotes.</div>` : ""}
        ${
          budget > 0 && pricedRows.length
            ? `<div style="font-size:0.76rem;color:${over ? "var(--risk-text)" : "var(--ink-muted)"};margin-top:2px;">
                ${over ? `Exceeds active brief budget (${fmtINR(budget)}) by ${fmtINR(sumMid - budget)}.` : `${fmtINR(budget - sumMid)} headroom under your ${fmtINR(budget)} brief budget.`}
              </div>`
            : ""
        }
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button type="button" class="btn btn-primary btn-sm" id="sl-export-btn" style="flex:1;">Export CSV</button>
        <a class="btn btn-sm" href="/planner.html">Planner</a>
        <button type="button" class="btn btn-sm btn-ghost" id="sl-clear-btn">Clear</button>
      </div>
    `;
    foot.querySelector("#sl-export-btn").addEventListener("click", exportShortlistCsv);
    foot.querySelector("#sl-clear-btn").addEventListener("click", () => {
      clearShortlist();
      showToast("Shortlist cleared.", "info");
    });
  };

  const open = (trigger) => {
    lastFocus = trigger || document.activeElement;
    render();
    backdrop.classList.remove("hidden");
    backdrop.querySelector("#shortlist-close-btn").focus();
  };

  const close = () => {
    if (backdrop.classList.contains("hidden")) return;
    backdrop.classList.add("hidden");
    if (lastFocus && typeof lastFocus.focus === "function") lastFocus.focus();
  };

  backdrop.querySelector("#shortlist-close-btn").addEventListener("click", close);
  backdrop.addEventListener("click", (e) => {
    if (e.target === backdrop) close();
  });
  window.addEventListener(WORKSPACE_EVENT, () => {
    if (!backdrop.classList.contains("hidden")) render();
  });

  return { open, close, isOpen: () => !backdrop.classList.contains("hidden") };
}

function mountCommandPalette(openShortlist) {
  const backdrop = document.createElement("div");
  backdrop.className = "cmd-backdrop hidden";
  backdrop.id = "sw-cmd-palette";
  backdrop.setAttribute("role", "dialog");
  backdrop.setAttribute("aria-modal", "true");
  backdrop.setAttribute("aria-label", "Quick command palette");
  backdrop.innerHTML = `
    <div class="cmd-dialog">
      <div class="cmd-input-wrap">
        <svg width="16" height="16" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><circle cx="8" cy="8" r="5.5"/><path d="M12.2 12.2L16 16"/></svg>
        <input id="cmd-search-input" class="cmd-input" type="search" placeholder="Jump to a page, action, or creator..." autocomplete="off" />
        <button type="button" class="btn btn-sm btn-ghost" id="cmd-close-btn">Esc</button>
      </div>
      <div class="cmd-list" id="cmd-results-list"></div>
    </div>
  `;
  document.body.appendChild(backdrop);

  let creatorsCache = null;
  let lastFocus = null;
  let activeIdx = 0;

  const baseActions = [
    { group: "Pages", label: "Campaign Planner", sub: "Setup & budget split", run: () => { window.location.href = "/planner.html"; } },
    { group: "Pages", label: "Deal Estimator", sub: "Check a single creator quote", run: () => { window.location.href = "/estimator.html"; } },
    { group: "Pages", label: "Trend Signals", sub: "Near-term demand", run: () => { window.location.href = "/trends.html"; } },
    { group: "Pages", label: "Model Benchmarks", sub: "Accuracy tests", run: () => { window.location.href = "/benchmarks.html"; } },
    { group: "Pages", label: "Methodology & Data", sub: "Rules, checklist & reference pool", run: () => { window.location.href = "/methodology.html"; } },
    { group: "Pages", label: "Reference Creator Pool", sub: "15 verified · 15 sample", run: () => { window.location.href = "/methodology.html?tab=pool"; } },
    { group: "Pages", label: "SpendWise Home", sub: "Landing page", run: () => { window.location.href = "/"; } },
    { group: "Actions", label: "Open Saved Shortlist", sub: "Review saved creators", run: () => { close(); openShortlist(); } },
    { group: "Actions", label: "Export Shortlist CSV", sub: "Download spreadsheet", run: () => { close(); exportShortlistCsv(); } },
    { group: "Actions", label: "Switch Light / Dark Theme", sub: "Toggle appearance", run: () => { toggleTheme(); close(); } },
  ];

  let visibleItems = [];
  const listEl = backdrop.querySelector("#cmd-results-list");
  const inputEl = backdrop.querySelector("#cmd-search-input");

  const render = () => {
    const q = inputEl.value.trim().toLowerCase();
    const matched = baseActions.filter((a) => !q || `${a.label} ${a.sub} ${a.group}`.toLowerCase().includes(q));
    const creatorItems = (creatorsCache || [])
      .filter((c) => q && `${c.creator_name || ""} ${c.verified_handle || ""} ${c.category || ""}`.toLowerCase().includes(q))
      .slice(0, 6)
      .map((c) => ({
        group: "Reference Pool",
        label: `${c.creator_name || c.creator_id}${c.verified_handle ? ` (${c.verified_handle})` : ""}`,
        sub: `${fmtPlatform(c.platform)} · ${c.provenance?.is_verified_public ? `${fmtCompact(c.followers)} subs` : "Sample profile"}`,
        run: () => { window.location.href = "/methodology.html?tab=pool"; },
      }));

    visibleItems = [...matched, ...creatorItems];
    activeIdx = 0;

    if (!visibleItems.length) {
      listEl.innerHTML = `<div style="padding:24px;text-align:center;color:var(--ink-muted);font-size:0.86rem;">No matching pages or creators.</div>`;
      return;
    }

    let prevGroup = "";
    listEl.innerHTML = visibleItems
      .map((item, idx) => {
        const hdr = item.group !== prevGroup ? `<div class="cmd-group-label">${escapeHtml(item.group)}</div>` : "";
        prevGroup = item.group;
        return `${hdr}<button type="button" class="cmd-item ${idx === activeIdx ? "is-active" : ""}" data-cmd-idx="${idx}"><span>${escapeHtml(item.label)}</span><span class="cmd-item-sub">${escapeHtml(item.sub)}</span></button>`;
      })
      .join("");

    listEl.querySelectorAll("[data-cmd-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const item = visibleItems[Number(btn.getAttribute("data-cmd-idx"))];
        if (item) item.run();
      });
    });
  };

  const open = (trigger) => {
    lastFocus = trigger || document.activeElement;
    inputEl.value = "";
    render();
    backdrop.classList.remove("hidden");
    inputEl.focus();
    if (!creatorsCache) {
      api
        .creatorsDirectory()
        .then((d) => {
          creatorsCache = [...(d.youtube_india_creators || []), ...(d.instagram_creators || [])];
          if (!backdrop.classList.contains("hidden")) render();
        })
        .catch(() => {
          creatorsCache = [];
        });
    }
  };

  const close = () => {
    if (backdrop.classList.contains("hidden")) return;
    backdrop.classList.add("hidden");
    if (lastFocus && typeof lastFocus.focus === "function") lastFocus.focus();
  };

  inputEl.addEventListener("input", render);
  inputEl.addEventListener("keydown", (e) => {
    if (!visibleItems.length) return;
    const nodes = listEl.querySelectorAll(".cmd-item");
    if (e.key === "ArrowDown") {
      e.preventDefault();
      activeIdx = (activeIdx + 1) % visibleItems.length;
      nodes.forEach((n, i) => n.classList.toggle("is-active", i === activeIdx));
      nodes[activeIdx]?.scrollIntoView({ block: "nearest" });
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      activeIdx = (activeIdx - 1 + visibleItems.length) % visibleItems.length;
      nodes.forEach((n, i) => n.classList.toggle("is-active", i === activeIdx));
      nodes[activeIdx]?.scrollIntoView({ block: "nearest" });
    } else if (e.key === "Enter") {
      e.preventDefault();
      visibleItems[activeIdx]?.run();
    }
  });

  backdrop.querySelector("#cmd-close-btn").addEventListener("click", close);
  backdrop.addEventListener("click", (e) => {
    if (e.target === backdrop) close();
  });

  return { open, close, isOpen: () => !backdrop.classList.contains("hidden") };
}

export function initAppShell({ activeKey, pageTitle }) {
  applyTheme(getPreferredTheme());
  initTransitions();
  initNetworkWatcher();
  initSmoothScroll();
  const shellEl = document.getElementById("app-shell");
  if (!shellEl) return;

  const sidebar = document.createElement("aside");
  sidebar.className = "app-sidebar";
  sidebar.id = "app-sidebar";
  sidebar.setAttribute("aria-label", "SpendWise navigation");

  const navHtml = NAV_GROUPS.map(
    (g) => `
      <div>
        <div class="nav-group-label">${g.label}</div>
        <nav class="sidebar-nav" aria-label="${g.label}">
          ${g.items
            .map(
              (item) => `
              <a class="sidebar-link" href="${item.href}" title="${item.title}" ${
                item.key === activeKey ? 'aria-current="page"' : ""
              }>
                <span class="sidebar-link-icon">${item.icon}</span>
                <span class="sidebar-link-text">${item.title}</span>
                ${item.showShortlistBadge ? `<span class="nav-count-badge hidden" data-sl-count>0</span>` : ""}
              </a>`
            )
            .join("")}
        </nav>
      </div>`
  ).join("");

  sidebar.innerHTML = `
    <div class="sidebar-top">
      <div class="sidebar-brand-row">
        <a class="brand-mark" href="/" aria-label="SpendWise home">
          ${BRAND_GLYPH_SVG}
          <span class="brand-wordmark">SpendWise</span>
        </a>
        <button type="button" class="sidebar-collapse-btn" id="sidebar-collapse" aria-expanded="true" aria-label="Collapse sidebar">
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M10 3.5L5.5 8 10 12.5"/></svg>
        </button>
      </div>
      ${navHtml}
    </div>
    <div class="sidebar-footer">
      <div class="sidebar-foot-note">Instagram and YouTube India. Fees shown are planning estimates.</div>
      <a class="sidebar-link" href="/">
        <span class="sidebar-link-icon">
          <svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M10.5 4.5L5.5 9l5 4.5"/></svg>
        </span>
        <span class="sidebar-link-text">Back to Home</span>
      </a>
    </div>
  `;

  const scrim = document.createElement("div");
  scrim.className = "drawer-scrim";
  scrim.id = "drawer-scrim";

  const mainCol = shellEl.querySelector(".app-main-col");
  const topbar = document.createElement("header");
  topbar.className = "app-topbar";
  topbar.innerHTML = `
    <div class="topbar-left">
      <button type="button" class="mobile-menu-trigger" id="mobile-menu-btn" aria-expanded="false" aria-controls="app-sidebar">
        <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M2.5 4.5h11M2.5 8h11M2.5 11.5h11"/></svg>
        <span>Menu</span>
      </button>
      <div class="topbar-page-title">${pageTitle}</div>
      <a class="topbar-brief-pill hidden" id="topbar-brief-pill" href="/planner.html"></a>
    </div>
    <div class="topbar-right">
      <button type="button" class="topbar-cmd-btn" id="topbar-cmd-btn" aria-label="Quick search and commands">
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <svg width="14" height="14" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><circle cx="8" cy="8" r="5.5"/><path d="M12.2 12.2L16 16"/></svg>
          <span class="topbar-cmd-text">Search</span>
        </span>
        <span class="topbar-cmd-kbd">Ctrl K</span>
      </button>
      <button type="button" class="btn btn-sm" id="topbar-shortlist-btn" aria-label="Open saved shortlist">
        <span>Shortlist</span>
        <span class="num-cell" id="topbar-shortlist-count">0</span>
      </button>
      <button type="button" class="theme-toggle" data-theme-toggle aria-pressed="false" aria-label="Switch color theme">
        <span data-theme-icon></span>
        <span data-theme-label>Dark</span>
      </button>
    </div>
  `;

  shellEl.prepend(scrim);
  shellEl.prepend(sidebar);
  mainCol.prepend(topbar);

  const shortlistDrawer = mountShortlistDrawer();
  const cmdPalette = mountCommandPalette(() => shortlistDrawer.open(topbar.querySelector("#topbar-shortlist-btn")));

  const syncWorkspaceChrome = () => {
    const slCount = getShortlist().length;
    const countEl = topbar.querySelector("#topbar-shortlist-count");
    if (countEl) countEl.textContent = String(slCount);
    sidebar.querySelectorAll("[data-sl-count]").forEach((badge) => {
      badge.textContent = String(slCount);
      badge.classList.toggle("hidden", slCount === 0);
    });

    const pill = topbar.querySelector("#topbar-brief-pill");
    const brief = getActiveBrief();
    if (pill) {
      if (brief && brief.budget) {
        const label = brief.name ? brief.name : "Active Brief";
        pill.textContent = `${label} · ${fmtBudgetShort(brief.budget)}`;
        pill.classList.remove("hidden");
      } else {
        pill.classList.add("hidden");
      }
    }
  };

  syncWorkspaceChrome();
  window.addEventListener(WORKSPACE_EVENT, syncWorkspaceChrome);

  topbar.querySelector("#topbar-shortlist-btn").addEventListener("click", (e) => {
    shortlistDrawer.open(e.currentTarget);
  });
  topbar.querySelector("#topbar-cmd-btn").addEventListener("click", (e) => {
    cmdPalette.open(e.currentTarget);
  });

  // Sync theme toggle icon & label immediately
  applyTheme(document.documentElement.getAttribute("data-theme") || getPreferredTheme());
  topbar.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
    btn.addEventListener("click", () => toggleTheme());
  });

  // Desktop collapse state
  const collapseBtn = sidebar.querySelector("#sidebar-collapse");
  const savedCollapsed = localStorage.getItem("spendwise-sidebar-collapsed") === "1";
  if (savedCollapsed) {
    shellEl.classList.add("sidebar-collapsed");
    collapseBtn.setAttribute("aria-expanded", "false");
    collapseBtn.setAttribute("aria-label", "Expand sidebar");
  }
  collapseBtn.addEventListener("click", () => {
    const collapsed = shellEl.classList.toggle("sidebar-collapsed");
    collapseBtn.setAttribute("aria-expanded", String(!collapsed));
    collapseBtn.setAttribute("aria-label", collapsed ? "Expand sidebar" : "Collapse sidebar");
    try {
      localStorage.setItem("spendwise-sidebar-collapsed", collapsed ? "1" : "0");
    } catch {
      // Ignore storage errors.
    }
  });

  // Mobile sheet trigger + Escape + focus return
  const menuBtn = topbar.querySelector("#mobile-menu-btn");
  function closeMobileNav() {
    if (!shellEl.classList.contains("mobile-nav-open")) return;
    shellEl.classList.remove("mobile-nav-open");
    menuBtn.setAttribute("aria-expanded", "false");
    menuBtn.focus();
  }
  menuBtn.addEventListener("click", () => {
    const open = shellEl.classList.toggle("mobile-nav-open");
    menuBtn.setAttribute("aria-expanded", String(open));
    if (open) {
      const firstLink = sidebar.querySelector("a.sidebar-link");
      if (firstLink) firstLink.focus();
    }
  });
  scrim.addEventListener("click", closeMobileNav);

  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (cmdPalette.isOpen()) cmdPalette.close();
      else cmdPalette.open(document.activeElement);
      return;
    }
    if (e.key === "Escape") {
      if (cmdPalette.isOpen()) cmdPalette.close();
      else if (shortlistDrawer.isOpen()) shortlistDrawer.close();
      else closeMobileNav();
    }
  });

  api.health().catch(() => {});
}
