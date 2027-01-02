import { api } from "../api.js";
import { escapeHtml, fmtCompact, fmtINR } from "../format.js";
import { applyTheme, getPreferredTheme, toggleTheme } from "../theme.js";
import { initTransitions } from "../transitions.js";
import { initNetworkWatcher, skeletonLiveRowsHtml } from "../ui.js";
import { initSmoothScroll } from "../scroll.js";

applyTheme(getPreferredTheme());
initTransitions();
initNetworkWatcher();
initSmoothScroll();
document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
  btn.addEventListener("click", () => toggleTheme());
});

// Mobile menu with Escape & focus return
const menuBtn = document.getElementById("landing-menu-btn");
const mobilePanel = document.getElementById("landing-mobile-panel");
if (menuBtn && mobilePanel) {
  const closeMenu = () => {
    if (!mobilePanel.classList.contains("open")) return;
    mobilePanel.classList.remove("open");
    menuBtn.setAttribute("aria-expanded", "false");
    menuBtn.focus();
  };
  menuBtn.addEventListener("click", () => {
    const open = mobilePanel.classList.toggle("open");
    menuBtn.setAttribute("aria-expanded", String(open));
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeMenu();
  });
}

// Synced accessible Pause / Play icon toggle for hero & footer animations
const PAUSE_SVG = `<svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor"><rect x="2.5" y="2" width="3" height="10"/><rect x="8.5" y="2" width="3" height="10"/></svg>`;
const PLAY_SVG = `<svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor"><polygon points="3.5,2 12,7 3.5,12"/></svg>`;

const heroStage = document.getElementById("hero-stage");
const footerStage = document.getElementById("footer-stage");
const motionBtns = document.querySelectorAll("[data-motion-toggle]");
let motionPaused = false;
motionBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    motionPaused = !motionPaused;
    if (heroStage) heroStage.classList.toggle("motion-paused", motionPaused);
    if (footerStage) footerStage.classList.toggle("motion-paused", motionPaused);
    motionBtns.forEach((b) => {
      const label = motionPaused ? "Resume page animations" : "Pause page animations";
      b.setAttribute("aria-pressed", String(motionPaused));
      b.setAttribute("aria-label", label);
      b.setAttribute("title", motionPaused ? "Play animations" : "Pause animations");
      const icon = b.querySelector("[data-motion-icon]");
      if (icon) icon.innerHTML = motionPaused ? PLAY_SVG : PAUSE_SVG;
    });
  });
});

async function hydrateLanding() {
  const listEl = document.getElementById("landing-live-pool");
  const ytCountEl = document.getElementById("stat-yt-count");

  if (listEl) {
    listEl.innerHTML = skeletonLiveRowsHtml(4);
  }

  try {
    const dir = await api.creatorsDirectory();
    const ytCreators = dir?.youtube_india_creators || [];
    if (ytCountEl && ytCreators.length) ytCountEl.textContent = String(ytCreators.length);

    if (listEl) {
      if (!ytCreators.length) {
        listEl.innerHTML = `
          <div class="live-row">
            <div>
              <div class="live-row-name">No YouTube creators available</div>
              <div class="live-row-meta">Check back once creators are loaded.</div>
            </div>
            <button type="button" class="btn btn-on-cobalt btn-sm" id="landing-retry-pool">Retry</button>
          </div>`;
        const rb = document.getElementById("landing-retry-pool");
        if (rb) rb.addEventListener("click", hydrateLanding);
        return;
      }
      const picks = [
        ytCreators.find((c) => c.verified_handle === "@skinfiniti"),
        ytCreators.find((c) => c.verified_handle === "@milanthomas"),
        ytCreators.find((c) => c.verified_handle === "@DrAanchalMD"),
        ytCreators.find((c) => c.verified_handle === "@ThinkSchool"),
      ]
        .filter(Boolean)
        .slice(0, 4);
      const display = picks.length ? picks : ytCreators.slice(0, 4);
      listEl.innerHTML = display
        .map(
          (c) => `
          <div class="live-row">
            <div>
              <div class="live-row-name">${escapeHtml(c.creator_name)} (${escapeHtml(c.verified_handle)})</div>
              <div class="live-row-meta">${escapeHtml(c.category)} · ${escapeHtml(c.language.toUpperCase())}</div>
            </div>
            <div class="live-row-stat">
              ${fmtCompact(c.followers)} subs<br />
              <span style="font-size:0.7rem;color:#d8e0ff;">${fmtCompact(c.historical_avg_views)} avg views</span>
            </div>
          </div>`
        )
        .join("");
    }
  } catch {
    if (listEl) {
      listEl.innerHTML = `
        <div class="live-row">
          <div>
            <div class="live-row-name">Live catalog temporarily unavailable</div>
            <div class="live-row-meta">Make sure the SpendWise server is running, then retry.</div>
          </div>
          <button type="button" class="btn btn-on-cobalt btn-sm" id="landing-retry-pool">Retry</button>
        </div>`;
      const rb = document.getElementById("landing-retry-pool");
      if (rb) rb.addEventListener("click", hydrateLanding);
    }
  }
}

hydrateLanding();
