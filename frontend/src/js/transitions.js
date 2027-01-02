/*
 * SpendWise Booting Sequence & Zero-Flicker Dual-Shutter Page Transitions
 * - Pre-paint veil (set in inline <head> script) eliminates white/cream flashes on Frame 0.
 * - Fresh opens / reloads play the Calibrated Atelier Unveil with damped scale + live readout.
 * - Internal navigation uses a twin-blade shutter wipe displaying the destination page title.
 * - Waits for transitionend before navigating and handles bfcache restores cleanly.
 */

const PT_FLAG_KEY = "sw-nav-transition";
const PT_LABEL_KEY = "sw-nav-label";
let initialized = false;
let navigating = false;

const ROUTE_LABELS = {
  "/": "SpendWise",
  "/index.html": "SpendWise",
  "/planner.html": "Campaign Planner",
  "/estimator.html": "Deal Estimator",
  "/trends.html": "Trend Signals",
  "/benchmarks.html": "Model Benchmarks",
  "/methodology.html": "Methodology & Data",
  "/models.html": "Model Benchmarks",
  "/provenance.html": "Methodology & Data",
  "/creators.html": "Reference Pool",
};

const MINI_FULCRUM_SVG = `
  <svg width="20" height="20" viewBox="0 0 28 28" fill="none" aria-hidden="true">
    <rect x="1.5" y="1.5" width="25" height="25" stroke="currentColor" stroke-width="1.6" />
    <path d="M14 5.5v17M7.5 10h13M9.5 10l-2 6h4l-2-6ZM18.5 10l-2 6h4l-2-6Z" stroke="currentColor" stroke-width="1.4" />
  </svg>
`;

const BOOT_SEAL_SVG = `
  <svg class="sw-boot-seal" viewBox="0 0 108 108" fill="none" aria-hidden="true">
    <g class="sw-boot-orbit">
      <circle cx="54" cy="54" r="49" stroke="currentColor" stroke-opacity="0.28" stroke-width="1" stroke-dasharray="3 6" />
      <circle cx="54" cy="5" r="2.2" fill="currentColor" opacity="0.8" />
    </g>
    <rect class="sw-boot-frame-outer" x="17" y="17" width="74" height="74" stroke="currentColor" stroke-width="1.4" />
    <rect class="sw-boot-frame-inner" x="23" y="23" width="62" height="62" stroke="currentColor" stroke-opacity="0.45" stroke-width="1" />
    <path class="sw-boot-stem" d="M54 27v52M42 79h24" stroke="currentColor" stroke-width="1.8" stroke-linecap="square" />
    <g class="sw-boot-beam-group">
      <line x1="33" y1="41" x2="75" y2="41" stroke="currentColor" stroke-width="2" stroke-linecap="round" />
      <g class="sw-boot-pan-l">
        <line x1="33" y1="41" x2="27" y2="57" stroke="currentColor" stroke-width="1.2" />
        <line x1="33" y1="41" x2="39" y2="57" stroke="currentColor" stroke-width="1.2" />
        <path d="M26 57 Q33 64 40 57 Z" fill="var(--cobalt)" stroke="currentColor" stroke-width="1.5" />
      </g>
      <g class="sw-boot-pan-r">
        <line x1="75" y1="41" x2="69" y2="57" stroke="currentColor" stroke-width="1.2" />
        <line x1="75" y1="41" x2="81" y2="57" stroke="currentColor" stroke-width="1.2" />
        <path d="M68 57 Q75 64 82 57 Z" fill="var(--cobalt)" stroke="currentColor" stroke-width="1.5" />
      </g>
    </g>
    <circle class="sw-boot-hub" cx="54" cy="41" r="3.6" fill="var(--cobalt)" stroke="currentColor" stroke-width="1.8" />
  </svg>
`;

function prefersReducedMotion() {
  return Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
}

function getNavigationKind() {
  try {
    const entries = performance.getEntriesByType("navigation");
    if (entries && entries.length && entries[0].type) {
      return entries[0].type;
    }
  } catch {
    // Fallback below
  }
  return "navigate";
}

function labelForHref(url, fallbackAnchor) {
  if (ROUTE_LABELS[url.pathname]) return ROUTE_LABELS[url.pathname];
  const txt = (fallbackAnchor?.textContent || "").trim().replace(/\s+/g, " ");
  if (txt && txt.length <= 28) return txt;
  return "SpendWise";
}

function clearPrePaintVeil() {
  document.documentElement.removeAttribute("data-sw-entry");
}

function createBootCurtain() {
  const existing = document.getElementById("sw-boot-curtain");
  if (existing) return existing;

  const el = document.createElement("div");
  el.className = "sw-boot";
  el.id = "sw-boot-curtain";
  el.setAttribute("role", "status");
  el.setAttribute("aria-label", "Loading SpendWise");
  el.innerHTML = `
    <div class="sw-boot-blade-accent" aria-hidden="true"></div>
    <div class="sw-boot-blade-main">
      <div class="sw-boot-axes" aria-hidden="true">
        <div class="sw-boot-axis-h"></div>
        <div class="sw-boot-axis-v"></div>
      </div>
      <span class="sw-boot-corner tl" aria-hidden="true"></span>
      <span class="sw-boot-corner tr" aria-hidden="true"></span>
      <span class="sw-boot-corner bl" aria-hidden="true"></span>
      <span class="sw-boot-corner br" aria-hidden="true"></span>
      <div class="sw-boot-core">
        ${BOOT_SEAL_SVG}
        <div class="sw-boot-wordmark" aria-label="SpendWise">
          <span class="sw-boot-mask"><span class="sw-boot-seg sw-boot-seg-1">Spend</span></span>
          <span class="sw-boot-mask"><span class="sw-boot-seg sw-boot-seg-2">Wise</span></span>
        </div>
        <div class="sw-boot-meter" aria-hidden="true">
          <div class="sw-boot-track"><div class="sw-boot-fill" id="sw-boot-fill"></div></div>
          <div class="sw-boot-readout">
            <span>Calibrating</span>
            <span id="sw-boot-pct">000</span>
          </div>
        </div>
      </div>
    </div>
  `;
  document.body.appendChild(el);
  return el;
}

function createPageCurtain(label = "SpendWise") {
  let el = document.getElementById("sw-pt-curtain");
  if (!el) {
    el = document.createElement("div");
    el.className = "sw-pt";
    el.id = "sw-pt-curtain";
    el.setAttribute("aria-hidden", "true");
    el.innerHTML = `
      <div class="sw-pt-blade-accent"></div>
      <div class="sw-pt-blade-main">
        <div class="sw-pt-label-wrap">
          <span class="sw-pt-kicker">${MINI_FULCRUM_SVG}<span>SpendWise</span></span>
          <span class="sw-pt-title" id="sw-pt-title"></span>
        </div>
      </div>
    `;
    document.body.appendChild(el);
  }
  const titleEl = el.querySelector("#sw-pt-title");
  if (titleEl) titleEl.textContent = label;
  return el;
}

function waitFontsBrief(maxMs = 120) {
  if (!document.fonts || !document.fonts.ready) return Promise.resolve();
  return Promise.race([
    document.fonts.ready.catch(() => {}),
    new Promise((resolve) => window.setTimeout(resolve, maxMs)),
  ]);
}

function playBootAnimation() {
  const curtain = createBootCurtain();
  const fillEl = curtain.querySelector("#sw-boot-fill");
  const pctEl = curtain.querySelector("#sw-boot-pct");

  // Remove pre-paint veil only after boot curtain is painted on top (zero gap).
  requestAnimationFrame(() => {
    clearPrePaintVeil();
  });

  let dismissed = false;
  let rafId = 0;
  const start = performance.now();
  const duration = 1120;

  const dismiss = () => {
    if (dismissed) return;
    dismissed = true;
    if (rafId) cancelAnimationFrame(rafId);
    if (fillEl) fillEl.style.transform = "scaleX(1)";
    if (pctEl) pctEl.textContent = "100";

    curtain.classList.add("is-leaving");
    document.documentElement.classList.add("sw-page-ready");
    document.removeEventListener("keydown", onEsc);

    window.setTimeout(() => {
      curtain.remove();
    }, 840);
  };

  const onEsc = (e) => {
    if (e.key === "Escape") dismiss();
  };
  document.addEventListener("keydown", onEsc);

  const tick = (now) => {
    if (dismissed) return;
    const raw = Math.min(1, (now - start) / duration);
    // Smooth ease-out-quart progression
    const eased = 1 - Math.pow(1 - raw, 3);
    if (fillEl) fillEl.style.transform = `scaleX(${eased.toFixed(4)})`;
    if (pctEl) pctEl.textContent = String(Math.round(eased * 100)).padStart(3, "0");

    if (raw < 1) {
      rafId = requestAnimationFrame(tick);
    } else {
      // Brief poise beat at exact equilibrium (0 deg) before blades lift
      window.setTimeout(dismiss, 140);
    }
  };
  rafId = requestAnimationFrame(tick);
}

function playArrivalTransition(destLabel) {
  const curtain = createPageCurtain(destLabel);
  curtain.classList.remove("is-entering", "is-exiting");
  curtain.classList.add("is-covering");

  // Handoff after two painted frames so .sw-pt covers 100% before html::before disappears
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      clearPrePaintVeil();
      waitFontsBrief(90).then(() => {
        window.setTimeout(() => {
          requestAnimationFrame(() => {
            curtain.classList.remove("is-covering");
            curtain.classList.add("is-exiting");
            document.documentElement.classList.add("sw-page-ready");
            window.setTimeout(() => {
              curtain.classList.remove("is-exiting");
            }, 640);
          });
        }, 55);
      });
    });
  });
}

function bindLinkTransitions() {
  document.addEventListener("click", (event) => {
    if (navigating || event.defaultPrevented || event.button !== 0) return;
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;

    const anchor = event.target.closest("a[href]");
    if (!anchor) return;
    if (anchor.hasAttribute("download")) return;
    const target = anchor.getAttribute("target");
    if (target && target !== "_self") return;

    const rawHref = anchor.getAttribute("href") || "";
    if (!rawHref || rawHref.startsWith("#") || rawHref.startsWith("mailto:") || rawHref.startsWith("tel:")) {
      return;
    }

    let dest;
    try {
      dest = new URL(anchor.href, window.location.href);
    } catch {
      return;
    }
    if (dest.origin !== window.location.origin) return;
    if (dest.pathname.startsWith("/api/")) return;
    if (dest.pathname === window.location.pathname && dest.search === window.location.search) return;

    if (prefersReducedMotion()) return;

    event.preventDefault();
    navigating = true;

    const label = labelForHref(dest, anchor);
    try {
      sessionStorage.setItem(PT_FLAG_KEY, "1");
      sessionStorage.setItem(PT_LABEL_KEY, label);
    } catch {
      // Ignore storage errors
    }

    const curtain = createPageCurtain(label);
    curtain.classList.remove("is-covering", "is-exiting");
    void curtain.offsetHeight;
    curtain.classList.add("is-entering");

    const mainBlade = curtain.querySelector(".sw-pt-blade-main");
    let gone = false;
    const go = () => {
      if (gone) return;
      gone = true;
      window.location.href = dest.href;
    };

    if (mainBlade) {
      mainBlade.addEventListener(
        "transitionend",
        (te) => {
          if (te.propertyName === "transform") go();
        },
        { once: true }
      );
    }
    // Safety fallback in case transitionend is skipped
    window.setTimeout(go, 580);
  });
}

export function initTransitions() {
  if (initialized) return;
  initialized = true;

  if (prefersReducedMotion()) {
    clearPrePaintVeil();
    return;
  }

  const navKind = getNavigationKind();
  let cameFromInternal = false;
  let storedLabel = ROUTE_LABELS[window.location.pathname] || "SpendWise";
  try {
    cameFromInternal = sessionStorage.getItem(PT_FLAG_KEY) === "1";
    storedLabel = sessionStorage.getItem(PT_LABEL_KEY) || storedLabel;
    sessionStorage.removeItem(PT_FLAG_KEY);
    sessionStorage.removeItem(PT_LABEL_KEY);
  } catch {
    cameFromInternal = false;
  }

  createPageCurtain(storedLabel);
  bindLinkTransitions();

  if (cameFromInternal && navKind !== "reload") {
    playArrivalTransition(storedLabel);
  } else if (navKind !== "back_forward") {
    playBootAnimation();
  } else {
    clearPrePaintVeil();
  }

  // Ensure bfcache restores never leave a curtain, veil, or click-lock stuck
  window.addEventListener("pageshow", (e) => {
    navigating = false;
    if (e.persisted) {
      clearPrePaintVeil();
      const pt = document.getElementById("sw-pt-curtain");
      if (pt) pt.classList.remove("is-entering", "is-covering", "is-exiting");
      const boot = document.getElementById("sw-boot-curtain");
      if (boot) boot.remove();
    }
  });
}
