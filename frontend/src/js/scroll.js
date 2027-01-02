/*
 * SpendWise Smooth Scroll (Lenis)
 * - Honors prefers-reduced-motion: reduce (falls back to native scroll).
 * - Automatically keeps native scrolling inside modals, sidebars, tables, and code blocks.
 * - Exposes stop/start helpers so modals lock background scroll cleanly.
 */

import Lenis from "lenis";
import "lenis/dist/lenis.css";

let lenisInstance = null;
let rafId = null;

export function initSmoothScroll() {
  if (lenisInstance) return lenisInstance;
  if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    return null;
  }

  // Avoid double smoothing with CSS scroll-behavior
  document.documentElement.style.scrollBehavior = "auto";

  lenisInstance = new Lenis({
    duration: 1.05,
    easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
    orientation: "vertical",
    gestureOrientation: "vertical",
    smoothWheel: true,
    wheelMultiplier: 0.95,
    touchMultiplier: 1.2,
    autoResize: true,
    prevent: (node) => {
      if (!node || typeof node.closest !== "function") return false;
      return Boolean(
        node.closest(
          "[data-lenis-prevent], .modal-dialog, .app-sidebar, .table-wrap, .raw-pre, textarea"
        )
      );
    },
  });

  // Pause Lenis while a modal dialog is open (observed via class changes)
  const syncModalLock = () => {
    const anyModalOpen = Boolean(document.querySelector(".modal-backdrop:not(.hidden)"));
    if (anyModalOpen) {
      lenisInstance.stop();
    } else {
      lenisInstance.start();
    }
  };
  const observer = new MutationObserver(syncModalLock);
  document.querySelectorAll(".modal-backdrop").forEach((m) => {
    observer.observe(m, { attributes: true, attributeFilter: ["class"] });
  });

  // Smooth anchor jumps inside the same page
  document.addEventListener("click", (e) => {
    const a = e.target.closest('a[href^="#"]');
    if (!a) return;
    const id = a.getAttribute("href");
    if (!id || id === "#") return;
    const target = document.querySelector(id);
    if (!target) return;
    e.preventDefault();
    lenisInstance.scrollTo(target, { offset: -72 });
  });

  function raf(time) {
    lenisInstance.raf(time);
    rafId = requestAnimationFrame(raf);
  }
  rafId = requestAnimationFrame(raf);

  window.addEventListener("beforeunload", () => {
    if (rafId !== null) cancelAnimationFrame(rafId);
    observer.disconnect();
    lenisInstance.destroy();
  });

  return lenisInstance;
}

export function getLenis() {
  return lenisInstance;
}
