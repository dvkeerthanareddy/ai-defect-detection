/* Landing page motion. Progressive enhancement only — with JS disabled the page
   is fully readable, because landing.css keeps .reveal blocks visible under
   html.no-js. No dependencies: this must work on an air-gapped plant network. */

(function () {
  "use strict";

  document.documentElement.classList.remove("no-js");

  const reducedMotion = window.matchMedia(
    "(prefers-reduced-motion: reduce)"
  ).matches;

  /* ---- reveal on scroll ------------------------------------------------- */
  const revealables = document.querySelectorAll(".reveal, .reveal--stagger");

  if (reducedMotion || !("IntersectionObserver" in window)) {
    // Show everything at once rather than leaving it hidden.
    revealables.forEach((el) => el.classList.add("is-visible"));
  } else {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          entry.target.classList.add("is-visible");
          observer.unobserve(entry.target); // reveal once, then stop watching
        });
      },
      { threshold: 0.12, rootMargin: "0px 0px -60px 0px" }
    );
    revealables.forEach((el) => observer.observe(el));
  }

  /* ---- animated counters ------------------------------------------------
     Counts up to the value in data-count-to. The element's final text is
     written even when motion is reduced, so the number is never missing. */
  const counters = document.querySelectorAll("[data-count-to]");

  const renderCount = (el, value) => {
    const decimals = Number(el.dataset.countDecimals || 0);
    const suffix = el.dataset.countSuffix || "";
    el.textContent = value.toFixed(decimals) + suffix;
  };

  const runCounter = (el) => {
    const target = Number(el.dataset.countTo);
    if (!Number.isFinite(target)) return;
    if (reducedMotion) {
      renderCount(el, target);
      return;
    }

    const duration = 1100;
    const start = performance.now();
    const step = (now) => {
      const progress = Math.min((now - start) / duration, 1);
      // ease-out cubic, so the number decelerates into its final value
      const eased = 1 - Math.pow(1 - progress, 3);
      renderCount(el, target * eased);
      if (progress < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };

  if (counters.length) {
    if (reducedMotion || !("IntersectionObserver" in window)) {
      counters.forEach(runCounter);
    } else {
      const counterObserver = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (!entry.isIntersecting) return;
            runCounter(entry.target);
            counterObserver.unobserve(entry.target);
          });
        },
        { threshold: 0.5 }
      );
      counters.forEach((el) => {
        renderCount(el, 0);
        counterObserver.observe(el);
      });
    }
  }

  /* ---- nav shadow once the hero scrolls away ---------------------------- */
  const topbar = document.querySelector(".topbar");
  if (topbar) {
    let ticking = false;
    const syncTopbar = () => {
      topbar.classList.toggle("is-scrolled", window.scrollY > 24);
      ticking = false;
    };
    window.addEventListener(
      "scroll",
      () => {
        // rAF-throttled: scroll fires far more often than we need to repaint
        if (!ticking) {
          ticking = true;
          requestAnimationFrame(syncTopbar);
        }
      },
      { passive: true }
    );
    syncTopbar();
  }

  /* ---- smooth in-page anchors ------------------------------------------- */
  document.querySelectorAll('a[href^="#"]').forEach((link) => {
    link.addEventListener("click", (event) => {
      const id = link.getAttribute("href");
      if (!id || id === "#") return;
      const target = document.querySelector(id);
      if (!target) return;
      event.preventDefault();
      target.scrollIntoView({
        behavior: reducedMotion ? "auto" : "smooth",
        block: "start",
      });
    });
  });

  /* ---- defect cards: tap to toggle the annotated frame -----------------
     Hover reveals it on a pointer device; touch screens have no hover, so a tap
     toggles the same state. */
  document.querySelectorAll(".dcard").forEach((shot) => {
    shot.addEventListener("click", () => {
      const after = shot.querySelector(".dcard__after");
      const hint = shot.querySelector(".dcard__hint");
      if (!after) return;
      const showing = after.style.opacity === "1";
      after.style.opacity = showing ? "" : "1";
      if (hint) hint.style.opacity = showing ? "" : "0";
    });
  });
})();
