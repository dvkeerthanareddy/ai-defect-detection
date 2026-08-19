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

  const revealAll = () => revealables.forEach((el) => el.classList.add("is-visible"));

  if (reducedMotion || !("IntersectionObserver" in window)) {
    // Show everything at once rather than leaving it hidden.
    revealAll();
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

    // Failsafe. The reveal is decoration, but it gates opacity, so anything that
    // stops the observer from delivering — a zero-sized viewport at load, a
    // restored scroll position, a throttled background tab, a jump straight to an
    // #anchor deep in the page — would leave real content permanently invisible.
    // Hiding content behind a callback that might not fire is not acceptable for a
    // page someone has to read, so after a short grace period everything still
    // hidden is simply shown. If the observer did its job this is a no-op.
    window.setTimeout(revealAll, 1800);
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

/* ---------------------------------------------------------------------------
   Motion added after the first pass: scroll progress, cursor spotlight, tilt.
   All three are pure enhancement — the page is complete without them, and each
   is skipped outright when the visitor has asked for reduced motion.
   --------------------------------------------------------------------------- */

(function () {
  "use strict";

  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduced) return;

  /* ---- scroll progress bar --------------------------------------------- */
  const bar = document.querySelector(".scrollbar-progress");
  if (bar) {
    let queued = false;
    const update = () => {
      const scrollable =
        document.documentElement.scrollHeight - window.innerHeight;
      // A page shorter than the viewport has nothing to report.
      const ratio = scrollable > 0 ? window.scrollY / scrollable : 0;
      bar.style.setProperty("--progress", Math.min(1, Math.max(0, ratio)));
      queued = false;
    };
    window.addEventListener(
      "scroll",
      () => {
        if (!queued) {
          queued = true;
          requestAnimationFrame(update);
        }
      },
      { passive: true }
    );
    window.addEventListener("resize", update, { passive: true });
    update();
  }

  /* ---- cursor spotlight ------------------------------------------------
     One listener per card rather than one on the document: the handler only
     runs while a pointer is actually over a card. */
  document.querySelectorAll(".spotlight").forEach((card) => {
    card.addEventListener(
      "pointermove",
      (event) => {
        const box = card.getBoundingClientRect();
        card.style.setProperty(
          "--mx",
          `${((event.clientX - box.left) / box.width) * 100}%`
        );
        card.style.setProperty(
          "--my",
          `${((event.clientY - box.top) / box.height) * 100}%`
        );
      },
      { passive: true }
    );
  });

  /* ---- tilt on hover ---------------------------------------------------
     Deliberately shallow (max ~5deg). A steep tilt on a card showing a defect
     image distorts the thing the visitor is trying to look at. */
  const MAX_TILT = 5;
  document.querySelectorAll(".tilt").forEach((card) => {
    card.addEventListener(
      "pointermove",
      (event) => {
        const box = card.getBoundingClientRect();
        const px = (event.clientX - box.left) / box.width - 0.5;
        const py = (event.clientY - box.top) / box.height - 0.5;
        card.style.transform =
          `perspective(700px) rotateY(${px * MAX_TILT * 2}deg) ` +
          `rotateX(${-py * MAX_TILT * 2}deg) translateZ(0)`;
      },
      { passive: true }
    );
    const reset = () => {
      card.style.transform = "";
    };
    card.addEventListener("pointerleave", reset);
    card.addEventListener("blur", reset);
  });

  /* ---- FAQ: one panel open at a time ----------------------------------
     aria-expanded is toggled rather than a class, so the CSS and the screen
     reader read the same state and cannot disagree. Closing siblings keeps a
     ten-question list scannable. */
  const faqTriggers = Array.from(document.querySelectorAll(".faq__trigger"));
  faqTriggers.forEach((trigger) => {
    trigger.addEventListener("click", () => {
      const wasOpen = trigger.getAttribute("aria-expanded") === "true";
      faqTriggers.forEach((other) => other.setAttribute("aria-expanded", "false"));
      trigger.setAttribute("aria-expanded", wasOpen ? "false" : "true");
    });
  });


  /* ---- hero sensor field + measurement reticle -------------------------
     Both are driven from one pointermove handler writing two custom properties,
     so the browser does the compositing and no layout is read per frame. The
     readout shows the real pointer position: on a page whose whole claim is
     measurement, inventing plausible-looking coordinates would be a lie. */
  const hero = document.querySelector(".hero");
  const reticle = document.querySelector("[data-reticle]");
  const readout = document.querySelector("[data-reticle-read]");

  if (hero && reticle && !reducedMotion && window.matchMedia("(hover: hover)").matches) {
    let frame = 0;
    let pending = null;

    hero.addEventListener("pointermove", (event) => {
      // Cached from the event rather than measured in the rAF callback, so the
      // handler never forces a synchronous layout while the user is moving.
      const bounds = hero.getBoundingClientRect();
      pending = {
        x: event.clientX - bounds.left,
        y: event.clientY - bounds.top,
        w: bounds.width,
        h: bounds.height,
      };
      if (frame) return;
      frame = requestAnimationFrame(() => {
        frame = 0;
        if (!pending) return;
        const { x, y, w, h } = pending;
        hero.style.setProperty("--mx", `${(x / w) * 100}%`);
        hero.style.setProperty("--my", `${(y / h) * 100}%`);
        if (readout) {
          readout.textContent =
            `${String(Math.round(x)).padStart(4, "0")}, ` +
            `${String(Math.round(y)).padStart(4, "0")}`;
        }
      });
    });

    hero.addEventListener("pointerleave", () => {
      if (frame) cancelAnimationFrame(frame);
      frame = 0;
      pending = null;
    });
  }

})();
