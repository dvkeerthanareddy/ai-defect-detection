/* Live dashboard refresh.

   Polls /api/metrics and swaps the numbers in place, so a dashboard left open on
   a plant terminal stays current without reloading — which would lose scroll
   position and flash the page every few seconds.

   Polling rather than websockets: the data changes on the order of seconds, one
   small JSON request every 15s is cheaper than holding a socket per terminal, and
   it survives a proxy that does not forward upgrades. */

(function () {
  "use strict";

  const REFRESH_MS = 15000;
  const targets = document.querySelectorAll("[data-live]");
  const clock = document.getElementById("live-time");
  if (!targets.length) return;

  const format = (element, value) => {
    if (value === null || value === undefined) return element.textContent;
    if (element.dataset.liveFormat === "percent") {
      return (Number(value) * 100).toFixed(1) + "%";
    }
    return typeof value === "number" && !Number.isInteger(value)
      ? value.toFixed(2)
      : String(value);
  };

  /* Briefly highlight a value that actually changed, so an operator glancing at
     the screen notices the update instead of wondering if it is stale. */
  const flash = (element) => {
    element.classList.remove("is-updated");
    // Force a reflow so the animation restarts even on consecutive updates.
    void element.offsetWidth;
    element.classList.add("is-updated");
  };

  let failures = 0;

  const poll = async () => {
    try {
      const response = await fetch("/api/metrics", {
        headers: { Accept: "application/json" },
        credentials: "same-origin",
      });

      // A redirect to the login form means the session expired: reload so the
      // user sees the login page rather than a silently frozen dashboard.
      if (response.redirected || response.status === 303) {
        window.location.reload();
        return;
      }
      if (!response.ok) throw new Error("HTTP " + response.status);

      const data = await response.json();
      failures = 0;

      targets.forEach((element) => {
        const key = element.dataset.live;
        if (!(key in data)) return;
        const next = format(element, data[key]);
        if (element.textContent.trim() !== next) {
          element.textContent = next;
          flash(element);
        }
      });

      if (clock && data.server_time) {
        clock.textContent = "updated " + data.server_time;
      }
    } catch (error) {
      // Back off after repeated failures rather than hammering a server that is
      // restarting or unreachable.
      failures += 1;
      if (clock) clock.textContent = "reconnecting…";
      if (failures >= 5) {
        window.clearInterval(timer);
        if (clock) clock.textContent = "live updates paused";
      }
    }
  };

  const timer = window.setInterval(poll, REFRESH_MS);
  poll();

  // Refresh immediately when the tab regains focus — a dashboard returned to
  // after lunch should not show a 40-minute-old number.
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") poll();
  });
})();
