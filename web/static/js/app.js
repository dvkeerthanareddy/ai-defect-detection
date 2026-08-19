/* Progressive enhancement only — every page works with JavaScript disabled.
   No dependencies: this has to run on an air-gapped plant network. */

(function () {
  "use strict";

  /* ---- confidence slider read-out ------------------------------------- */
  const slider = document.getElementById("confidence");
  const readout = document.getElementById("conf-value");
  if (slider && readout) {
    const sync = () => (readout.textContent = Number(slider.value).toFixed(2));
    slider.addEventListener("input", sync);
    sync();
  }

  /* ---- selected-file list + drag and drop ----------------------------- */
  const fileInput = document.getElementById("files");
  const fileList = document.getElementById("file-list");
  const dropZone = document.getElementById("drop-zone");

  const renderFiles = () => {
    if (!fileInput || !fileList) return;
    const files = Array.from(fileInput.files || []);
    if (!files.length) {
      fileList.innerHTML = "";
      return;
    }
    const total = files.reduce((sum, f) => sum + f.size, 0);
    fileList.innerHTML =
      `<div><strong>${files.length} file(s), ${(total / 1e6).toFixed(1)} MB</strong></div>` +
      files
        .slice(0, 12)
        .map(
          (f) =>
            `<div>• ${escapeHtml(f.name)} — ${(f.size / 1e3).toFixed(0)} KB</div>`
        )
        .join("") +
      (files.length > 12 ? `<div>…and ${files.length - 12} more</div>` : "");
  };

  if (fileInput) fileInput.addEventListener("change", renderFiles);

  if (dropZone && fileInput) {
    ["dragenter", "dragover"].forEach((evt) =>
      dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.classList.add("is-hover");
      })
    );
    ["dragleave", "drop"].forEach((evt) =>
      dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.classList.remove("is-hover");
      })
    );
    dropZone.addEventListener("drop", (e) => {
      if (e.dataTransfer && e.dataTransfer.files.length) {
        fileInput.files = e.dataTransfer.files;
        renderFiles();
      }
    });
  }

  /* ---- submit feedback -------------------------------------------------
     Inference takes a second or more per image, so without this the page
     looks frozen and operators double-submit the same batch. */
  const inspectForm = document.getElementById("inspect-form");
  if (inspectForm) {
    inspectForm.addEventListener("submit", () => {
      const button = document.getElementById("submit-btn");
      const hint = document.getElementById("progress-hint");
      if (button) {
        button.disabled = true;
        button.textContent = "Inspecting…";
      }
      if (hint) hint.hidden = false;
    });
  }

  /* ---- annotated / original comparison slider -------------------------
     The range input is the single source of truth for the split; this only
     mirrors its value into a CSS variable. Sizing the clipped image to the
     frame keeps the two layers pixel-aligned when the frame is responsive —
     without it the top image reflows as its container narrows and the boxes
     drift away from the defect they mark, which is precisely the thing a
     reviewer is using this control to check. */
  document.querySelectorAll("[data-imgcompare]").forEach((widget) => {
    const range = widget.querySelector("[data-imgcompare-range]");
    const clipped = widget.querySelector("[data-imgcompare-clip] img");
    const frame = widget.querySelector(".imgcompare__frame");
    if (!range || !clipped || !frame) return;

    const applySplit = () => {
      widget.style.setProperty("--split", `${range.value}%`);
    };
    const matchFrameWidth = () => {
      clipped.style.width = `${frame.clientWidth}px`;
      clipped.style.height = "auto";
    };

    range.addEventListener("input", applySplit);

    if ("ResizeObserver" in window) {
      new ResizeObserver(matchFrameWidth).observe(frame);
    } else {
      window.addEventListener("resize", matchFrameWidth);
    }
    // The frame's height comes from the base image, so its width is only final
    // once that image has decoded.
    const base = widget.querySelector(".imgimgcompare__img--base");
    if (base && !base.complete) {
      base.addEventListener("load", matchFrameWidth, { once: true });
    }

    applySplit();
    matchFrameWidth();
  });

  /* ---- confirm destructive actions ------------------------------------ */
  document.querySelectorAll("form[data-confirm]").forEach((form) => {
    form.addEventListener("submit", (event) => {
      if (!window.confirm(form.dataset.confirm)) event.preventDefault();
    });
  });

  function escapeHtml(value) {
    const div = document.createElement("div");
    div.textContent = value;
    return div.innerHTML;
  }
})();
