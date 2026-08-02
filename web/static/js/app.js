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

  /* ---- annotated / original image toggle ------------------------------ */
  const image = document.getElementById("inspection-image");
  document.querySelectorAll("[data-image-tab]").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.preventDefault();
      if (!image) return;
      const base = image.src.split("?")[0];
      const wantsAnnotated = button.dataset.imageTab === "annotated";
      image.src = wantsAnnotated ? `${base}?annotated=true` : base;
      document
        .querySelectorAll("[data-image-tab]")
        .forEach((b) => b.classList.remove("is-active"));
      button.classList.add("is-active");
    });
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
