"""Streamlit inspection console for the steel surface defect models.

Run from the repository root::

    streamlit run app/app.py

Four views:
  1. Inspect      — one image: verdict, class probabilities, localised defects
  2. Batch        — many images at once, with a summary an operator could act on
  3. Performance  — the metrics and figures produced by src.evaluate
  4. About        — how the system works and what its limits are
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# Allow `streamlit run app/app.py` to import the src package from the repo root.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.config import load_config
from src.predict import (
    CLASS_COLOURS,
    FAIL,
    PASS,
    REVIEW,
    DefectInspector,
    InspectionResult,
    draw_detections,
    iter_images,
)

st.set_page_config(
    page_title="Steel Defect Inspection",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

VERDICT_STYLES = {
    PASS: ("#16a34a", "✅", "No defect evidence found"),
    FAIL: ("#dc2626", "⛔", "Defect confirmed — reject / rework"),
    REVIEW: ("#d97706", "⚠️", "Ambiguous — route to a human inspector"),
}

# Human-readable notes shown next to each predicted class.
DEFECT_DESCRIPTIONS = {
    "crazing": "Fine network of surface cracks, usually from thermal stress.",
    "inclusion": "Non-metallic material rolled into the surface.",
    "patches": "Irregular discoloured regions from uneven oxide or coating.",
    "pitted_surface": "Clusters of small cavities, typically corrosion related.",
    "rolled-in_scale": "Oxide scale pressed into the strip during rolling.",
    "scratches": "Linear mechanical damage from handling or tooling.",
}


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def get_inspector() -> DefectInspector:
    """One inspector per session — model weights load once, not per rerun."""
    return DefectInspector(load_config())


@st.cache_data(show_spinner=False)
def load_metrics(path_str: str) -> Optional[Dict]:
    path = Path(path_str)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(show_spinner=False)
def list_sample_images(directory_str: str, limit: int = 24) -> List[str]:
    directory = Path(directory_str)
    if not directory.exists():
        return []
    return [str(p) for p in iter_images(directory, limit=limit)]


def verdict_banner(result: InspectionResult) -> None:
    colour, icon, blurb = VERDICT_STYLES[result.verdict]
    confidence = (
        f"{result.confidence * 100:.1f}% confidence"
        if result.confidence is not None
        else "no classifier"
    )
    st.markdown(
        f"""
        <div style="background:{colour}15;border-left:6px solid {colour};
                    padding:1rem 1.25rem;border-radius:8px;margin-bottom:1rem;">
          <div style="font-size:1.6rem;font-weight:700;color:{colour};">
            {icon} {result.verdict}
          </div>
          <div style="color:#374151;margin-top:.25rem;">{blurb}</div>
          <div style="color:#6b7280;font-size:.9rem;margin-top:.4rem;">
            {result.predicted_class or "—"} · {confidence}
            · severity: <b>{result.severity}</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def probability_chart(probabilities: Dict[str, float]) -> go.Figure:
    frame = (
        pd.DataFrame(
            {"defect": list(probabilities), "probability": list(probabilities.values())}
        )
        .sort_values("probability")
    )
    figure = px.bar(
        frame,
        x="probability",
        y="defect",
        orientation="h",
        text=[f"{v:.1%}" for v in frame["probability"]],
        color="probability",
        color_continuous_scale="Blues",
        range_x=[0, 1],
    )
    figure.update_traces(textposition="outside", cliponaxis=False)
    figure.update_layout(
        height=320,
        margin=dict(l=0, r=30, t=10, b=10),
        coloraxis_showscale=False,
        xaxis_title="probability",
        yaxis_title=None,
        xaxis_tickformat=".0%",
    )
    return figure


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def render_sidebar(inspector: DefectInspector) -> Dict[str, object]:
    st.sidebar.title("🔎 Inspection settings")

    has_classifier = inspector.has_classifier()
    has_detector = inspector.has_detector()

    st.sidebar.markdown("**Model status**")
    st.sidebar.write(
        f"{'🟢' if has_classifier else '🔴'} Classifier "
        f"({'loaded' if has_classifier else 'not trained'})"
    )
    st.sidebar.write(
        f"{'🟢' if has_detector else '🔴'} Detector "
        f"({'loaded' if has_detector else 'not trained'})"
    )

    if not has_classifier and not has_detector:
        st.sidebar.error(
            "No trained weights found in `models/`.\n\n"
            "Train the classifier:\n"
            "```\npython -m src.train_classifier\n```"
        )

    st.sidebar.divider()
    use_classifier = st.sidebar.toggle(
        "Classification (what defect)", value=has_classifier, disabled=not has_classifier
    )
    use_detector = st.sidebar.toggle(
        "Detection (where on the surface)", value=has_detector, disabled=not has_detector
    )

    confidence = st.sidebar.slider(
        "Detection confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(inspector.cfg.inference["detector_conf_threshold"]),
        step=0.05,
        help="Lower catches more defects but raises false alarms.",
    )

    st.sidebar.divider()
    st.sidebar.caption(f"Device: `{inspector.device}`")
    st.sidebar.caption(f"Classes: {len(inspector.cfg.classes)}")

    return {
        "use_classifier": use_classifier,
        "use_detector": use_detector,
        "confidence": confidence,
    }


# ---------------------------------------------------------------------------
# Tab 1 — single image
# ---------------------------------------------------------------------------


def render_inspect_tab(inspector: DefectInspector, settings: Dict[str, object]) -> None:
    cfg = inspector.cfg
    st.subheader("Single surface inspection")

    source = st.radio(
        "Image source",
        ["Upload", "Sample from test split"],
        horizontal=True,
        label_visibility="collapsed",
    )

    image: Optional[Image.Image] = None
    image_name = "uploaded"

    if source == "Upload":
        upload = st.file_uploader(
            "Surface image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"]
        )
        if upload:
            image = Image.open(io.BytesIO(upload.getvalue())).convert("RGB")
            image_name = upload.name
    else:
        test_dir = cfg.path("processed_dir") / "test"
        classes_present = (
            sorted(p.name for p in test_dir.iterdir() if p.is_dir())
            if test_dir.exists()
            else []
        )
        if not classes_present:
            st.info(
                "No prepared test images yet. Run `python -m src.prepare_data` "
                "to build the splits, or use the Upload option."
            )
        else:
            chosen_class = st.selectbox("Defect class", classes_present)
            samples = list_sample_images(str(test_dir / chosen_class))
            if samples:
                labels = [Path(s).name for s in samples]
                index = st.selectbox(
                    "Image", range(len(samples)), format_func=lambda i: labels[i]
                )
                image = Image.open(samples[index]).convert("RGB")
                image_name = labels[index]
                st.caption(f"Ground truth: **{chosen_class}**")

    # Return rather than st.stop(): every tab body is executed in the same script
    # run, so stopping here would blank out the Batch / Performance / About tabs.
    if image is None:
        return

    if not settings["use_classifier"] and not settings["use_detector"]:
        st.warning("Enable at least one model in the sidebar.")
        return

    started = time.perf_counter()
    result = inspector.inspect(
        image,
        image_name=image_name,
        use_classifier=bool(settings["use_classifier"]),
        use_detector=bool(settings["use_detector"]),
        conf_threshold=float(settings["confidence"]),
    )
    latency_ms = (time.perf_counter() - started) * 1000

    verdict_banner(result)

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("**Surface image**")
        if result.detections:
            st.image(
                draw_detections(image, result.detections, cfg.classes),
                caption=f"{len(result.detections)} defect region(s) localised",
                use_container_width=True,
            )
        else:
            st.image(image, caption="no boxes drawn", use_container_width=True)

    with right:
        if result.class_probabilities:
            st.markdown("**Class probabilities**")
            st.plotly_chart(
                probability_chart(result.class_probabilities), use_container_width=True
            )
            if result.predicted_class in DEFECT_DESCRIPTIONS:
                st.caption(DEFECT_DESCRIPTIONS[result.predicted_class])

        metric_cols = st.columns(3)
        metric_cols[0].metric("Defect regions", len(result.detections))
        metric_cols[1].metric("Area affected", f"{result.defect_area_fraction:.1%}")
        metric_cols[2].metric("Latency", f"{latency_ms:.0f} ms")

    if result.detections:
        st.markdown("**Localised defects**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "#": i + 1,
                        "defect": d.label,
                        "confidence": f"{d.confidence:.1%}",
                        "x1": int(d.box[0]),
                        "y1": int(d.box[1]),
                        "x2": int(d.box[2]),
                        "y2": int(d.box[3]),
                        "area px²": int(d.area),
                    }
                    for i, d in enumerate(result.detections)
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )

    for note in result.notes:
        st.info(note)

    with st.expander("Raw result (JSON)"):
        st.json(result.to_dict())


# ---------------------------------------------------------------------------
# Tab 2 — batch
# ---------------------------------------------------------------------------


def render_batch_tab(inspector: DefectInspector, settings: Dict[str, object]) -> None:
    st.subheader("Batch inspection")
    st.caption(
        "Stand-in for a production line feed: score many surfaces at once and "
        "summarise what an operator would need to act on."
    )

    uploads = st.file_uploader(
        "Surface images",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        accept_multiple_files=True,
    )
    if not uploads:
        st.info("Upload two or more images to run a batch.")
        return

    if not settings["use_classifier"] and not settings["use_detector"]:
        st.warning("Enable at least one model in the sidebar.")
        return

    progress = st.progress(0.0, text="Inspecting…")
    rows: List[Dict[str, object]] = []
    started = time.perf_counter()

    for i, upload in enumerate(uploads, start=1):
        image = Image.open(io.BytesIO(upload.getvalue())).convert("RGB")
        result = inspector.inspect(
            image,
            image_name=upload.name,
            use_classifier=bool(settings["use_classifier"]),
            use_detector=bool(settings["use_detector"]),
            conf_threshold=float(settings["confidence"]),
        )
        rows.append(
            {
                "image": result.image_name,
                "verdict": result.verdict,
                "defect": result.predicted_class or "—",
                "confidence": result.confidence if result.confidence is not None else 0.0,
                "regions": len(result.detections),
                "area_fraction": result.defect_area_fraction,
                "severity": result.severity,
            }
        )
        progress.progress(i / len(uploads), text=f"Inspecting {i}/{len(uploads)}…")

    progress.empty()
    frame = pd.DataFrame(rows)
    elapsed = time.perf_counter() - started

    cols = st.columns(4)
    cols[0].metric("Inspected", len(frame))
    cols[1].metric("Rejected (FAIL)", int((frame["verdict"] == FAIL).sum()))
    cols[2].metric("Needs review", int((frame["verdict"] == REVIEW).sum()))
    cols[3].metric("Throughput", f"{len(frame) / max(elapsed, 1e-6):.1f} img/s")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        counts = frame["verdict"].value_counts()
        st.plotly_chart(
            px.pie(
                names=counts.index,
                values=counts.values,
                title="Verdict mix",
                color=counts.index,
                color_discrete_map={
                    PASS: "#16a34a",
                    FAIL: "#dc2626",
                    REVIEW: "#d97706",
                },
                hole=0.45,
            ),
            use_container_width=True,
        )
    with chart_right:
        defect_counts = frame[frame["defect"] != "—"]["defect"].value_counts()
        if not defect_counts.empty:
            st.plotly_chart(
                px.bar(
                    x=defect_counts.values,
                    y=defect_counts.index,
                    orientation="h",
                    title="Defect type distribution",
                    labels={"x": "images", "y": ""},
                ),
                use_container_width=True,
            )

    st.dataframe(
        frame.style.format({"confidence": "{:.1%}", "area_fraction": "{:.1%}"}),
        hide_index=True,
        use_container_width=True,
    )
    st.download_button(
        "Download report (CSV)",
        frame.to_csv(index=False).encode("utf-8"),
        file_name="inspection_report.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Tab 3 — performance
# ---------------------------------------------------------------------------


def render_performance_tab(inspector: DefectInspector) -> None:
    cfg = inspector.cfg
    st.subheader("Model performance")

    classifier_metrics = load_metrics(
        str(cfg.path("metrics_dir") / "classifier_test_metrics.json")
    )
    detector_metrics = load_metrics(str(cfg.path("metrics_dir") / "detector_metrics.json"))

    if not classifier_metrics and not detector_metrics:
        st.info(
            "No evaluation results yet. Run `python -m src.evaluate` "
            "(and `python -m src.train_detector` for detection metrics)."
        )
        return

    if classifier_metrics:
        st.markdown("### Classification (held-out test split)")
        cols = st.columns(4)
        cols[0].metric("Accuracy", f"{classifier_metrics['accuracy']:.1%}")
        cols[1].metric("Macro F1", f"{classifier_metrics['macro_f1']:.3f}")
        cols[2].metric("Macro recall", f"{classifier_metrics['macro_recall']:.3f}")
        cols[3].metric("Test images", classifier_metrics["num_images"])

        per_class = pd.DataFrame(classifier_metrics["per_class"]).T.reset_index(
            names="defect"
        )
        left, right = st.columns([1, 1])
        with left:
            st.dataframe(
                per_class.style.format(
                    {"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}"}
                ),
                hide_index=True,
                use_container_width=True,
            )
        with right:
            st.plotly_chart(
                px.bar(
                    per_class.melt(
                        id_vars="defect",
                        value_vars=["precision", "recall", "f1"],
                        var_name="metric",
                    ),
                    x="defect",
                    y="value",
                    color="metric",
                    barmode="group",
                    range_y=[0, 1.05],
                    title="Per-class metrics",
                ),
                use_container_width=True,
            )

        confidence = classifier_metrics.get("confidence", {})
        if confidence:
            st.caption(
                f"Mean confidence when correct: "
                f"**{confidence['mean_confidence_when_correct']:.1%}** · "
                f"when wrong: **{confidence['mean_confidence_when_wrong']:.1%}** — "
                "the gap is what makes the REVIEW threshold useful."
            )

        figures = cfg.path("figures_dir")
        figure_cols = st.columns(2)
        for column, name, caption in [
            (figure_cols[0], "confusion_matrix.png", "Confusion matrix (row-normalised)"),
            (figure_cols[1], "training_curves.png", "Training history"),
        ]:
            if (figures / name).exists():
                column.image(str(figures / name), caption=caption, use_container_width=True)

        errors = classifier_metrics.get("most_confident_errors") or []
        if errors:
            with st.expander("Most confident mistakes (highest-risk failures)"):
                st.dataframe(pd.DataFrame(errors), hide_index=True, use_container_width=True)

    if detector_metrics:
        st.divider()
        st.markdown("### Detection")
        cols = st.columns(4)
        cols[0].metric("mAP@50", f"{detector_metrics['mAP50']:.3f}")
        cols[1].metric("mAP@50-95", f"{detector_metrics['mAP50_95']:.3f}")
        cols[2].metric("Precision", f"{detector_metrics['precision']:.3f}")
        cols[3].metric("Recall", f"{detector_metrics['recall']:.3f}")

        per_class_map = detector_metrics.get("per_class_mAP50", {})
        if per_class_map:
            st.plotly_chart(
                px.bar(
                    x=list(per_class_map.values()),
                    y=list(per_class_map),
                    orientation="h",
                    range_x=[0, 1],
                    labels={"x": "mAP@50", "y": ""},
                    title="Per-class detection quality",
                ),
                use_container_width=True,
            )


# ---------------------------------------------------------------------------
# Tab 4 — about
# ---------------------------------------------------------------------------


def render_about_tab(inspector: DefectInspector) -> None:
    cfg = inspector.cfg
    st.subheader("How this system works")
    st.markdown(
        """
Manual visual inspection of rolled steel is slow, inconsistent between
inspectors, and cannot keep up with line speed. This project replaces the visual
pass with two cooperating models:

| Stage | Model | Question it answers |
|---|---|---|
| Classification | CNN (ImageNet-pretrained, fine-tuned) | *Which* defect is on this surface? |
| Localisation | YOLOv8 | *Where* is it, and how many regions? |
| Decision | Rule layer over both | PASS / FAIL / REVIEW + severity |

**Why both models.** A classifier alone gives a label with no location, so an
operator cannot verify it and the mill cannot map defects back to a position on
the coil. A detector alone is noisier on whole-surface texture defects such as
crazing, where there is no single tight box to draw. Running both, then reconciling
them in one decision layer, is more useful than either alone.

**Why there is a REVIEW verdict.** Taking `argmax` always yields a class, even when
the model is unsure. Predictions below the configured confidence threshold are
routed to a human instead of being auto-classified — the failure mode that matters
in manufacturing is a confidently wrong call, not an abstention.

**Split integrity.** NEU-DET contains a handful of duplicate and near-duplicate
surfaces. Splitting per image scattered copies of the same surface across train
and test, which inflates held-out scores. Near-duplicates are therefore clustered
by perceptual hash and assigned to a split as whole groups —
`scripts/check_leakage.py` audits this and fails if any surface spans two splits.
        """
    )

    st.markdown("### Defect categories")
    st.dataframe(
        pd.DataFrame(
            [
                {"class": name, "description": DEFECT_DESCRIPTIONS.get(name, "—")}
                for name in cfg.classes
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )

    st.markdown("### Honest limitations")
    st.markdown(
        f"""
- Trained on the NEU-DET benchmark (hot-rolled steel strip, 1 800 images).
  Transfer to a different mill, lighting rig or camera would need recalibration
  and new labelled data. High benchmark accuracy is **not** evidence the model
  would hold up on a new production line.
- **No defect-free class.** Every NEU-DET image contains a defect, so the
  classifier can only answer "which of these six" — never "this plate is clean".
  A confident classification therefore always maps to FAIL; PASS can only come
  from the detector finding no regions. A real deployment needs a seventh `good`
  class trained on defect-free surfaces from the actual line.
- One defect class is predicted per image by the classifier; genuinely
  co-occurring defects need a multi-label head.
- Severity thresholds (currently critical ≥ 15% area or ≥ 5 regions) are an
  engineering placeholder, not a customer acceptance spec.
- Confidence threshold in use: **{cfg.inference['classifier_min_confidence']:.2f}**
  for classification, **{cfg.inference['detector_conf_threshold']:.2f}** for detection.
        """
    )


def main() -> None:
    inspector = get_inspector()
    settings = render_sidebar(inspector)

    st.title("Steel Surface Defect Inspection")
    st.caption(
        "AI-based defect detection for iron & steel manufacturing — "
        "classification, localisation and an auditable PASS / FAIL / REVIEW decision."
    )

    inspect_tab, batch_tab, performance_tab, about_tab = st.tabs(
        ["🔎 Inspect", "📦 Batch", "📊 Performance", "ℹ️ About"]
    )
    with inspect_tab:
        render_inspect_tab(inspector, settings)
    with batch_tab:
        render_batch_tab(inspector, settings)
    with performance_tab:
        render_performance_tab(inspector)
    with about_tab:
        render_about_tab(inspector)


if __name__ == "__main__":
    main()
