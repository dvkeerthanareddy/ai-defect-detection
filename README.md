# AI-Based Defect Detection in Manufacturing

Automated surface-defect inspection for iron and steel production. The system
replaces manual visual inspection of rolled steel with a computer-vision
pipeline that **classifies** the defect type, **localises** it with bounding
boxes, and folds both into an auditable **PASS / FAIL / REVIEW** decision.

Built on the NEU-DET benchmark (Northeastern University surface defect
database): 1 800 grayscale images of hot-rolled steel strip across six defect
categories.

---

## Why two models

| Stage | Model | Question it answers |
|---|---|---|
| Classification | CNN, ImageNet-pretrained, fine-tuned | *Which* defect is on this surface? |
| Localisation | YOLOv8 | *Where* is it, and how many regions? |
| Decision | Rule layer over both | PASS / FAIL / REVIEW + severity band |

A classifier alone returns a label with no location, so an operator cannot
verify the call and the mill cannot map a defect back to a position on the coil.
A detector alone is noisier on whole-surface texture defects such as crazing,
where there is no single tight box to draw. Running both and reconciling them in
one decision layer is more useful than either alone.

**The REVIEW verdict is the point.** `argmax` always returns a class, even when
the model is unsure. Predictions below a configured confidence threshold are
routed to a human instead of being auto-classified — in manufacturing the
expensive failure is a confidently wrong call, not an abstention.

---

## Defect categories

| Class | What it is |
|---|---|
| `crazing` | Fine network of surface cracks, usually thermal stress |
| `inclusion` | Non-metallic material rolled into the surface |
| `patches` | Irregular discoloured regions from uneven oxide or coating |
| `pitted_surface` | Clusters of small cavities, typically corrosion related |
| `rolled-in_scale` | Oxide scale pressed into the strip during rolling |
| `scratches` | Linear mechanical damage from handling or tooling |

---

## Quickstart

```bash
git clone <your-repo-url>
cd defect-detection-proj

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Get the data

```bash
python scripts/download_dataset.py
```

**No credentials required.** Kaggle's public dataset endpoint serves NEU-DET over
plain HTTPS (~28 MB, VOC annotations included), so this works on a clean machine.
The script falls back to a GitHub mirror (blobless sparse checkout), then to the
authenticated Kaggle CLI, and also accepts `--archive path/to.zip` if you already
have a copy.

No dataset access right now? Generate procedural stand-in images so the pipeline
still runs end to end:

```bash
python scripts/generate_sample_data.py
```

> Synthetic data is for **smoke-testing only**. Accuracy measured on it says
> nothing about real defect detection — see [Results](#results).

### 2. Prepare splits

```bash
python -m src.prepare_data     # 70/15/15, stratified per class, duplicate-aware
python -m src.prepare_yolo     # VOC XML -> YOLO labels + data.yaml
python scripts/check_leakage.py  # verify no surface spans two splits
```

Both models read the **same** split assignment, so the detector is never
validated on images the classifier trained on.

### 3. Train

```bash
python -m src.train_classifier          # ~25 epochs, ResNet18 by default
python -m src.train_detector            # YOLOv8n
```

### 4. Evaluate

```bash
python -m src.evaluate                  # test-split metrics + figures
```

### 5. Run the inspection console

```bash
streamlit run app/app.py
```

### Command-line inference

```bash
python -m src.predict --image path/to/surface.jpg
python -m src.predict --dir data/processed/test/scratches --save-annotated out/
```

---

## The Streamlit console

Four views:

- **Inspect** — one surface: verdict banner, class probabilities, boxes drawn on
  the image, per-defect table, inference latency
- **Batch** — many images at once with a verdict mix, defect distribution,
  throughput, and a downloadable CSV report
- **Performance** — the metrics and figures produced by `src.evaluate`, including
  the confusion matrix and the model's most confident mistakes
- **About** — how the pipeline works and where it should not be trusted

---

## Project layout

```
configs/config.yaml        all paths, classes and hyperparameters
scripts/
  download_dataset.py      Kaggle / GitHub / URL / local-archive fetch
  generate_sample_data.py  procedural stand-in data for smoke tests
  check_leakage.py         duplicate audit — fails if a surface spans splits
  render_results.py        writes measured metrics into this README
src/
  config.py                config loading, seeding, device selection
  prepare_data.py          layout-agnostic discovery, duplicate-aware split, manifest
  prepare_yolo.py          VOC XML -> YOLO label conversion
  datasets.py              transforms, augmentation, balanced sampling
  model.py                 backbone construction, checkpoint I/O
  train_classifier.py      two-stage transfer learning
  train_detector.py        YOLOv8 fine-tuning
  evaluate.py              metrics, confusion matrix, confident-error analysis
  predict.py               inference + the PASS/FAIL/REVIEW decision layer
app/app.py                 Streamlit inspection console
tests/test_pipeline.py     unit tests for split, conversion and decision logic
```

---

## Finding and fixing a train/test leak

The first training run scored a **perfect 1.000 macro-F1 on the held-out test
split**. A perfect score is much more often a bug than a result, so it was worth
checking before reporting anything.

`scripts/check_leakage.py` hashes every image two ways — md5 of the raw bytes for
exact duplicates, and a 16×16 average hash (aHash) for near duplicates — and
reports any pair that spans two different splits. On NEU-DET it found:

- **1** exact duplicate pair (`patches_101.jpg` ≡ `patches_105.jpg`)
- **18** near-duplicate pairs, **10 of which straddled train / val / test**,
  concentrated in `pitted_surface`

That is only ~0.5% of the data, so leakage was never going to be the whole story —
NEU-DET classification genuinely is easy for a pretrained CNN, and published
results sit in the 98–100% range. But it was enough to matter: **after fixing the
split, held-out accuracy fell from 1.0000 to 0.9852** (4 errors on 270 images).
The perfect score was partly an artefact, and 98.52% is the number that survives
scrutiny.

**The fix** is in `src/prepare_data.py`: near-duplicate images are clustered with
union-find over aHash distances (transitively — if A~B and B~C, all three group),
and the split is then performed over **clusters instead of images**, greedily
assigning each cluster to whichever split is furthest below its target. Class
balance is preserved exactly at 210/45/45, and the audit now reports zero
cross-split pairs:

```
Exact duplicates (md5): 1 group(s)
  spanning different splits: 0
Near duplicates (aHash Hamming <= 4 of 256 bits): 18 pair(s)
  spanning different splits: 0
================================================================
PASS — no duplicate surface spans two splits.
```

The audit exits non-zero when it finds leakage, so it works as a CI gate. All
metrics below come from the leak-free split.

---

## Implementation notes

**Layout-agnostic dataset loading.** NEU-DET circulates in several folder
layouts (`train/images/<class>/`, `IMAGES/<class>/`, flat `IMAGES/`). Rather
than hard-coding one, `prepare_data.py` infers each image's class from its parent
folders, falling back to the filename prefix, and matches VOC annotations by file
stem wherever they live.

**Two-stage fine-tuning.** With ~1 800 images, training a CNN from scratch
overfits immediately. The backbone is frozen for the first few epochs so the
randomly-initialised head does not push large gradients through good pretrained
features; then everything is unfrozen at a low learning rate.

**Model selection on macro-F1, not accuracy.** Macro-F1 weights every defect
class equally, so a model that quietly collapses onto the majority class cannot
look like progress.

**Augmentation matched to the physics.** Surface defects have no canonical
orientation, so horizontal/vertical flips and rotations are free data. Heavy blur
is avoided — defect cues live in exactly the fine texture blurring destroys.

**Box normalisation trusts the image, not the XML.** Some NEU-DET copies carry
stale `<size>` values; using them would silently skew every box. Dimensions are
read from the image file, boxes are clamped to bounds, and degenerate boxes are
counted and reported rather than dropped in silence.

---

## Results

<!-- RESULTS -->

### Classification — held-out test split (270 images)

| Metric | Value |
|---|---|
| Accuracy | **0.9852** |
| Macro F1 | **0.9853** |
| Macro precision | 0.9864 |
| Macro recall | 0.9852 |
| Weighted F1 | 0.9853 |

| Defect class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| `crazing` | 1.000 | 0.956 | 0.977 | 45 |
| `inclusion` | 1.000 | 1.000 | 1.000 | 45 |
| `patches` | 0.918 | 1.000 | 0.957 | 45 |
| `pitted_surface` | 1.000 | 0.956 | 0.977 | 45 |
| `rolled-in_scale` | 1.000 | 1.000 | 1.000 | 45 |
| `scratches` | 1.000 | 1.000 | 1.000 | 45 |

Trained in **7.3 minutes** on Apple Silicon (MPS) — resnet18, 13 epochs run (best at epoch 7, early stopping on validation macro-F1).

### Detection — YOLOv8

| Metric | Value |
|---|---|
| mAP@50 | **0.6537** |
| mAP@50-95 | **0.3358** |
| Precision | 0.5747 |
| Recall | 0.6083 |

| Defect class | mAP@50 |
|---|---|
| `crazing` | 0.271 |
| `inclusion` | 0.810 |
| `patches` | 0.882 |
| `pitted_surface` | 0.679 |
| `rolled-in_scale` | 0.487 |
| `scratches` | 0.793 |

Base weights `yolov8n.pt`, 22 epochs at 320px.

All figures above come from a split verified free of duplicate leakage — see [Finding and fixing a train/test leak](#finding-and-fixing-a-traintest-leak).

Mean softmax confidence on correct predictions: **0.953**; on incorrect ones: **0.667**.

<!-- /RESULTS -->

---

## Limitations

- **NEU-DET has no defect-free class.** Every one of the 1 800 images contains a
  defect, so the classifier can only answer "which of these six", never "this
  plate is clean". A confident classification therefore always maps to FAIL, and
  a PASS verdict can only come from the detector finding no regions. A real
  deployment needs a seventh `good` class (or a one-class anomaly model) trained
  on defect-free surfaces from the actual line — this is the single biggest gap
  between this project and something a mill could install.
- Trained on one benchmark dataset (hot-rolled strip). Transfer to a different
  mill, lighting rig, or camera would require recalibration and new labels.
  High benchmark accuracy is not evidence of that transfer.
- The classifier predicts one class per image; genuinely co-occurring defects
  need a multi-label head.
- Severity thresholds (critical ≥ 15% area or ≥ 5 regions) are an engineering
  placeholder, not a customer acceptance spec.
- Latency is measured on a single image on CPU/MPS. True line-rate throughput
  would need batching, a GPU or an exported ONNX/TensorRT model, and a camera
  trigger integration that is out of scope here.

---

## Tests

```bash
python -m pytest tests/ -v
```

20 tests covering the parts where a silent bug would quietly corrupt results:
class inference from paths, per-class split determinism and coverage,
near-duplicate clustering (including transitivity and the guarantee that a
cluster never spans splits), VOC→YOLO coordinate maths (clamping, stale-XML
dimensions), and the severity decision bands.

CI additionally runs the whole pipeline end to end on synthetic data and gates on
`scripts/check_leakage.py`, so a regression in the splitter fails the build rather
than quietly inflating the reported metrics.

---

## Dataset citation

K. Song and Y. Yan, "A noise robust method based on completed local binary
patterns for hot-rolled steel strip surface defects," *Applied Surface Science*,
2013. NEU surface defect database, Northeastern University.
