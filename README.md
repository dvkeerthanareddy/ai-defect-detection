# AI-Based Defect Detection in Manufacturing

Automated surface-defect inspection for iron and steel production. The system
replaces manual visual inspection of rolled steel with a computer-vision
pipeline that **classifies** the defect type, **localises** it with bounding
boxes, and folds both into an auditable **PASS / FAIL / REVIEW** decision —
delivered as a **role-based web platform** with a human reviewer in the loop.

Built on the NEU-DET benchmark (Northeastern University surface defect
database): 1 800 grayscale images of hot-rolled steel strip across six defect
categories.

| | |
|---|---|
| **Classification** | 98.52% accuracy · 0.9853 macro-F1 (held-out, leak-free split) |
| **Detection** | 0.756 mAP@50 · 0.419 mAP@50-95 (YOLOv8n) |
| **Platform** | FastAPI · 3 roles · human review workflow · audit log · CSV export |
| **Tests** | 53 passing (ML pipeline, decision bands, access control, integration) |

---

## Two ways to run it

**1. The web platform** — the product: sign-in, role-based access, inspection
history, QA review, reports.

```bash
python -m web.seed                      # create schema + demo accounts
uvicorn web.main:app --reload           # http://127.0.0.1:8000
```

**2. The Streamlit console** — an internal tool for ML work: model debugging,
confusion matrices, threshold sweeps. No auth, not the product.

```bash
streamlit run app/app.py
```

---

## The problem

Steel surface quality is still judged largely by eye. Manual inspection is slow,
inconsistent between shifts and inspectors, and cannot keep pace with line speed.
The failure mode is rarely that nobody looked — it is that two inspectors
disagree, that a marginal coil is judged differently at 3 a.m. than at noon, and
that no record survives to explain the decision afterwards.

The objective here is not to replace the quality engineer. It is to do the
repetitive looking automatically, and to hand the engineer the ambiguous cases
with the evidence already assembled.

---

## How it works

```
Steel surface image
        ↓
Image preprocessing          resize + ImageNet normalisation
        ↓
ResNet18 classification      what is the defect?
        ↓
YOLOv8 localisation          where is the defect?
        ↓
Confidence check             high / medium / low band
        ↓
PASS / FAIL / REVIEW         + severity, + recorded reason
        ↓
FastAPI dashboard            image, boxes, confidence, analytics
        ↓
Quality engineer review      confirm or overturn
```

**1 · Image input** — an operator uploads one surface image or a shift batch.
Files are validated by *decoding* them, not by trusting the extension, and stored
under a generated name so a client filename can never influence the path on disk.

**2 · Preprocessing** — converted to RGB, resized to 224×224 for the classifier
and 320px for the detector, then normalised with ImageNet mean/std. The
normalisation matters: the backbone was pretrained on those statistics, so
matching them is what makes transfer learning work on 1 800 images.

**3 · Classification — ResNet18** — answers *what* the defect is across the six
NEU-DET categories. Pretrained on ImageNet and fine-tuned in two stages: the new
head trains alone first so its random weights don't corrupt good features, then
the whole network fine-tunes at a low learning rate.

**4 · Localisation — YOLOv8** — answers *where* it is, drawing a box around each
region. This is what lets an operator verify the call rather than trust a label,
and what lets the mill trace a defect to a position on the coil.

**5 · Confidence check** — the system does **not** accept every prediction. The
classifier's confidence falls into one of three bands, and only the top band is
acted on without a human.

**6 · Verdict** — PASS / FAIL / REVIEW with a severity band, and the reason
recorded in plain language alongside it.

**7 · Dashboard** — the FastAPI app shows the image, the boxes, the predicted
defect, the confidence, the verdict, and plant-wide analytics.

**8 · Quality engineer review** — a QA Manager confirms or overturns. The model's
call is kept beside the human's, so disagreement stays measurable.

---

## The decision layer

| Band | Range | Action | Why |
|---|---|---|---|
| **high** | ≥ 0.85 | **FAIL** | The model is sure *which* defect it sees — act automatically |
| **medium** | 0.60 – 0.85 | **REVIEW** | Plausible, not certain. A human decides |
| **low** | < 0.60 | **REVIEW** | Low confidence means *unknown*, not defective |

**The direction of this mapping is the whole point.** High confidence is evidence
*of a defect*, so it maps to FAIL — not PASS. Low confidence means the model
could not read the surface, so it escalates rather than auto-rejecting. Wiring it
the other way round would reject every plate the model simply failed to
interpret, which is the opposite of what a human-in-the-loop system is for.

**Why PASS is the hard verdict.** A drawn box is positive evidence of a defect, so
FAIL is easy to justify. Proving a surface is *clean* requires evidence of
absence, and NEU-DET contains none — all 1 800 images have a defect. So PASS is
reachable only when the detector runs and finds no region. Adding a `good` class
from real plant images is the highest-value next step, and the pipeline already
supports it: set `inference.defect_free_class: good` in
[configs/config.yaml](configs/config.yaml) and a confident defect-free prediction
will PASS on its own.

The logic lives in one tested pure function,
[`decide_verdict`](src/predict.py) — not scattered through the UI.

---

## Why two models

| Stage | Model | Question it answers |
|---|---|---|
| Classification | ResNet18, ImageNet-pretrained, fine-tuned | *Which* defect is on this surface? |
| Localisation | YOLOv8n | *Where* is it, and how many regions? |
| Decision | Rule layer over both | PASS / FAIL / REVIEW + severity band |

The measured per-class detection quality justifies running both:

| Defect | Detection mAP@50 |
|---|---|
| `patches` | 0.923 |
| `scratches` | 0.913 |
| `inclusion` | 0.855 |
| `pitted_surface` | 0.773 |
| `rolled-in_scale` | 0.679 |
| **`crazing`** | **0.394** |

`crazing` is a crack network across the whole surface — there is no tight box to
draw, and the detector nearly fails on it while the classifier identifies it at
95%+ confidence. When a defect is classified but not localised the severity is
reported as `unlocalised` rather than `none`, so "FAIL / severity: none" never
reads as a contradiction.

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

## The web platform

```bash
python -m web.seed                      # schema + one account per role
uvicorn web.main:app --reload
```

Demo accounts (development only — the login page hides them when
`APP_ENV=production`):

| Username | Password | Role | Can |
|---|---|---|---|
| `operator` | `Operate!2345` | Operator | Run inspections, see **only their own** |
| `qa.manager` | `Review!2345` | QA Manager | See all, **review/overturn verdicts**, reports |
| `admin` | `Admin!2345` | Administrator | Everything, plus users and the audit log |

### Modules

| Module | Access | What it does |
|---|---|---|
| Public site | anyone | Company home, capabilities, defect catalogue, honest limitations |
| Dashboard | all roles | KPIs, verdict mix, defect distribution, review queue — scoped by role |
| Inspection | all roles | Single or batch upload → classify, localise, verdict, severity |
| History | all roles | Filterable log; Operators see only their own rows |
| Review | QA Manager+ | Confirm or overturn a verdict, with notes |
| Reports | QA Manager+ | Reject rate, reviewer agreement, daily trend, per-operator throughput, CSV export |
| Users | Admin | Create accounts, change roles, disable, reset passwords |
| Audit log | Admin | Append-only trail of every security-relevant action |

### Security model

- **bcrypt** password hashing (cost 12). An unknown username still runs a hash
  comparison against a dummy digest, so login timing cannot be used to enumerate
  accounts.
- **Signed session cookies** carrying only a user id — never the role. The role is
  re-read from the database on every request, so a demotion or deactivation takes
  effect on the next click rather than when the cookie expires.
- **Authorisation lives on the route**, as a FastAPI dependency — not in the
  template. Hiding a button is not a permission check, and there is a test that
  posts the review form directly as an Operator to prove the server refuses it.
- **Uploads are not on a static mount.** Images are served through a route that
  repeats the same ownership check as the page, so a guessed filename leaks
  nothing.
- Accounts are **disabled, never deleted**, so inspections keep an author and the
  audit trail stays intact. The last active administrator cannot be demoted or
  disabled, and no admin can demote themselves.

### One thing worth calling out

Ultralytics monkey-patches `PIL.Image.open` so that **any** failure triggers
`check_requirements("pi-heif")` — a pip install at runtime. Acceptable in a
training script; in a web server it means a malformed upload triggers an outbound
network call and tries to mutate the environment, and the clean
`UnidentifiedImageError` you want to turn into a 400 arrives as
`ModuleNotFoundError`. `web/services/inference.py` deliberately calls the
unpatched opener, and a test pins that behaviour.

---

## The Streamlit console (internal ML tool)

Kept alongside the platform for model work rather than as the product:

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
web/
  config.py                settings from the environment, production guard rails
  models.py                User, Batch, Inspection, AuditLog
  database.py              engine, session, SQLite pragmas
  security.py              bcrypt hashing, sessions, RBAC dependencies, audit
  templating.py            Jinja2 environment, filters, asset fingerprinting
  main.py                  app factory, middleware, error pages
  seed.py                  schema + demo accounts
  routers/                 public, auth, dashboard, inspection, reports, admin
  services/inference.py    process-wide model wrapper, upload validation
  templates/ static/       server-rendered pages, hand-written CSS, vanilla JS
app/app.py                 Streamlit console (internal ML tool)
tests/
  test_pipeline.py         split, duplicate clustering, VOC->YOLO, severity
  test_web_access.py       authentication and the role matrix
  test_web_inspection.py   real images through the real models over HTTP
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
| mAP@50 | **0.7560** |
| mAP@50-95 | **0.4189** |
| Precision | 0.6964 |
| Recall | 0.6960 |

| Defect class | mAP@50 |
|---|---|
| `crazing` | 0.394 |
| `inclusion` | 0.855 |
| `patches` | 0.923 |
| `pitted_surface` | 0.772 |
| `rolled-in_scale` | 0.678 |
| `scratches` | 0.913 |

Base weights `yolov8n.pt`, 50 epochs at 320px.

All figures above come from a split verified free of duplicate leakage — see [Finding and fixing a train/test leak](#finding-and-fixing-a-traintest-leak).

Mean softmax confidence on correct predictions: **0.953**; on incorrect ones: **0.667**.

<!-- /RESULTS -->

---

## Technologies used

| Technology | Role in this project |
|---|---|
| **Python 3.9** | Primary language for the pipeline, the models and the web app |
| **PyTorch** | Training and inference for the classification model |
| **ResNet18** | Pretrained CNN, fine-tuned to predict the defect category |
| **torchvision** | Backbone weights and the augmentation / normalisation pipeline |
| **Ultralytics YOLOv8** | Object detection — locates the defect within the image |
| **scikit-learn** | Macro-F1, confusion matrix, per-class precision/recall |
| **Pillow / OpenCV** | Image decoding, resizing, annotated overlays |
| **FastAPI** | Backend web application and routing |
| **Jinja2** | Server-rendered pages — one template layer, no separate frontend build |
| **SQLAlchemy + SQLite** | Users, inspection records, batches and the audit log |
| **bcrypt** | Password hashing (cost 12), never plaintext |
| **RBAC** | Three roles — Operator, QA Manager, Admin — enforced as route dependencies |
| **Matplotlib / Seaborn** | Evaluation figures: confusion matrix, training curves |
| **Streamlit** | Internal ML debugging console, kept separate from the product |
| **pytest** | 53 tests across the pipeline, access control and integration |
| **GitHub Actions** | CI: tests, a synthetic end-to-end run, and a data-leakage gate |

---

## Real-world benefits

- **Reduces manual inspection effort** — the repetitive looking is automated; the
  engineer's attention goes to the cases that are genuinely ambiguous.
- **Improves consistency** — the same surface receives the same verdict at 3 a.m.
  as at noon, because the threshold is a number rather than a judgement.
- **Supports rather than replaces engineers** — low-confidence predictions are
  escalated, not guessed. The system is designed to abstain.
- **Creates an audit trail** — every inspection retains the image, the model
  output, the confidence, the verdict reason, the reviewer's identity and the
  timestamp. A decision can be explained months later.
- **Surfaces model drift early** — reviewer agreement is tracked, so a model
  degrading against real production surfaces is visible before the reject rate
  moves.
- **Traceability to the coil** — bounding boxes mean a defect maps to a physical
  position, not just a label on a file.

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
pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

**53 tests** in three groups:

- **`test_pipeline.py` (30)** — the parts where a silent bug would quietly corrupt
  results: class inference from paths, per-class split determinism and coverage,
  near-duplicate clustering (including transitivity and the guarantee that a
  cluster never spans splits), VOC→YOLO coordinate maths (clamping, stale-XML
  dimensions), the severity bands, and the three-band verdict mapping — including an explicit
  test that low confidence escalates to REVIEW rather than auto-rejecting.
- **`test_web_access.py` (16)** — the security properties: anonymous redirects, the
  full role × route matrix, an Operator refused another Operator's inspection *and*
  its image, an Operator refused the review endpoint even when posting directly,
  role changes and deactivation applying to a live session, open-redirect blocking,
  and the last-admin guard rails.
- **`test_web_inspection.py` (7)** — real NEU-DET images through the real models
  over HTTP: correct classification, persistence under a generated filename, batch
  grouping, the unlocalised-texture-defect case, malformed-upload rejection, and a
  review → CSV-export round trip. Skips automatically without trained weights.

CI additionally runs the whole pipeline end to end on synthetic data and gates on
`scripts/check_leakage.py`, so a regression in the splitter fails the build rather
than quietly inflating the reported metrics.

---

## Dataset citation

K. Song and Y. Yan, "A noise robust method based on completed local binary
patterns for hot-rolled steel strip surface defects," *Applied Surface Science*,
2013. NEU surface defect database, Northeastern University.
