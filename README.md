# AI-Based Defect Detection in Manufacturing

Automated surface-defect inspection for iron and steel production. The system
replaces manual visual inspection of rolled steel with a computer-vision
pipeline that **classifies** the defect type, **localises** it with bounding
boxes, and folds both into an auditable **PASS / FAIL / REVIEW** decision —
delivered as a **role-based web platform** with a human reviewer in the loop.

Trained on three industrial corpora — **NEU-DET** (1,800 hot-rolled strip crops),
**GC10-DET** (2,312 full sheet-metal plates) and **MT-Defect** (1,344 sintered
magnetic tiles, including 952 verified defect-free) — giving **20 defect
categories plus a defect-free class** across four process stages, and a size range
from 200×200 crops to 2048×1000 plates where a defect can be a few pixels across.

The third corpus is a different *product*, deliberately: pressed ferrite with its
own optics, lighting and failure physics is the honest test of whether the pipeline
generalises or has quietly been tuned to steel.

| | |
|---|---|
| **Defect categories** | 20 + defect-free, across 4 process stages, from 3 industrial datasets |
| **Classification** | 0.883 macro-F1 · 87.6% exact match (21 classes, multi-label, held-out) |
| **Original 6 classes** | 97.0% top-1 · 0.977 macro-F1 — *unchanged* after adding 15 more |
| **Defect-free** | 0.956 F1 — the model certifies a clean surface, not just rejects |
| **Detection** | YOLOv8n at 640px *(21-class retrain in progress)* |
| **Platform** | FastAPI · 3 roles, 3 distinct workspaces · review workflow · audit log |
| **Tests** | 64 passing (pipeline, decision bands, disposition rules, access control, integration) |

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
and 640px for the detector, then normalised with ImageNet mean/std. The
normalisation matters: the backbone was pretrained on those statistics, so
matching them is what makes transfer learning work on a few thousand images.
The detector also trains **multi-scale**, varying resolution per batch — one
fixed size cannot suit both a 200px crop and a punching hole occupying a fraction
of a 2048px plate.

**3 · Classification — ResNet18** — answers *what* the defect is across all 15
categories. Pretrained on ImageNet and fine-tuned in two stages: the new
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
absence, and neither corpus contains any: every one of the 4,112 training images
has a defect. So PASS is reachable only when the detector runs and finds no
region. Adding a `good` class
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

Per-class detection quality varies sharply, and that variation is the argument
for running both models. Across the classes, sharply bounded defects score
around **0.90-0.93 mAP@50** (`punching_hole` 0.929, `scratches` 0.918, `patches`
0.911, `crescent_gap` 0.904) while diffuse ones collapse: `crazing` reaches
**0.373** and `silk_spot` **0.405**. The detector nearly fails on a crack network
spread across the whole surface — there is no tight box to draw — yet the
classifier identifies the same image above 95% confidence.

The two weakest classes are weak for a different reason: `crease` (**0.139**) and
`rolled_pit` (**0.208**) have only 7 and 6 test images respectively. Those figures
are reported rather than suppressed, but they are estimates from a handful of
images and should not be read as a stable measurement.

Current per-class figures are published on the platform's **How it works** page,
read directly from `reports/metrics/detector_metrics.json` rather than
transcribed, so they cannot go stale after a retrain.

When a defect is classified but not localised, severity is reported as
`unlocalised` rather than `none` — so "FAIL / severity: none" never reads as a
contradiction.

A classifier alone returns a label with no location, so an operator cannot
verify the call and the mill cannot map a defect back to a position on the coil.
A detector alone is noisier on whole-surface texture defects such as crazing,
where there is no single tight box to draw. Running both and reconciling them in
one decision layer is more useful than either alone.

### One surface, several defects

The classifier has a **sigmoid head**, not a softmax one: each class is an
independent present/absent decision, so a single image can be
reported as carrying several defect types at once.

That is not a hypothetical. Of the 4 104 annotated images in the combined corpus,
**608 (14.8%) carry more than one distinct defect class**, up to four on one
surface. The most common pairings are `punching_hole + weld_line` (180 images),
`weld_line + crescent_gap` (129) and `inclusion + scratches` (49) — a weld seam is
where several faults tend to appear together.

A softmax model is structurally unable to report this. Its scores compete, so a
second-place 0.3 means "probably not this", never "also this", and the record ends
up naming one cause where there were two. Every inspection therefore stores the
full set:

```
Defect types on this surface                     2 found
  Inclusion    3 regions   98.6%   classifier + detector
  Scratches    1 region    97.8%   classifier + detector
```

Each entry carries its evidence — `detector` for a drawn box, `classifier` for a
score above threshold, `both` when the two models corroborate each other. The set
flows through to the detail page, the CSV and JSON exports, the printable report,
and the plant-wide defect distribution, which counts **per defect type** rather
than per plate. Counting per plate is how a recurring second fault stays invisible
in the numbers.

The trade is measured, not assumed: the multi-label model is about 3 points worse
at naming a single class (88.1% vs 91.1% top-1) and in exchange reports every
defect present, reaching **0.9008 macro-F1** on the multi-label task. The previous
single-label checkpoint is kept at `models/classifier_singlelabel.pt`.

**The REVIEW verdict is the point.** `argmax` always returns a class, even when
the model is unsure. Predictions below a configured confidence threshold are
routed to a human instead of being auto-classified — in manufacturing the
expensive failure is a confidently wrong call, not an abstention.

---

## Defect categories

Twenty defect categories drawn from three industrial corpora, grouped by the
process stage each belongs to, plus a twenty-first class that marks a surface as
verified clean.

**Rolled strip surface** — NEU-DET, 200×200 crops

| Class | What it is |
|---|---|
| `crazing` | Fine network of surface cracks, usually thermal stress |
| `inclusion` | Non-metallic material or foreign matter rolled into the surface |
| `patches` | Irregular discoloured regions from uneven oxide or coating |
| `pitted_surface` | Clusters of small cavities, typically corrosion related |
| `rolled-in_scale` | Oxide scale pressed into the strip during rolling |
| `scratches` | Linear mechanical damage from handling or tooling |

**Sheet forming and handling** — GC10-DET, 2048×1000 full plates

| Class | What it is |
|---|---|
| `punching_hole` | Hole punched through the sheet by a press misfeed |
| `weld_line` | Seam where two coils were joined before processing |
| `crescent_gap` | Crescent-shaped loss of material at the strip edge |
| `crease` | Fold mark from mishandling or uneven coiling |
| `waist_folding` | Transverse fold across the width of the strip |
| `rolled_pit` | Depression pressed in by debris carried on a roll |

**Surface contamination** — GC10-DET

| Class | What it is |
|---|---|
| `water_spot` | Residual water marks after cooling or rinsing |
| `oil_spot` | Lubricant or hydraulic oil contamination |
| `silk_spot` | Fine silk-like streaking from uneven rolling |

**Sintered component** — MT-Defect, pressed ferrite magnetic tiles

| Class | What it is |
|---|---|
| `blowhole` | Gas porosity from air trapped in the powder during pressing |
| `break` | Fracture from mechanical overload in pressing or handling |
| `crack` | Stress cracking from too fast a kiln ramp |
| `fray` | Edge chipping from a worn grinding wheel |
| `uneven_grind` | Non-uniform material removal from wheel wear or fixture play |

**Not a defect**

| Class | What it is |
|---|---|
| `defect_free` | A surface positively recognised as clean, not merely one where nothing was found |

`defect_free` is the class that lets the system *certify* material rather than only
reject it. Its scope is narrow and stated wherever it appears: the only verified
clean surfaces in the corpus are magnetic tiles, so a confident `defect_free`
certifies a tile. A clean steel strip still reaches PASS the older way — the
detector finds no region and no confident classification contradicts it.

Because the head is sigmoid, the model can score one surface as both clean *and*
cracked. That contradiction is escalated to a human rather than resolved by
believing the larger number, which would release defective material whenever
"clean" happened to edge ahead.

### Combining three datasets

The corpora use different vocabularies, so `configs/config.yaml` carries an
`aliases` map per dataset. GC10-DET labels everything in pinyin (`1_chongkong`,
`2_hanfeng`) and files images in numbered folders; both spellings map onto the
shared taxonomy, and its `7_yiwu` (foreign object) **merges into** the existing
`inclusion` class rather than becoming a sixteenth near-duplicate.

Two quirks in the source data are handled rather than ignored: it ships both
`10_yaozhe` and `10_yaozhed` for waist folding (a typo, aliased to one class), and
one annotation carries the malformed label `d`, reported as `unknown_class:d`
rather than silently dropped.

MT-Defect brought a third trap. It ships each surface as `x.jpg` with its
segmentation mask `x.png` **in the same folder**, and a file scan cannot tell them
apart — every class count silently doubled and the model began training on binary
blobs. Dataset entries now take an `exclude` list, and `scripts/prepare_mt_defect.py`
converts those masks into Pascal VOC boxes so the detector gains the five new
classes rather than losing them. One connected mask region becomes one box: a tile
with four blowholes trains four small targets, not one box spanning the cluster.

Defect-free tiles get an annotation with **no objects**, which YOLO reads as a
background image — training on verified-clean product is what stops a detector
inventing regions on good plate. They are capped at 10% of the training set, since
952 empty images against ~1,800 annotated ones would bias it towards predicting
nothing; the surplus is reported, never silently dropped.

```
5,456 images · 8,216 boxes · 21 classes · 3 datasets
```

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

## From a detection to a decision

A classifier that says `silk_spot, 0.91` has solved a computer-vision problem, not
a manufacturer's. These are the complaints that separate the two, and what each one
is answered with. The mapping lives in `web/knowledge.py`, so it is executable
rather than a slide.

| What a plant actually says | What the system does about it |
|---|---|
| *"It tells me what, never why."* | Every finding carries the upstream process step that produces it and the team that owns it. A punching hole routes to press tooling; an oil spot to mill lubrication. |
| *"A verdict isn't a decision."* | Each inspection resolves to **release / downgrade / rework / scrap / hold**. FAIL spans a water mark that can still be sold at a lower grade and a crack that goes back to melt — orders of magnitude apart in cost. |
| *"We find out it was systemic after scrapping a week of product."* | Each defect type is compared against **its own** recent baseline. A type climbing against its own history is surfaced with the owning team and the first thing to check. |
| *"Two defects on one plate get logged as one."* | The sigmoid head reports every type present; roughly 15% of real surfaces carry more than one. Plant defect distributions count **per type**, not per plate. |
| *"It can only reject, never certify."* | `defect_free` lets the classifier positively assert a clean surface. Scope is stated plainly — see the class table above. |
| *"I can't prove to a customer what we shipped."* | Every disposition is derived from stored fields and reproducible from the audit record months later. |

**Disposition rules.** Anything the models cannot settle confidently is held, never
disposed of automatically. Any *structural* defect — crazing, inclusion, crack,
break, blowhole, crease, waist folding — is scrapped regardless of how little of
the surface it covers, because a crack does not become safe by being small. Purely
cosmetic defects are downgraded when light and reworked when extensive enough that
reprocessing beats losing the grade.

**Cause attributions are a starting hypothesis, not a diagnosis.** They are the
standard causes for each class in steel rolling, sheet forming and ferrite
pressing; the same mark can have more than one cause, and only the plant knows its
own line. The UI says so wherever this data appears.

---

## The web platform

```bash
python -m web.seed                      # schema + one account per role
uvicorn web.main:app --reload
```

A fresh database has three accounts and no inspections, so every analytics panel
renders its empty state. To fill them:

```bash
python scripts/seed_demo_inspections.py --count 110 --days 14
```

The **predictions are real** — each row is the trained models run over a held-out
*test* image, never a training one. The **timestamps and reviews are synthetic**,
spread backwards so the trend and queue-ageing panels have a shape. Every seeded
row is tagged `[seeded demo data]`, the script refuses to run when
`APP_ENV=production`, and `--purge` removes exactly the rows it created.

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
| Dashboard | all roles | A different analytical view per role — see below |
| Inspection | all roles | Single or batch upload → classify, localise, verdict, severity |
| History | all roles | Filterable log; Operators see only their own rows |
| Review | QA Manager+ | Confirm or overturn a verdict, with notes |
| Reports | QA Manager+ | Reject rate, reviewer agreement, daily trend, per-operator throughput, defect co-occurrence, CSV/JSON export |
| Users | Admin | Create accounts, change roles, disable, reset passwords |
| Audit log | Admin | Append-only trail of every security-relevant action |

### Comparing the model's work

The detail page stacks the original and the annotated image in one frame with a
draggable split, rather than offering two tabs. Verifying a box means checking it
sits on the *actual* defect, and tabs make a reviewer flip back and forth and judge
alignment from memory.

The control is a native `<input type="range">` stretched over the frame and made
transparent, so keyboard (arrows / Home / End), touch and assistive technology all
work without any bespoke handling. The clipped layer is resized to the frame in JS
because a responsive reflow would otherwise let the two images drift apart — and
the boxes drifting off the defect is exactly what the reviewer is checking.

### Three roles, three dashboards

The three roles do not share a dashboard with sections hidden. Each arrives with a
different question, so each gets its own layout, its own queries, and its own
analytics:

| Role | The question on arrival | What the dashboard answers it with |
|---|---|---|
| **Operator** | *How is my shift going?* | Hourly throughput for the last 12 hours; personal defect rate **against the plant average over the same window**, because a rate in isolation is unreadable; defect types found; what is still with QA |
| **QA Manager** | *Is the plant trending badly, and what needs me?* | Overturns split into **escapes** (model passed it, a human failed it) and **false rejects** — two failures with very different costs that a single "agreement" figure averages away; 14-day trend; queue **ageing** buckets; confidence-band mix as an automation rate; defect co-occurrence |
| **Admin** | *Is the system healthy, and who is using it?* | Latency **percentiles** (p50/p95/max, not a mean — inference time is right-skewed); storage used; failed sign-ins by hour, where the *shape* separates a brute-force attempt from a forgotten password; audit action mix; volume per user |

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
  per_dataset_metrics.py   scores each source corpus separately
  prepare_mt_defect.py     MT-Defect segmentation masks -> VOC bounding boxes
  make_showcase.py         real before/after pairs for every class
  render_results.py        writes measured metrics into this README
  seed_demo_inspections.py demo history so the analytics panels have data
  detach.py                double-fork process detachment (macOS has no setsid)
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

The audit exits non-zero when it finds leakage, so it works as a CI gate.

**The work paid for itself when the second dataset arrived.** GC10-DET is
consecutive frames off a production line, so the combined corpus holds
**15,467 near-duplicate pairs** — up from 18 — and not one spans a split. A
per-image split on this data would have leaked badly enough to make any reported
accuracy meaningless.

All metrics below come from the leak-free split.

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

### By source dataset

| Dataset | Classes | Images | Top-1 | Macro F1 | Labelled defect found |
|---|---|---|---|---|---|
| **GC10-DET** | 10 | 370 | 82.4% | 0.769 | 89.7% |
| **MT-Defect** | 6 | 202 | 93.6% | 0.878 | 92.6% |
| **NEU-DET** | 6 | 302 | 97.0% | 0.977 | 99.0% |
| Combined | 21 | 797 | 89.5% | 0.849 | 93.3% |

*Top-1* compares the single highest-scoring class against each image's primary folder label. On a surface carrying two defects that undercounts the model — the strongest score may name the *other* defect, which is genuinely present. **Labelled defect found** is the fairer column: how often the labelled defect appears anywhere in the predicted set.

Predictions landing in *another* dataset's class set: **9/797** (1.1%) — the model is not conflating the corpora.

### Multi-label classification — held-out test split (797 images)

The classifier has a **sigmoid head**: each of the 21 classes is an independent present/absent decision, so one image can be reported as carrying several defects (threshold 0.5).

| Metric | Value |
|---|---|
| Macro F1 | **0.8828** |
| Micro F1 | **0.9261** |
| Exact-match accuracy | **0.8758** (all 21 decisions correct) |
| Hamming loss | 0.0079 |
| Macro precision | 0.9170 |
| Macro recall | 0.8632 |
| Defects per image (true / predicted) | 1.134 / 1.107 |
| Multi-defect images (true / predicted) | 97 / 97 |

| Defect class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| `crazing` | 1.000 | 1.000 | 1.000 | 45 |
| `inclusion` | 0.921 | 0.921 | 0.921 | 89 |
| `patches` | 0.946 | 1.000 | 0.972 | 52 |
| `pitted_surface` | 1.000 | 1.000 | 1.000 | 45 |
| `rolled-in_scale` | 1.000 | 1.000 | 1.000 | 45 |
| `scratches` | 1.000 | 1.000 | 1.000 | 45 |
| `punching_hole` | 0.926 | 0.980 | 0.952 | 51 |
| `weld_line` | 0.950 | 0.974 | 0.962 | 78 |
| `crescent_gap` | 0.933 | 0.849 | 0.889 | 33 |
| `water_spot` | 0.868 | 0.673 | 0.759 | 49 |
| `oil_spot` | 0.964 | 0.750 | 0.844 | 36 |
| `silk_spot` | 0.911 | 0.828 | 0.868 | 99 |
| `rolled_pit` | 0.571 | 0.667 | 0.615 | 6 |
| `crease` | 0.833 | 0.714 | 0.769 | 7 |
| `waist_folding` | 0.913 | 0.955 | 0.933 | 22 |
| `blowhole` | 1.000 | 1.000 | 1.000 | 17 |
| `break` | 0.875 | 0.583 | 0.700 | 12 |
| `crack` | 0.800 | 1.000 | 0.889 | 8 |
| `fray` | 1.000 | 0.600 | 0.750 | 5 |
| `uneven_grind` | 0.917 | 0.647 | 0.759 | 17 |
| `defect_free` | 0.928 | 0.986 | 0.956 | 143 |

Trained in **24.7 minutes** on Apple Silicon (MPS) — resnet18, 21 epochs run (best at epoch 15, early stopping on validation macro-F1).

All figures above come from a split verified free of duplicate leakage — see [Finding and fixing a train/test leak](#finding-and-fixing-a-traintest-leak).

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

- **Defect-free certification covers one product line, not all of them.** The
  corpus now holds 952 verified clean magnetic tiles, so `defect_free` lets the
  classifier positively certify *that* surface. There are still no clean steel
  images: a clean strip reaches PASS only by the older route, the detector finding
  no region with nothing confident contradicting it. Closing this for steel needs
  clean images from the actual line, which is a data problem, not a model one.
- **Thin classes are thin.** `rolled_pit` has 31 images total and 4 in the test
  split; `crease` has 53; `fray` has 32. Their per-class scores are barely
  measurements — an F1 computed over four images is an estimate with enormous error
  bars, and it is reported rather than suppressed only because hiding a weak class
  is worse. These need more data, not more epochs.
- **`weld_line` and `crescent_gap` are genuinely confusable** — both are
  edge-geometry defects, and they are the pair most often called as each other.
  The multi-label head improved this markedly (a surface can now be reported as
  carrying both, which is often the truth), but `crescent_gap` recall still trails
  its precision.
- **Three benchmarks, not your line.** Adding a third corpus on a different
  product is evidence the pipeline generalises across optics and defect physics.
  It is still not evidence of transfer to *your* lighting, cameras or grades.
- **The clean/defective contradiction is escalated, not solved.** A sigmoid head
  can score one surface as both defect-free and cracked. That routes to a human,
  which is the safe behaviour, but it is a workaround for a model that should not
  produce the contradiction in the first place.
- **Class imbalance is severe.** `defect_free` has 952 images against
  `rolled_pit`'s 31 — a 31:1 spread. Weighted sampling and macro-F1 early stopping
  compensate; they do not make the tail classes reliable.
- **Severity thresholds are an engineering placeholder**, not a customer
  acceptance spec.
- **Latency is single-image** on CPU/MPS. Line-rate throughput needs batching and
  an exported runtime.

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
