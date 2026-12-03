# construction-progress-tracker

Track construction progress from site photos: reject unusable uploads, compare each capture with the
previous one, and turn the evidence into an explained, approximate percent complete with HTML/PDF
reports.

![CI](https://github.com/nirbhaybhirangi/construction-progress-tracker/actions/workflows/ci.yml/badge.svg)
![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

## Overview

Site progress is still mostly tracked by walking the site and writing reports by hand. Our paper
(Vayadande et al., GIJET 2025, see [Citation](#citation)) proposed a hybrid system: OpenCV
pre-processing and rule-based image comparison, CNN stage classification (VGG16/ResNet50) and YOLOv8
element detection, served through a Django web app.

The paper described that system as a concept. Its results section states that its figures come
from theoretical expectations and simulated datasets. **This repository is the first working
implementation of the framework proposed in the paper.** The paper's projected or simulated figures
are not reproduced here as results. Every number below was produced by running this code.

The rule-based part (validation, alignment, SSIM, edge density, template matching, rules, reports,
notifications, web app) works today without any trained model. The CNN and YOLOv8 components are
fully implemented, with training and evaluation scripts, but they need a labelled dataset and a
training run before they can be used (see [Implementation status](#implementation-status)).

## Key features

- **Upload validation:** z-score normalisation (eq. 2), blur rejection by variance of the
  Laplacian (eqs. 3-4) and a brightness range check. A rejected upload gets a "Please upload a
  clearer image" message with the reason. All thresholds are configurable.
- **Comparison with the previous capture:** ORB features with a RANSAC homography (ECC fallback,
  then no alignment with a warning), SSIM implemented from eq. 5 and checked against scikit-image
  in the tests, Canny edge density, grid template matching, and a change heatmap with boxes around
  changed regions.
- **Rules engine:** stage order, stage shares, expected elements per stage, and weights for new
  elements and change magnitude, all in a readable `configs/rules.yaml`. Every rule that fires
  writes its explanation into the report.
- **Decision step from the paper:** when progress is detected, a self-contained HTML report and a
  PDF are written. Otherwise the previous report stays current and a notifier runs (log/console,
  plus SMTP e-mail when configured).
- **Stage classifier:** VGG16 and ResNet50 with ImageNet weights and a new five-stage head,
  trained with the paper's augmentations and compared head-to-head. Optional `[ml]` extra.
- **Element detector:** YOLOv8 wrapper, training script, data YAML template, VOC-to-YOLO
  converter and a pre-labelling script for semi-automatic annotation in CVAT or Roboflow.
  Optional `[yolo]` extra.
- **Data tools:** manifest builder, 70/15/15 split grouped by site (no site appears in two
  splits; tested), and offline augmentation.
- **Django web app:** sites, uploads with an optional manual stage, a history timeline with a
  progress chart, and report pages. SQLite by default, PostgreSQL through `DATABASE_URL`.
- **Offline demo:** a procedurally rendered, clearly labelled **synthetic** site sequence runs the
  whole flow with no dataset, GPU or API key.

## Architecture

The flow follows Fig. 2 of the paper:

```mermaid
flowchart LR
    U([User uploads image]) --> P["Image pre-processing<br/>resize + z-score (eq. 2)<br/>blur: Var(Laplacian) &lt; T (eqs. 3-4)<br/>brightness check"]
    P --> V{Is the uploaded<br/>image valid?}
    V -- No --> R([Please upload a clearer image]) --> U
    V -- Yes --> A["Construction progress analysis<br/>stage: manual or VGG16/ResNet50<br/>elements: YOLOv8 (optional)<br/>align (ORB + RANSAC), SSIM (eq. 5),<br/>edge density, template matching"]
    A --> RU["Rules engine<br/>configs/rules.yaml<br/>approximate % complete"]
    RU --> D{Is progress made?<br/>comparison with<br/>the previous image}
    D -- Yes --> G[Generate analysis report<br/>HTML + PDF]
    D -- No --> N[Keep previous report<br/>and notify]
    G --> W([Display results:<br/>CLI or Django app])
    N --> W
```

- `cpt.preprocessing` validates and normalises each upload. A rejected image stops the flow.
- `cpt.comparison` warps the new capture onto the last accepted capture of the same site and
  measures change. No model is needed.
- `cpt.stage_classifier` and `cpt.element_detector` add the deep-learning evidence when weights
  are configured. Without weights the stage comes from the user, or from the previous capture.
- `cpt.rules` turns the evidence into a percentage and a progress / no-progress decision.
- `cpt.report` and `cpt.notify` implement both branches of the decision. `cpt.cli` and the Django
  app in `web/` are thin front ends over `cpt.pipeline`.

## Implementation status

| Component (paper) | Status |
|---|---|
| Upload validation: resize, z-score, Laplacian blur check, brightness check | Implemented, tested |
| Alignment (ORB + RANSAC, ECC fallback) | Implemented, tested |
| SSIM (eq. 5), edge density, template matching, change regions | Implemented, tested (SSIM matches scikit-image to 1e-6) |
| Rules engine and progress decision | Implemented, tested |
| HTML/PDF reports, log and e-mail notification | Implemented, tested (e-mail with a fake SMTP client) |
| Django web app (SQLite/PostgreSQL) | Implemented, tested with pytest-django |
| Dataset manifest, site-grouped 70/15/15 split, augmentation | Implemented, tested |
| VGG16 / ResNet50 stage classification | Implemented; **needs a labelled dataset and a training run** |
| YOLOv8 element detection, pre-labelling | Implemented; **needs a labelled dataset and a training run** |
| GAN-based class balancing (eq. 1) | Not implemented (roadmap) |

## Quickstart

```bash
git clone https://github.com/nirbhaybhirangi/construction-progress-tracker
cd construction-progress-tracker
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cpt demo            # offline: validation -> comparison -> rules -> reports, written to out/demo
```

Web app:

```bash
cd web
python manage.py migrate
python manage.py runserver        # http://127.0.0.1:8000: create a site, then upload photos
```

The images in `data/sample/synthetic_site_A/` work as uploads.

## Usage

```bash
# 1. Validation only (exit code 1 when rejected)
cpt validate data/sample/synthetic_site_A/synthetic_invalid_blurred.jpg

# 2. Compare two captures: writes aligned.jpg, heatmap.jpg, comparison.jpg and metrics.json
cpt compare data/sample/synthetic_site_A/synthetic_03_brickwork_partial.jpg \
            data/sample/synthetic_site_A/synthetic_04_brickwork.jpg --out out/compare

# 3. Full pipeline for one site; history is kept in out/sites/<site>/
cpt assess --site A --image data/sample/synthetic_site_A/synthetic_01_foundation.jpg --stage foundation
cpt assess --site A --image data/sample/synthetic_site_A/synthetic_02_framework.jpg --stage framework
cpt assess --site A --image data/sample/synthetic_site_A/synthetic_04_brickwork.jpg   # stage carried forward

# With trained weights (optional extras)
cpt assess --site A --image photo.jpg --classifier-weights runs/classifier/resnet50/best.pt \
           --detector-weights runs/detector/train/weights/best.pt
```

Python API:

```python
from cpt.pipeline import ProgressPipeline
from cpt.preprocessing import load_image

pipeline = ProgressPipeline()                      # no models: manual stage
result = pipeline.assess(load_image("photo.jpg"), site_id="A", image_name="photo.jpg",
                         manual_stage="brickwork").result
print(result.decision, result.estimate.percent)
```

Without classifier weights, the pipeline runs in one of three explicit modes. It uses the manual
stage when one is given. Otherwise it carries the previous capture's stage forward, with a warning.
With neither, it runs comparison only: it still decides progress / no progress but gives no
percentage.

### How the percentage is computed

Each stage owns a share of the project: foundation 15, framework 25, brickwork 25, plastering 20
and finishing 15 (0-15 %, 15-40 %, and so on). A capture in a new stage starts at the beginning of
its band, and a capture in the same stage starts from the previous estimate. Credit is then added
for newly detected expected elements (weight 0.4) and for changed area (weight 0.6, saturating at
25 % of the frame). With no detector, its weight moves to change. The result is capped at the end
of the band and never decreases. Example from the demo: framework, 8.87 % changed area,
15 + 1.0 x (0.0887 / 0.25) x 25 = 23.9 %.

## Configuration

Thresholds and rules live in `configs/pipeline.yaml` and `configs/rules.yaml`. Both mirror the code
defaults, and a test keeps them in sync. Environment variables (see `.env.example`):

| Variable | Purpose | Default |
|---|---|---|
| `CPT_CONFIG_DIR` | Folder with `pipeline.yaml` / `rules.yaml` | `./configs` if present |
| `CPT_CLASSIFIER_WEIGHTS` | Stage classifier checkpoint (`.pt`) | none: manual stage |
| `CPT_DETECTOR_WEIGHTS` | YOLOv8 weights (`.pt`) | none: no detector |
| `CPT_SMTP_HOST`, `CPT_SMTP_PORT`, `CPT_SMTP_USER`, `CPT_SMTP_PASSWORD`, `CPT_SMTP_FROM`, `CPT_SMTP_STARTTLS` | SMTP settings for notifications | e-mail disabled |
| `CPT_NOTIFY_EMAILS` | Comma-separated recipients | none |
| `DATABASE_URL` | Django database (PostgreSQL needs `pip install -e ".[postgres]"`) | SQLite `web/db.sqlite3` |
| `DJANGO_SECRET_KEY`, `DJANGO_DEBUG`, `DJANGO_ALLOWED_HOSTS` | Django deployment settings | development values |
| `CPT_MEDIA_ROOT` | Where uploads and reports are stored | `web/media` |

## Results

### Measured on the synthetic sequence

Reproduce with `cpt demo` (writes `out/demo/summary.md`). The data is **synthetic**: one
procedurally drawn site rendered at successive stages with a different camera pose, lighting and
noise per shot. The stage labels come from the renderer's manifest, because no classifier weights
are bundled. These numbers show that the pipeline works end to end. They say nothing about accuracy
on real photographs.

| capture | stage label | valid | Var(Lap) | brightness | SSIM | changed area | edge density change | decision | completion |
|---|---|---|---|---|---|---|---|---|---|
| synthetic_01_foundation.jpg | foundation | yes | 608.5 | 144.2 | - | - | - | baseline | 0.0% |
| synthetic_02_framework.jpg | framework | yes | 557.9 | 128.0 | 0.9322 | 8.87% | +0.0051 | progress | 23.9% |
| synthetic_03_brickwork_partial.jpg | brickwork | yes | 679.5 | 148.6 | 0.9665 | 3.56% | -0.0014 | progress | 43.6% |
| synthetic_04_brickwork.jpg | brickwork | yes | 890.2 | 134.9 | 0.9188 | 9.67% | +0.0002 | progress | 53.3% |
| synthetic_invalid_blurred.jpg | brickwork | no | 3.3 | 141.1 | - | - | - | rejected | - |
| synthetic_05_brickwork_revisit.jpg | brickwork | yes | 964.0 | 157.3 | 0.9934 | 0.00% | -0.0035 | no_progress | 53.3% |
| synthetic_06_plastering.jpg | plastering | yes | 545.8 | 144.4 | 0.8750 | 15.65% | -0.0408 | progress | 77.5% |
| synthetic_invalid_too_dark.jpg | plastering | no | 14.1 | 17.0 | - | - | - | rejected | - |
| synthetic_07_finishing.jpg | finishing | yes | 717.5 | 173.1 | 0.9255 | 4.86% | -0.0070 | progress | 87.9% |

What the run shows:

- Both deliberately bad frames are rejected. The blurred frame has a Laplacian variance of 3.3
  against T = 100. The dark frame has a mean brightness of 17.0, below 40, and is also below T.
- Every accepted pair was aligned with ORB + RANSAC.
- Frame 05 re-photographs frame 04 with a different pose and lighting and no construction
  change. It gives SSIM 0.9934 and 0 % changed area, so the system keeps the previous report and
  sends the notification.
- The completion estimate never decreases.

Real output of the brickwork step (previous capture, aligned current capture, change heatmap with
changed regions boxed):

![Synthetic demo: brick walls added](docs/synthetic_demo_brickwork_comparison.jpg)

Plastering step:

![Synthetic demo: walls plastered](docs/synthetic_demo_plastering_comparison.jpg)

### Stage classifier and element detector

Pending a training run on a labelled dataset. No accuracy, precision, recall, F1 or mAP figures are
reported, and the synthetic images must not be used for that: they are drawings of one scene. The
metrics will be measured as follows:

```bash
pip install -e ".[ml,yolo]"
# Stage classification: accuracy, macro P/R/F1 and confusion matrix on a site-grouped test split
python scripts/build_manifest.py --root datasets/stages --out datasets/stages/manifest.csv
python scripts/split_dataset.py --manifest datasets/stages/manifest.csv
python scripts/train_classifier.py --manifest datasets/stages/manifest.csv --arch vgg16 resnet50 --epochs 15
python scripts/evaluate_classifier.py --manifest datasets/stages/manifest.csv \
    --checkpoint runs/classifier/vgg16/best.pt runs/classifier/resnet50/best.pt

# Element detection: mAP50 / mAP50-95 reported by Ultralytics on the val split
python scripts/train_detector.py --data configs/detector_data.yaml --model yolov8n.pt --epochs 50
```

[docs/datasets.md](docs/datasets.md) covers candidate datasets (SODA, Roboflow Universe), their
licences and the semi-automatic labelling loop (`scripts/prelabel.py`).

### Equations used

| Paper | Implementation |
|---|---|
| Eq. 2, z-score: `I_norm = (I - mu) / sigma` | `cpt.preprocessing.zscore_normalize` (per-image statistics, or ImageNet statistics for the CNNs) |
| Eq. 3, `Var_Laplacian(I) = 1/N * sum_i (lap_i - mean(lap))^2` | `cpt.preprocessing.laplacian_variance` |
| Eq. 4, reject if `Var(L(I)) < T` | `cpt.preprocessing.validate_image`, `T = blur_threshold` (100, at 640 px width) |
| Eq. 5, `SSIM = ((2 mu_x mu_y + C1)(2 sigma_xy + C2)) / ((mu_x^2 + mu_y^2 + C1)(sigma_x^2 + sigma_y^2 + C2))` | `cpt.comparison.ssim` (11x11 Gaussian window, sigma 1.5, C1 = (0.01 L)^2, C2 = (0.03 L)^2) |
| Table I: accuracy, precision, recall, F1 | `cpt.metrics.classification_metrics` |

## Project structure

```text
src/cpt/
  preprocessing.py     validation and normalisation (eqs. 2-4)
  comparison.py        alignment, SSIM (eq. 5), edges, template matching, heatmap
  rules.py             rules engine and progress decision
  stage_classifier.py  VGG16/ResNet50 transfer learning (torch optional)
  classifier_training.py  training/evaluation loops ([ml] extra)
  element_detector.py  YOLOv8 wrapper ([yolo] extra)
  pipeline.py          end-to-end flow of Fig. 2
  report.py            HTML (Jinja2) and PDF (reportlab) reports
  notify.py            log and SMTP notifiers
  dataset.py           manifest, site-grouped split, augmentation, VOC to YOLO
  synthetic.py         synthetic scene renderer
  cli.py, service.py, history.py   the cpt command
web/                   Django project (cpt_web) and app (tracker)
configs/               pipeline.yaml, rules.yaml, detector_data.yaml
scripts/               training, evaluation, data preparation, pre-labelling
data/sample/synthetic_site_A/   synthetic demo sequence (~470 KB)
docs/                  datasets guide and demo output images
tests/                 pytest suite (no torch or ultralytics needed)
```

## Testing

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -q
```

The suite covers validation, SSIM against scikit-image, alignment, rules, the site-grouped split,
reports, notifiers (with a fake SMTP client), the CLI and the Django upload flow. Classifier and
detector wrappers are tested with fakes. Tests that need real torch/ultralytics models are skipped
when those extras are not installed.

## Roadmap

- Train and evaluate the stage classifier and the element detector on a labelled, site-grouped
  dataset, then publish the measured metrics here.
- GAN-based synthesis to balance rare stages (paper eq. 1), proposed as future work in the paper.
- Robustness tests under weather, occlusion and viewpoint change, plus processing-time and
  report-latency measurements (planned in the paper).
- Calibrate `change_saturation` and the stage shares against real projects, or replace them with a
  schedule or BIM quantities.
- Background task queue for uploads in the web app, and authentication and per-site permissions.

## Citation

If you use this code, please cite the paper it implements:

```bibtex
@article{vayadande2025progress,
  title   = {Progress Tracking and Evaluation of Construction Sites using Rule-based Comparison and Deep Learning},
  author  = {Vayadande, Kuldeep and Hinge, Rutu and Chandak, Sejal and Badwe, Bhargav and Bhirangi, Nirbhay and Damahe, Isha},
  journal = {Grenze International Journal of Engineering and Technology (GIJET)},
  volume  = {11},
  number  = {2},
  pages   = {9535--9542},
  year    = {2025},
  month   = jun,
  note    = {Grenze ID: 01.GIJET.11.2.581\_25. Presented at AITC 2025}
}
```

## License

[AGPL-3.0](LICENSE), because the optional element detector uses Ultralytics YOLOv8, which is
AGPL-3.0 licensed. Model weights and third-party datasets are not included; check their own licences
before you use them.
