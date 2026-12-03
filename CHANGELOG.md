# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-02

### Added

- Upload validation: z-score normalisation, Laplacian-variance blur check and brightness range
  check with configurable thresholds.
- Rule-based comparison with the previous capture: ORB + RANSAC alignment with ECC and no-align
  fallbacks, SSIM (paper eq. 5), Canny edge density, grid template matching, change heatmap and
  changed-region boxes.
- Rules engine (`configs/rules.yaml`) producing an approximate percent complete, a progress
  decision and per-rule explanations.
- HTML and PDF reports, and log and SMTP notifiers for the no-progress branch.
- VGG16 and ResNet50 stage classifiers (transfer learning) with training and evaluation scripts
  (`[ml]` extra).
- YOLOv8 element detector wrapper, training script, data YAML template, VOC-to-YOLO converter and
  pre-labelling script (`[yolo]` extra).
- Dataset tools: manifest builder, 70/15/15 split grouped by site, offline augmentation.
- `cpt` CLI with `validate`, `compare`, `assess` and `demo` commands.
- Django web app with sites, uploads, history timeline and report pages.
- Synthetic demo sequence for site A, plus CI and pre-commit configuration.
