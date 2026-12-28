# Changelog

All notable changes to OffsideIQ are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-29

### Added

- Single-photo offside review: upload a JPG, PNG or WEBP image and receive a Law 11 verdict with a perspective-correct offside line.
- Football-aware detection stack: YOLO11 player, goalkeeper, referee and ball models, a dedicated ball detector, and a generic YOLO11m COCO fallback for amateur or close-up photos.
- Camera calibration pipeline: PnLCalib (HRNet keypoint + line models), YOLO pitch-landmark fallback, painted-line agreement checks and a manual landmark editor.
- Law 11 engine in pitch metres using the second-last opponent, ball line and halfway line, including own-half and restart rules.
- 200-replay Monte Carlo uncertainty estimation with a "too close to call" verdict when the margin is inside the measurement band.
- Interactive review studio: click-to-pick attacker, second-last defender override, attack direction, restart type, layer toggles, zoom, tactical top-down pitch and annotated PNG export.
- Manual offside line control: left/right buttons (10 cm per click) and a slider (5 cm steps) with reset, visible flags and full recalculation of the verdict and uncertainty.
- Four cached tactical-camera demo scenarios covering offside, onside and too-close outcomes.
- Local FastAPI backend, one-click Windows launchers, model downloader script and demo cache builder.
- Test suite covering Law 11 edge cases, homography calibration, upload validation and the REST API contract.
- Continuous integration for Python 3.11/3.12, JavaScript syntax checking, contribution guide, issue forms and pull request template.

### Security

- All inference and photo handling runs locally; uploads are ephemeral and excluded from version control.

[Unreleased]: https://github.com/mohamed566666/OffsideIQ/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/mohamed566666/OffsideIQ/releases/tag/v1.0.0
