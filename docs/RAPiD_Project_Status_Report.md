# Detecting people in overhead fisheye images

**Project status report · Ashwin Lakshminarasimhan · 28 November 2026**

The project asks whether a detector designed for fisheye images can find people that a general-purpose detector misses, particularly near the edge of an overhead camera’s view. The first question concerns detection on ordinary images. A separate question concerns robustness: how much detections change when the input image changes.

**Current finding.** On the fixed WEPDTOF sample, RAPiD met the project’s advance rule for detection performance. The completed comparison measures detection on the original images. RAPiD’s resistance to deliberately chosen image changes remains unmeasured.

## Work completed

| Phase | Status | What the record establishes |
|---|---|---|
| Background and synthetic fisheye studies | Done | Earlier YOLO11n studies examined confidence, missed people and image changes. A controlled study using artificial fisheye distortion met its pre-set rule for concluding that distortion added vulnerability under those study conditions. |
| YOLO11n on real overhead images | Done | Evaluated both input sizes on the same 200 WEPDTOF frames. The feasibility study led to selecting a fisheye-specific detector. |
| RAPiD setup and tests | Done | Loaded the identified model weights on CPU and checked inference, output format and mapping back to original image coordinates. |
| Geometry and scoring | Done | Checked rotated-box conversion with known shapes, image clipping, region masks and shared scoring. A one-frame readiness check exercised both detector paths. |
| Protocol v1 and v1.1 | Done | Froze the comparison before the full run. The amendment recorded the local-use decision and preserved the scoring rules. |
| Full RAPiD comparison | Done | All 200 frames completed. Predictions, frame logs, uncertainty estimates and the decision are committed. |
| RAPiD adversarial pipeline | Not built | A single random-noise check is the only robustness work completed for RAPiD. |

Earlier study records: `report/report.md`, `docs/CONFIRMATORY_RESULTS.md` and `docs/PHASE2_FEASIBILITY_RESULTS.md`.

<!-- page -->

## How the comparison worked

**Same images and labels.** Every detector used the same ordered list of 200 annotated frames. A fisheye camera bends straight lines and can show people at different angles across the image. RAPiD returns tilted rectangles. For comparison with YOLO11n, each tilted detection and each tilted human annotation was enclosed in an upright rectangle and clipped to the image boundary.

**Same scoring rules.** Each detector could contribute up to its 300 highest-scoring detections per frame. The cap was applied before excluding boxes outside the usable image region; excluded boxes did not free a slot. Matching used the same eligible human annotations for both models.

| Term | Meaning in this comparison |
|---|---|
| Confidence | The detector’s score for a proposed person. Recall and precision use scores of at least 0.25. |
| Intersection over union (IoU) | The area shared by two boxes divided by the area covered by either. A match needed IoU of at least 0.30 or 0.50, scored separately. |
| Recall | The share of annotated people found. Counts were pooled across all frames before division. |
| Precision | The share of eligible detections that matched a person. Higher-scoring detections matched first. Each annotation could be matched once. |
| Average precision (AP) | A summary of precision across recall levels as the score cutoff is lowered. AP includes scores down to 0.001. |
| 95% confidence interval (CI) | A range estimating sampling uncertainty. The analysis drew whole video clips with replacement 1,000 times so that frames from the same clip stayed together. |

**Decision fixed in advance.** Accept RAPiD if pooled recall reaches 50% at confidence ≥0.25 and IoU ≥0.30. The rule uses the measured recall. The interval describes its uncertainty. YOLO11n at input size 1024 is the primary comparison with RAPiD at 1024; YOLO11n at 640 is secondary.

<!-- page -->

## Results on the original images

Percentages are followed by their 95% clip-level confidence intervals. AP uses the overlap threshold shown on the same row.

| Detector | IoU | Recall (%) | Precision (%) | AP (%) |
|---|---:|---:|---:|---:|
| RAPiD | 0.30 | 54.12 [44.43–65.55] | 93.85 [88.63–98.36] | 76.66 [68.69–83.01] |
| YOLO11n-1024 | 0.30 | 18.61 [11.79–26.91] | 88.81 [78.83–96.46] | 44.30 [37.29–52.79] |
| YOLO11n-640 | 0.30 | 11.26 [6.00–17.78] | 90.76 [85.03–95.31] | 37.63 [28.43–45.41] |
| RAPiD | 0.50 | 51.56 [42.13–62.83] | 89.42 [84.86–93.77] | 67.47 [60.09–74.15] |
| YOLO11n-1024 | 0.50 | 15.12 [9.67–22.65] | 72.14 [63.66–80.94] | 29.23 [24.05–36.54] |
| YOLO11n-640 | 0.50 | 9.49 [5.05–15.16] | 76.47 [67.04–85.35] | 24.15 [18.42–29.68] |

**Mechanical decision: ACCEPT.** RAPiD found a larger share of the labelled people than either YOLO11n configuration at both overlap thresholds. Requiring closer agreement between boxes lowered AP for all three configurations. RAPiD’s measured recall of 54.12% clears the 50% rule, but its wide interval extends below 50%, so the data do not establish recall above that level on new clips.

**Position in the image.** On the 172 frames with an estimated fisheye image circle, RAPiD recall at IoU 0.30 was 83.16% in the inner band, 68.94% in the middle and 41.69% in the outer band. This describes a drop towards the rim within that subset. The full tables also give per-scene and per-clip results.

**Completion and runtime.** The failure log contains zero failed frames. The committed frame logs sum to 842.08 seconds (14 min 2 s) of frame processing. That sum excludes initialization and aggregation; the committed logs do not give an end-to-end wall-clock time.

<!-- page -->

## Scope, limitations and next steps

**Checkpoint permission.** A checkpoint is the saved set of model weights. The frozen v1.1 statement reads:

> Author's decision to evaluate the RAPiD checkpoint locally for non-commercial research only. The checkpoint's specific usage permission has not been confirmed and the licence is not claimed as cleared. The checkpoint is not redistributed.

Possible overlap between checkpoint training or model-selection imagery and WEPDTOF source videos has not been ruled out. Results do not establish independent evaluation. The comparison covers 200 frames from one dataset and CPU execution only. Any later attack study described here would cover one checkpoint under white-box access, meaning the experimenter can inspect the model’s internal computations.

**Robustness status.** The work record reports a seeded uniform-noise control on the single readiness frame, `call_center_000017`: 10 eligible detections at confidence ≥0.25 on the clean image and 11 after noise at 8/255. This was a behaviour check only. Its counts were not stored in the committed result files. No RAPiD attack specification was frozen, no attack pipeline was built, and no gradient or attack measurements exist.

**Next steps**

1. Decide whether and under what scope the remaining adversarial study should proceed.
2. If approved, freeze its specification, build the differentiable path and verify gradients on the readiness frame. A gradient measures how a model output changes with an input pixel.
3. Only after verification, conduct the planned robustness comparison on the fixed 200 frames and report it separately from the original-image results.

**Repository record.** Branch `rapid-comparison-protocol`. Protocol tags `rapid-protocol-v1` and `rapid-protocol-v1.1` point to `1bdd768` and `4d47aa2`. Commit `1e82df0` selects the amended protocol, and `53a2ec6` records the full results. The evaluation finished with a clean working tree and nothing pushed. The local remote-tracking reference `origin/phase1-fisheye-position` at `c1825cf` still retains earlier commits that were rewritten locally.

**Result files.** Under `results/phase2_rapid/full_v1/`, see `frame_logs.json` and `failure_log.json` for completion and timing. Under its `aggregate/` directory, `metrics.json` contains estimates and intervals, `comparisons.json` contains paired differences, `decision.json` records the rule outcome and `summary.md` is the readable summary.
