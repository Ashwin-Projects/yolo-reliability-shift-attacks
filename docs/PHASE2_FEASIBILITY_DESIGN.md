# Phase 2 feasibility design: YOLO11n on WEPDTOF

Date: 2026-11-05. Written and committed before implementation or feasibility inference.
This is a detector feasibility check, before attack work. The chosen dataset is WEPDTOF,
recommended in [PHASE2_DATASETS.md](PHASE2_DATASETS.md). Phase 1 results are separate.

## Data and sample

Use the official WEPDTOF archive in `data/WEPDTOF/`; retain the archive and record its
source, download date and SHA-256 in PHASE2_DATASETS.md. Use all available annotated clips
and scenes; do not select frames by detector performance or by the presence of a person.
Validate annotation IDs, image dimensions and ROI masks before inference.

Sample exactly 200 unique frames with `numpy.random.default_rng(0)`. Sort scenes and clips
by name. Allocate frame quotas as evenly as possible across scenes (floor division, with
the remainder assigned to a seeded random permutation); within each scene allocate its
quota evenly across its clips in the same way. Divide each clip's chronologically ordered
frames into its allocated number of nonempty, contiguous temporal strata (`numpy.array_split`),
and draw one frame uniformly from each stratum with the same generator. This balances
scenes/clips and spreads frames through time. Abort rather than silently change the sample
if there are insufficient frames. Save the 200-frame selection and its scene/clip counts.
Scene grouping is based on the release's scene/video names and is recorded before inference.

The smoke test uses the first 10 entries of the fixed full selection in round-robin order
across clips, without redrawing the sample. It writes to a separate `smoke_limit10/` folder.
Any other positive `--limit N` (at most 200) uses the corresponding prefix and a separate
`smoke_limitN/` folder. Smoke results cannot decide feasibility.

## Geometry, ROI and radial distance

The official annotation format is `[cx, cy, w, h, degrees_clockwise_from_vertical]`.
Convert each rotated box to the smallest enclosing axis-aligned box:
`W = abs(w*cos(theta)) + abs(h*sin(theta))`,
`H = abs(w*sin(theta)) + abs(h*cos(theta))`, centered at `(cx,cy)`, then clip it to the image.
This is an approximation: it includes background around rotated bodies, so matching is
not equivalent to rotated IoU. Preserve the rotated box and center for audit/visualization.

WEPDTOF excludes some unannotatable peripheral regions with binary ROI masks. Evaluate only
GT and prediction centers inside the published ROI (nonzero pixels). Ignore predictions
outside it, rather than calling them false positives. Record ignored counts. Run inference
on the original image without masking or geometric transforms. ROI masks must match image
dimensions; missing masks are an error if the release supplies them for that clip.

Use the image center `(width/2,height/2)` unless the release explicitly supplies a calibrated
fisheye-circle center and radius. With no such calibration, normalize Euclidean distance by
the image half-diagonal `sqrt((width/2)^2+(height/2)^2)` so all image locations have radius
in [0,1]. Record the center and normalization used. GT radius uses the original rotated-box
center; unmatched predictions use their box center. Bins are `[0,0.33)`, `[0.33,0.66)`,
`[0.66,1]`; boundary values 0.33 and 0.66 enter the next bin, and 1 belongs to the last bin.

## Detector and execution

Use the existing COCO-trained `weights/yolo11n.pt`, person class 0 only, on CPU, float32,
seed 0, at `imgsz=640` and `imgsz=1024`. No training, rotation augmentation, test-time
augmentation or attack. Ultralytics letterboxing and NMS: `iou=0.7`, `max_det=300`,
`augment=False`, `half=False`, `rect=True`, batch size 1. Retain scores >= 0.001 for AP;
recall and precision use scores >= 0.25. Record weights SHA-256, package versions, prediction
settings, sample and input hashes, CPU thread count, per-size inference and total wall times.

## Matching and metrics

Evaluate independently at IoU >= 0.5 and IoU >= 0.3. For each frame and threshold, process
ROI-valid person predictions by decreasing confidence (stable ties in detector order).
Match to the highest-IoU still-unmatched ROI-valid person GT, breaking GT ties in annotation
order. At most one match per GT and prediction. Every unmatched valid prediction is an FP.
Include frames with no people and all selected frames in the evaluation.

Recall = TP / GT and precision = TP / (TP + FP) at score >= 0.25, pooling counts over frames
(not averaging frame recalls). A zero denominator is undefined and reported as blank/NaN.
Compute AP from all detections with score >= 0.001: the mean of the precision envelope at
101 recall thresholds 0, 0.01, ..., 1, with unreachable recall levels contributing zero.
AP is zero with GT but no predictions, and undefined without GT. AP at IoU 0.50 is AP50;
at IoU 0.30 it is AP30, not AP50. Both are reported to avoid conflating the thresholds.

Match globally before radial stratification so crossing a bin boundary does not turn a
valid match into an FP/FN. Attribute a TP to its matched GT's radius bin and an unmatched
FP to its prediction-center bin. Use each bin's GT count for recall and AP, and its
attributed TP/FP counts for precision. Compute the same 101-point AP on each bin's globally
matched scored detections. Bin GT, TP and FP counts must sum to the overall counts.

## Fixed decision rule

If recall at confidence >= 0.25 and IoU >= 0.3 is >= 0.5 overall at **either** input size,
**YOLO11n is usable for Phase 2**. Otherwise, **Phase 2 must use a fisheye-specific detector
(RAPiD)**, which will be designed separately. Apply this only to the full 200-frame run.
No other metric, radial bin or smoke result enters the decision. Do not interpret beyond
this rule.

## Outputs and checks

- `results/phase2/feasibility.csv`: four overall rows (two sizes x two IoU thresholds),
  counts, recall, precision, AP and its threshold-specific name.
- `results/phase2/feasibility_by_radius.csv`: twelve corresponding bin rows.
- `results/phase2/selected_frames.csv`, `ground_truth.json`, per-size raw predictions,
  `metadata.json`, `decision.json` and `run.log` permit recomputation without inference.
- Six visualizations under `results/phase2/vis/`: three distinct selected frames containing
  the most central people and three further distinct frames containing the most peripheral
  people (rank by minimum/maximum GT radius, ties in sample order). GT enclosing boxes green,
  predictions with confidence >= 0.25 red. Show 640 and 1024 predictions side by side and
  label both sizes; preserve the original image geometry. Record the chosen frames.
- Check synthetic cases for rotated-box conversion, bin boundaries, scene/temporal sampling,
  ROI exclusion, duplicate predictions, empty frames, cross-bin matches, confidence/IoU
  cutoffs, AP interpolation and the inclusive decision threshold before the smoke run.
- Run `python run.py --stage phase2_feasibility --limit 10`, verify smoke artifacts, then
  run `python run.py --stage phase2_feasibility` on all 200 frames on CPU. Keep earlier
  results unchanged. Report all metrics, the rule's decision, runtime and visualization paths.
