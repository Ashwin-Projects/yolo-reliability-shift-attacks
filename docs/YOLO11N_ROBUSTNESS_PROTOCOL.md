# YOLO11n 1024 non-adaptive image-quality protocol v1

Frozen by Ashwin Lakshminarasimhan's authorization of 29 November 2026, before readiness and pilot inference. This separate offline study uses an unmodified detector. The RAPiD protocol, checkpoint limitation, PGD status and clean report remain independent. Full execution needs a later decision.

## Design

Measure how predetermined image-quality changes affect YOLO11n recall, precision and AP on overhead footage. The primary contrast is pooled recall at IoU 0.30, modified minus paired clean. The working hypothesis is that loss of spatial detail will reduce recall. Differences by scene, clip or radius are exploratory. Report all conditions regardless of direction.

Use the [frozen v1.1 sample and scorer](rapid_protocol_v1.1.md), including all 200 ordered frames and the fixed 172-frame radial subset. Use the COCO-pretrained YOLO11n Detect weights with SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`, matching the archived cache and [published AGPL-3.0 asset](https://huggingface.co/Ultralytics/YOLO11/blob/main/yolo11n.pt). Keep weights, data and per-frame records local. The [feasibility review](ROBUSTNESS_MODEL_FEASIBILITY.md) records the asset grant and offline scope. [WEPDTOF](https://vip.bu.edu/projects/vsns/cossy/datasets/wepdtof/download/) is used for non-commercial research under its stated terms and linked CC BY-NC 4.0 licence, with attribution to Tezcan et al.

Use archived Ultralytics 8.4.200, package versions and eight CPU threads. Predict on original BGR uint8 arrays at image size 1024, batch one, rectangular letterbox, CPU float32, person class only, NMS IoU 0.70 and maximum 300 detections. Use the archived float32 predecessor of 0.001 as the strict NMS cutoff, retaining scores >= 0.001. Use original-image upright xywh and midpoint ROI eligibility. Apply the cap before ROI exclusion. Precision and recall use confidence 0.25 at IoUs 0.30 and 0.50. AP uses the frozen 101-point calculation.

Reuse the [v0.2 conditions and preprocessing](RAPID_ADVERSARIAL_PROTOCOL.md#scope-and-methodology) in the same order: identity, Gaussian noise SD 2 and 8, Gaussian blur sigma 1 and 2, brightness factors 0.8 and 1.2, contrast factors 0.8 and 1.2, JPEG quality 90 and 50. Noise uses PCG64 seeded by SHA-256 over compact JSON of `["yolo11n-v1", condition_id, image_id, 2026]`. Apply each condition independently. Identity preserves pixels exactly.

## Acceptance and analysis

- Readiness is identity only on the first row, `call_center_000017`. Verify input hashes, buffered and file decoder equivalence, provenance, valid packet and finite nonnegative runtime. Against the frozen cache require identical counts, native order, rank, ROI and exclusion flags, bounding coordinates within 0.001 pixel and scores within 0.000001 absolute. Resume must skip inference and preserve the packet.
- Pilot and repeat use the first 16 ordered rows and all 11 conditions, 176 completed pairs per pass. Fresh processes and separate run IDs. Require zero failures, completeness and safe resume. Require all identities to satisfy readiness tolerances, and reproducible transformed-pixel hashes, predictions within identity tolerances, identical flags and metrics across passes. Stop on mismatch and retain evidence.
- Analyze each condition against paired archived clean rows after checking its identity control. Report absolute percentage-point changes, relative percentages where defined, counts, 1,000 shared clip bootstrap draws with seed 2026 and 95% percentile intervals. Use overall, scene, clip and circle-covered groups. Single-clip intervals are degenerate. Undefined estimates remain null. Pilot estimates are preliminary validation.
- Measure setup, processing, analysis, CPU time, peak working set and bytes. Project serial processing and packet bytes by 200/16, with setup fixed. Allow separate aggregation capacity because the full bootstrap may scale differently. Keep one model per pass and use local, versioned results under `results/phase2_yolo11n/robustness_v1/`.
- Limitations include one frozen sample, a small pilot, upright COCO detections, possible training footage overlap and potentially low baseline recall denominators. The study establishes no RAPiD robustness or performance on independent sites.

Run `python phase2_yolo11n_robustness.py readiness`, then `pilot`, then `repeat`, using the existing environment. The entry point has no full-run mode.
