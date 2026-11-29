# RAPiD controlled robustness protocol

Draft v0.2. Researcher approval and applicable institutional and usage approvals are required before real-data execution.

## Questions and hypotheses
NEW PROPOSAL: quantify whether fixed image-quality changes alter pooled detection recall, precision and AP, and whether paired changes differ by scene, clip and radial band. Hypotheses: degradation can reduce recall; its magnitude may differ across radial bands. These are proposed, not confirmed. Report all conditions, including improvements.

## Scope and methodology
Only authorized offline academic images and the existing checkpoint may be used. No live surveillance, operational evasion, detector-adaptive optimization or deployment concealment. The threat model is externally specified image-quality degradation, not an optimized attacker.

The following proposed conditions are fixed independently of detector outputs. Apply each in isolation to every selected frame.

| Condition | Settings | Purpose |
|---|---|---|
| Identity | Pixel-exact copy | Verify that the new pipeline reproduces the clean reference. |
| Independent Gaussian noise | Standard deviations of 2 and 8 pixel levels | Measure sensitivity to two magnitudes of pixel variability. |
| Gaussian blur | Sigma 1 and 2 pixels, kernels 7 and 13, reflected borders without repeating edge pixels | Measure sensitivity to loss of spatial detail. |
| Brightness | Multiply by 0.8 or 1.2 | Test darker and brighter inputs. |
| Contrast | Multiply deviations around 127.5 by 0.8 or 1.2 | Test compressed and expanded intensity ranges. |
| JPEG round trip | OpenCV quality 90 and 50 | Test two levels of lossy encoding. |

These conditions are image-quality proxies. Their levels do not estimate the prevalence of artifacts in real installations. Use original-resolution BGR uint8 arrays from the frozen decoder path and leave channel handling inside the existing model adapter. Apply arithmetic in float32 for noise, brightness and contrast, round to nearest with ties to even, then clip to [0,255]. Keep frame dimensions, ROI and annotation coordinates fixed. Identity bypasses encoding. Record the OpenCV version and build fingerprint, including codec configuration, plus NumPy and PyTorch versions. Approve these settings before use with research data.

White-box PGD remains UNRESOLVED and unapproved. The normal inference interface's inference-only processing and discrete filtering/NMS do not provide a validated differentiable objective. No RAPiD gradient validation or attack implementation is established. These non-adaptive proposals do not satisfy the original adversarial objective.

## Frozen controls
EXISTING FROZEN DECISION: inherit docs/rapid_protocol_v1.1.md verbatim for ordered 200 frames, GT, circles, checkpoint, native preprocessing, geometry, ROI and scoring. Never modify clean full_v1. Preserve native rotated predictions including angles and confidences. Native candidate filtering/NMS is distinct from the scoring cap of 300 before ROI exclusion, without backfill.

Precision/recall threshold 0.25; AP floor 0.001; IoUs 0.30 and 0.50; confidence-ordered one-to-one matches; existing pooled metrics and 101-point AP. Radial analysis uses only the fixed 172-frame subset and frozen boundaries. Never combine radial denominators with the full sample.

## Statistics and reproducibility
NEW PROPOSAL: primary endpoint is paired modified-minus-clean recall at IoU 0.30; report percentage points and relative changes (undefined at zero baseline). Report precision, AP, matched-GT localization and confidence changes, missed people, scenes, clips and radial bins with denominators. Matched-GT summaries must state survivor-selection bias. Use 1,000 paired clip bootstrap resamples, PCG64 seed 2026, 95% percentile intervals following the existing aggregator. Report finite replicate counts and degenerate single-clip intervals. Treat multiple-condition and subgroup findings as exploratory; no unsupported significance claims.

For noise, serialize [protocol version, condition ID, frame ID, master seed 2026] as compact ASCII-escaped JSON encoded in UTF-8. Interpret its SHA-256 digest as an unsigned big-endian integer and seed NumPy PCG64. Draw independent samples in height, width, channel order and cast to float32 before addition. Record config digest, source/working-tree identity, software, input/checkpoint hashes and predictions. Resume only validated complete frame outputs with matching identities. Record failures explicitly; incomplete conditions cannot support full-sample claims. No silently skipped frames or outcome-driven retuning.

## Readiness, computation and sequence
The synthetic runner in phase2_rapid_robustness.py accepts an ordered FrameSpec manifest, an ExperimentConfig and injected load and predict callbacks. The loader supplies original-resolution BGR pixels and the uint8 ROI. The predictor supplies native floating-point RAPiD rows (cx, cy, width, height, angle, score). Completed results under results/phase2_rapid/robustness_v1/run-<id>/ contain frozen-compatible scoring rows. Supply the same ordered ground truth and circle mapping to the existing prepare and pooled helpers. The clean aggregate command remains tied to the frozen clean experiment.

After approvals, use one CPU float32 model instance and serial per-frame processing. Estimate elapsed time from observed per-condition timings plus setup and aggregation, and record peak memory and available disk. The structured failure log retains each failed attempt. Resume only from matching manifests and validated completed records. A corrupt completed record requires investigation. Only a complete matrix of frame and condition pairs enters scoring.

NEW PROPOSAL pilot: first 16 manifest rows, predetermined independent of predictions. Include call_center_000017 for readiness. Identity requires exact input pixels and predictions within absolute 1e-6 with unchanged counts/order; investigate discrepancies before proceeding. Require all 16 frames across all approved conditions, zero unresolved failures, repeatable transformed-pixel hashes and metrics, and validated paired scoring. Use the same identity tolerances in a repeat inference check. Report wall time and peak memory, and confirm the projected full run fits the researcher-approved resource budget. Full execution needs separate approval and a successful pilot. Do not interpret the historical 10-versus-11 detection behavior check as evidence.

## Permissions, go/no-go and deliverables
Record researcher approval of the condition set, preprocessing, seed, real-data readiness and pilot. Record applicable dataset and checkpoint usage permission and any institutional review required for that scope. Full execution requires separate researcher approval after pilot review. UNRESOLVED: checkpoint-specific permission and original adversarial objective. Local non-commercial use is not legal clearance. No weights or restricted data redistribution.

Go only after approved scope, frozen config, verified inputs, passing tests and readiness; full run additionally requires pilot success and explicit approval. Stop on identity mismatch, incomplete outputs or permission conflict.

Deliver isolated infrastructure, tests, pilot record, complete approved results, artifact-derived paired tables/plots and updates to the existing report and README. Preserve limitations: one WEPDTOF sample, one checkpoint, possible training/source-footage overlap, unestablished dataset independence, CPU environment, limited camera/model generalizability, radial subset restriction, and uncertainty. Clean acceptance is not robustness evidence or proof of recall above 50% on unseen clips.
