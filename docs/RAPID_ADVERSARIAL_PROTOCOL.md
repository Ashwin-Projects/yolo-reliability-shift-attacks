# RAPiD controlled robustness protocol

Draft v0.1, 29 November 2026. REQUIRES APPROVAL; no execution authorization implied.

## Questions and hypotheses
NEW PROPOSAL: quantify whether fixed image-quality changes alter pooled detection recall, precision and AP, and whether paired changes differ by scene, clip and radial band. Hypotheses: degradation can reduce recall; its magnitude may differ across radial bands. These are proposed, not confirmed. Report all conditions, including improvements.

## Scope and methodology
Only authorized offline academic images and the existing checkpoint may be used. No live surveillance, operational evasion, detector-adaptive optimization or deployment concealment. The threat model is externally specified image-quality degradation, not an optimized attacker.

NEW PROPOSAL: identity; independent Gaussian RGB noise with standard deviations 2 and 8 pixel levels; Gaussian blur sigma 1 and 2 pixels with kernels 7 and 13; brightness multipliers 0.8 and 1.2; contrast multipliers 0.8 and 1.2 about 127.5; JPEG quality 90 and 50. These span mild and stronger quality changes without output-based selection; they are not calibrated real-camera distributions. Approve settings before implementation. Transform decoded original-resolution RGB uint8 once, using float32 arithmetic where needed, clipping to [0,255] and nearest-integer conversion; preserve dimensions and coordinates. Specify codec/library versions before freezing. Identity bypasses encoding and must preserve pixels exactly.

White-box PGD remains UNRESOLVED and unapproved. The normal inference interface's inference-only processing and discrete filtering/NMS do not provide a validated differentiable objective. No RAPiD gradient validation or attack implementation is established. These non-adaptive proposals do not satisfy the original adversarial objective.

## Frozen controls
EXISTING FROZEN DECISION: inherit docs/rapid_protocol_v1.1.md verbatim for ordered 200 frames, GT, circles, checkpoint, native preprocessing, geometry, ROI and scoring. Never modify clean full_v1. Preserve native rotated predictions including angles and confidences. Native candidate filtering/NMS is distinct from the scoring cap of 300 before ROI exclusion, without backfill.

Precision/recall threshold 0.25; AP floor 0.001; IoUs 0.30 and 0.50; confidence-ordered one-to-one matches; existing pooled metrics and 101-point AP. Radial analysis uses only the fixed 172-frame subset and frozen boundaries. Never combine radial denominators with the full sample.

## Statistics and reproducibility
NEW PROPOSAL: primary endpoint is paired modified-minus-clean recall at IoU 0.30; report percentage points and relative changes (undefined at zero baseline). Report precision, AP, matched-GT localization and confidence changes, missed people, scenes, clips and radial bins with denominators. Matched-GT summaries must state survivor-selection bias. Use 1,000 paired clip bootstrap resamples, PCG64 seed 2026, 95% percentile intervals following the existing aggregator. Report finite replicate counts and degenerate single-clip intervals. Treat multiple-condition and subgroup findings as exploratory; no unsupported significance claims.

Noise seed derives from SHA-256 of protocol version, condition ID, frame ID and master seed 2026; freeze byte encoding and seed conversion in implementation. Record config digest, source/working-tree identity, software, input/checkpoint hashes and predictions. Resume only validated complete frame outputs with matching identities. Record failures explicitly; incomplete conditions cannot support full-sample claims. No silently skipped frames or outcome-driven retuning.

## Readiness, computation and sequence
After scope and methodology approval: reuse phase2_rapid, phase2_rapid_run, phase2_rapid_geometry, phase2_feasibility and phase2_rapid_aggregate; isolate new outputs in a versioned directory. Test configs, deterministic transforms, identity, scoring, serialization, failures and resume with synthetic fixtures first. Preserve CPU float32 and load the model once. No dependency replacement.

NEW PROPOSAL pilot: first 16 manifest rows, predetermined independent of predictions. Include call_center_000017 for readiness. Identity requires exact input pixels and predictions within absolute 1e-6 with unchanged counts/order; investigate discrepancies before proceeding. Record runtime and peak memory, repeat deterministic outputs, check completeness and extrapolate measured cost to all conditions. Full execution needs separate approval and a successful pilot. Do not interpret the historical 10-versus-11 detection behavior check as evidence.

## Permissions, go/no-go and deliverables
REQUIRES APPROVAL: condition set, preprocessing/seed details, pilot, data/model usage scope, and later full execution. UNRESOLVED: checkpoint-specific permission and original adversarial objective. Local non-commercial use is not legal clearance. No weights or restricted data redistribution.

Go only after approved scope, frozen config, verified inputs, passing tests and readiness; full run additionally requires pilot success and explicit approval. Stop on identity mismatch, incomplete outputs or permission conflict.

Deliver isolated infrastructure, tests, pilot record, complete approved results, artifact-derived paired tables/plots and updates to the existing report and README. Preserve limitations: one WEPDTOF sample, one checkpoint, possible training/source-footage overlap, unestablished dataset independence, CPU environment, limited camera/model generalizability, radial subset restriction, and uncertainty. Clean acceptance is not robustness evidence or proof of recall above 50% on unseen clips.
