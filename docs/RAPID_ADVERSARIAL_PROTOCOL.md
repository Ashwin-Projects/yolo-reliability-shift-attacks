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

## Readiness and pilot procedure

The eleven conditions, their order and master seed are bound by `frozen_plan`. The analysis bridge reads the pinned annotation and ROI hashes from both saved caches and verifies the circle file and 172-frame coverage. `FrameInputs` verifies raw file hashes before decoding original-size BGR uint8 pixels and grayscale ROI. Bind its ordered specs and provenance to `Run`. The run manifest binds decoded pixel hashes, ordered frame IDs, ground-truth and circle identities, configuration, source files and library versions. Capture the repository revision, working-tree status, adapter provenance and thread settings in the real-run record. Use a distinct run ID for each independent repeat.

1. **Readiness, after written authorization.** Use the first frozen row, `call_center_000017`, with identity only (one expected pair). Verify image and ROI byte and decoded hashes, dimensions and dtype, and confirm the buffered OpenCV decode equals the existing file decoder. Instantiate the unchanged CPU RAPiD adapter once, which verifies the pinned upstream revision, source tree and checkpoint SHA-256 before loading. Use its `predict` callback. Require exact identity pixel hashes. Read the protected clean packet with the existing `read_complete` helper and compare native boxes (including angles), scores, detector order and scoring flags via `check_identity`, with absolute tolerance 1e-6. Require a valid complete serialized packet, finite nonnegative elapsed time and zero unresolved failures. Reopen the same run, verify one resumed pair with zero new predictions and verify the packet is unchanged. Test simulated failures and interruption on synthetic fixtures. A passing readiness check establishes integration only.
2. **Pilot, after readiness and written authorization.** Take the first 16 ordered manifest rows, selected before inference. Apply all 11 draft conditions to each row (176 complete frame/condition packets expected per pass, one model). Repeat under a distinct run ID with the same seed, frame list, environment and condition order. Require equal transformed-pixel hashes, native predictions within the readiness tolerance, unchanged scoring flags and identical reported metrics. Require zero unresolved failures, exactly the expected pairs and no unvalidated outputs. Keep all failure logs, including recovered attempts, and investigate any mismatch before proceeding.
3. **Measure resources.** Load one CPU float32 model per pass and process frames serially. Record wall time separately for setup, processing and analysis. Record process CPU time, CPU thread settings, peak resident memory and serialized output bytes per condition. Estimate one full pass as setup plus 200/16 times pilot processing time plus a separately reported aggregation allowance. Estimate disk use from pilot bytes at the same scale and retain room for repeat outputs and logs. Use observed peak memory with headroom, rather than scaling memory by frame count. Size the approval request from measurements. These are projections, and clips and detection counts can change the cost.
4. **Analyze complete paired records.** Export only complete verified runs. Use identical ground truth and clip draws for identity and each modification. Compute modified minus identity in percentage points and divide by the identity estimate for relative percentage change where defined. Preserve null estimates when a denominator is zero, and report the finite bootstrap replicate counts. Publish JSON metrics and counts, CSV comparisons and an overall recall-change SVG with 95% intervals in the run's isolated analysis directory. Keep synthetic fixtures and their exports in temporary workspaces.

## Approval record

| Decision | Status | Evidence required before execution |
|---|---|---|
| Research methodology | Pending | Dated researcher decision referencing draft v0.2, the 11 conditions, seed, endpoints and acceptance criteria. |
| WEPDTOF usage | Pending confirmation for robustness runs | Document permitted processing, retention and reporting scope and any applicable institutional requirements. |
| RAPiD checkpoint usage | Unresolved | Written evidence establishing permission for the scoped checkpoint use. The prior local non-commercial decision does not establish legal clearance. |
| Real-data readiness | Pending | Explicit approval for the one-frame identity check after the scope decisions above. |
| Pilot execution | Pending | Explicit approval for the 16-frame pilot and repeat after signed-off readiness. |
| Full evaluation | Pending | Separate explicit approval after pilot review and resource sign-off. |

For each decision record the decision maker, date, evidence reference, scope and any conditions. Stop on incompatible input or run identity, incomplete outputs or permission conflict. Keep derived outputs within approved scope. Do not redistribute weights or restricted data.

Deliver isolated infrastructure, tests, pilot record, complete approved results, artifact-derived paired tables/plots and updates to the existing report and README. Preserve limitations: one WEPDTOF sample, one checkpoint, possible training/source-footage overlap, unestablished dataset independence, CPU environment, limited camera/model generalizability, radial subset restriction, and uncertainty. Clean acceptance is not robustness evidence or proof of recall above 50% on unseen clips.
