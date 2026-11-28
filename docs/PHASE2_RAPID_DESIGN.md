# Phase 2 RAPiD feasibility protocol

**PROPOSED — NOT FROZEN — REQUIRES REVIEW**

## 1. Status and purpose

Design for a person-detector feasibility study on real overhead fisheye images. “Documented” refers to the repository records indexed in §17. Prior measurements are quoted from those records. No raw outputs, images, annotations or weights were audited for this draft. Instructions below are proposals unless identified as inherited. Resolve the open settings in §15 before implementing the evaluation.

## 2. Research context and decision rationale

The fixed YOLO11n rule required pooled recall ≥ 50% on all 200 frames at confidence ≥ 0.25 and IoU ≥ 0.30 at either input size. The results document reports 216/1,918 (11.2617%) at 640 and 357/1,918 (18.6131%) at 1024. Both fell below the threshold, triggering selection of RAPiD. The original rule ends at detector selection. It supplies no acceptance rule for RAPiD. [D, Fixed decision rule; R, Decision under the fixed rule]

## 3. Experimental questions

1. Can a single eligible, frozen RAPiD configuration process every selected frame reproducibly, and what recall, precision and AP does it achieve under the existing scoring protocol?
2. Separately, does the pinned implementation support gradients from a relevant detector score to the original input? This requires independent evidence (§10). Neither question establishes confidence calibration.

## 4. Dataset and frozen evaluation sample

Use the ordered full-run manifest at `results/phase2/selected_frames.csv`. The documented selection uses seed 0, quotas across scenes then clips, and temporal strata within clips. It contains 200 unique annotation-listed frames, 14–15 per scene across 14 scenes and 16 clips. Group the two jewelry_store clips together and the two large_office clips together. The other twelve clips each form one scene. Preserve the exact per-clip counts from the manifest. The 81 unlisted JPEGs were ineligible. [D, Data and sample; R, Sample and scoring; P, WEPDTOF download and local release record]

Before implementation, identify the baseline repository revision containing the selection and sample metadata. Before inference, hash the ordered CSV and verify its entries against the recorded input hashes, original clip/frame identifiers, dimensions, annotation IDs and ROI masks. Verify the archive SHA-256 against P and reconstruct GT from the official release if the local GT copy is absent. Record annotation and mask hashes, counts per scene and clip, and the expected 1,918 ROI-valid GT. A mismatch, missing mask or unreadable frame blocks a valid full run. Log the item and reason, restore the same verified input and retry. Never redraw, substitute or silently drop frames.

Reserve these frames solely for evaluation. Freeze the checkpoint, operating settings and analysis before looking at RAPiD outputs, including smoke outputs. Use synthetic fixtures for development. No training, fine-tuning, calibration, threshold search or model selection on the sample. Apply the checkpoint-level leakage review below even if no local training occurs.

## 5. Model and checkpoint provenance

No RAPiD checkout was identified in the local locations checked. Its architecture, inference API, checkpoint filename, native input resolution, dependencies and terms were unavailable for local verification. **No checkpoint selected; suitability unresolved.** P mentions the RAPiD paper in dataset citations. A citation supplies no evidence of a particular checkpoint's training history.

Require an author-maintained release and its matching official pretrained weights. Record repository and release URLs, immutable revision, architecture/configuration identifier, checkpoint filename, publisher, digest (SHA-256), release notes and documented input size. Cross-check architecture and person output against the pinned loader/configuration. Record separate code, weights and dataset terms, attribution obligations and evidence permitting the intended non-commercial study. P records conflicting WEPDTOF wording and the CC BY-NC 4.0 link; follow the recorded non-commercial restriction and cite Tezcan et al. These terms supply no permission for RAPiD weights. [P, Notes and risks; README, Phase 2 feasibility]

Trace pretraining, fine-tuning, validation and checkpoint selection to named datasets, splits and original video sources. Compare source IDs, clip aliases and available hashes with the WEPDTOF source inventory, including re-encodings and adjacent frames from the same video. Record evidence, coverage and uncertainties for each stage. Different dataset names or unmatched hashes alone cannot establish independence. Reject third-party weights, WEPDTOF-tuned weights and known shared evaluation footage. Unresolved exposure or usage rights hold the proposed evaluation pending evidence.

## 6. Preprocessing and coordinate conventions

For the approved release, trace one frame through decode, resize, padding, tensor conversion, model, box decode and inverse mapping. Pin decoder/orientation policy, RGB/BGR order, channel layout, dtype, value scale, mean/std, interpolation, aspect policy, integer rounding, stride, pad value and four pad widths. Record actual tensor dimensions and coordinate units. Use original unmasked frames, evaluation mode, batch size one, seed 0 and no augmentation. Prefer float32 as in D, subject to verified support. No resolution is assumed.

For each frame save the actual original-to-network transform. For scale and translation invert each network corner as `x=(u-pad_left)/sx`, `y=(v-pad_top)/sy`, after undoing any coordinate normalization. If the API already returns original-image coordinates, verify that mapping once. Under unequal scaling, transform all corners: the inverse of a rotated rectangle can be a parallelogram. Keep its polygon. Specify any additional transform and inverse before use.

Validate with synthetic non-square frames, odd padding, asymmetric color patches and off-center rectangles. Check expected tensor values, corner order, forward/inverse round trips and agreement with official preprocessing and decoded coordinates. Approve numeric tolerances for the chosen implementation before running these checks on evaluation data.

## 7. Annotation compatibility

WEPDTOF uses center, width, height and degrees clockwise from vertical. In image coordinates (x right, y down), the unrotated height axis is vertical. For each signed pair of half-extents `(a,b)=(±w/2,±h/2)`, corners are `(cx+a cosθ−b sinθ, cy+a sinθ+b cosθ)`, with degrees converted to radians. Verify RAPiD's center, units, angle zero, sign, period, side naming and pixel-edge convention against its source before mapping to these coordinates. Check identity, quarter-turn, oblique, side-swap and boundary-crossing examples against independently constructed corners. [D, Geometry, ROI and radial distance]

For the common comparison take min/max x and y over the original-image corners, then clip the enclosing axis-aligned box to the image as in D. For native rotated analysis, propose intersecting each polygon with the continuous image rectangle first and computing polygon IoU as intersection area divided by union area. This measures orientation-sensitive overlap; enclosing boxes include background. Keep the original center and geometry. For common scoring, reproduce the baseline center, clipping order and ROI pixel-index convention from the evaluator before freezing the adapter, including predictions near borders. Log outside-ROI exclusions separately. Nonfinite coordinates/scores, nonpositive sides and degenerate scoring geometry require an explicit diagnostic and adjudication before a valid result.

## 8. Evaluation methodology and metrics

**Inherited common scoring.** Retain person scores ≥ 0.001 for AP and use ≥ 0.25 for recall and precision. Verify score definition, range, internal floor and strict/inclusive boundary behavior. Pin decoding, NMS geometry, threshold, class filtering, tie order and detection cap from the candidate release. Document filtering order, cap hits and available pre/post counts. YOLO used NMS IoU 0.7 and max_det 300; RAPiD values require source evidence and approval. If an internal floor or truncation prevents comparable reporting, disclose it and withhold the affected comparison. [D, Detector and execution; R, Overall]

Within each frame filter GT and predictions by center in the nonzero ROI. At IoU ≥ 0.30 and ≥ 0.50 independently, process predictions in descending score order, stable in detector order. Match to the highest-IoU unmatched eligible GT, breaking ties in annotation order. Count unmatched eligible predictions as FP and unmatched GT as FN. Include empty frames. Pool counts for recall = TP/GT and precision = TP/(TP+FP). Compute AP30 and AP50 from pooled score-ranked matches as the mean precision envelope at 101 recall points from 0 through 1, unreachable points scoring zero. Preserve baseline tie order across frames. Zero denominators are undefined; AP is zero with GT but no predictions and undefined without GT. [D, Matching and metrics]

Save per-frame status, IDs, GT, retained/ignored predictions, matches, TP/FP/FN and metrics; report counts and pooled metrics per clip, per scene and overall at each IoU for each approved geometry. Include requested, processed, failed and skipped frame counts. Label partial tables incomplete. Reconcile group counts to full totals. Use identical matching logic for the proposed separately labeled native-polygon tables.

For radial reporting reuse the documented per-clip circles and bins [0,0.33), [0.33,0.66), [0.66,1]. Match before binning, assigning TP to GT center and FP to prediction center. Report outside-circle counts separately. Verify the reference coverage of 172 frames, 14 clips and 1,757 GT; exhibition_setup and street_grocery lack usable circles. Include both in full-sample metrics. The historical half-diagonal table used a different denominator for radius. Use circle-table counterparts for radial comparisons. [R, Circle-radius normalisation]

## 9. Comparison with YOLO11n

Compare RAPiD common-geometry rows side by side with both documented YOLO sizes. Verify sample/input identities and recompute the published YOLO rows from saved predictions with the shared evaluator before interpreting differences. Require matching GT, ROI, ordering and metric definitions. Report model-specific resolution, resizing/padding, score semantics, NMS and caps alongside results. YOLO's cap affected low-score detections on 29 frames at 640 and 23 at 1024. AP cap effects were unmeasured. Equal numeric score cutoffs do not establish equal calibration. Describe pipeline-level differences only. Withhold comparisons when inputs or scoring cannot be reconciled. Keep native rotated metrics in their own table. [R, Overall and Runtime and reproducibility]

## 10. Gradient compatibility and adversarial research implications

RAPiD gradient support is unknown. Inspect the pinned inference path for inference mode, no_grad, detachment, array conversions and discrete postprocessing. A disconnected output cannot establish an input gradient. Record whether the official implementation exposes graph-connected pre-postprocessing person scores and whether preprocessing preserves the path to original-image pixels. A later, separately approved synthetic-input derivative check would need to establish finite, meaningful input gradients and equivalent inference preprocessing. Record this gate as unresolved until demonstrated. No model modification or attack belongs to this feasibility evaluation. [README, Study 2 status and Stage "attack", for the project context]

## 11. Runtime and resource feasibility

No RAPiD runtime, hardware availability or memory budget has been verified. M describes YOLO11n on a Tesla T4 for different targets. Choose an available device and approved resource budget before execution. Record CPU model/threads, accelerator and driver, RAM/VRAM, OS, precision, deterministic settings and peak process/accelerator memory with measurement method. Time initialization, decode/preprocessing, synchronized inference/postprocessing, scoring and total wall time separately. Use the original fixed ten-frame smoke prefix for resource checks; separate warm-up and measured frames. Stop on budget or device failure and log the last completed frame. Smoke performance cannot decide scientific feasibility.

## 12. Reproducibility requirements

Proposed output root `results/phase2_rapid/<run-id>/` with separate smoke and full directories. Save the exact command, working directory, Git revisions, resolved configuration, dependency lock/versions (Python, tensor runtime, image decoder, polygon/NMS libraries, compiler and accelerator stack as applicable), release and checkpoint hashes, sample/GT/ROI hashes, circle parameters and resource log. Save raw native predictions with stable IDs/scores, transformed corners, common boxes, ROI flags, processing counts, match records, tables, failures and decision record. Preserve restricted annotations locally and record their hashes. Retain sufficient metadata to rescore without inference. The RAPiD command and environment must be specified at freeze; the README commands invoke YOLO.

## 13. Risks and limitations

Indoor scenes and correlated frames limit generalization [P, Limitations of WEPDTOF]. Prior YOLO outcomes are known. Tuning RAPiD on these clips would undermine the comparison. Circle coverage, enclosure geometry, detector-specific scores and cap effects limit interpretation even with identical frame IDs. Inspect geometric correctness with synthetic fixtures and later distinct-clip overlays; include a true positive if one exists and record the selection rule. Qualitative examples supply no acceptance criterion. [R, Six visualizations]

## 14. Go/no-go decision criteria

**Established:** the original 50% rule selected RAPiD. **Proposed for approval:** apply the same ≥ 50% pooled recall target at confidence ≥ 0.25 and common-box IoU ≥ 0.30 to one preselected official resolution on the complete 200-frame sample. If approved in advance, meeting it passes the detector-performance gate; falling below it fails that gate. Precision, AP, native geometry, radial subsets and smoke data are descriptive. Without prior approval report metrics only. Do not choose a resolution after viewing outcomes.

Provenance, rights and reproducible scoring are prerequisites. Missing inputs, incomplete inference or unresolved geometry yield an indeterminate result. Report gradient compatibility independently as demonstrated, unsupported for the examined path, or unresolved; a detector pass alone cannot authorize gradient-based research.

## 15. Unresolved questions requiring approval

| Decision or evidence needed | What it blocks |
|---|---|
| Identify official source, architecture, checkpoint, immutable identifiers, dependencies and supported input resolution. Establish rights for code and weights and checkpoint-specific training, validation, selection and source-video lineage. | Model selection and evaluation implementation. |
| Verify decoder, transforms and inverse, score semantics/floor, native angles and corners, NMS implementation/settings, cap, precision and device support. Agree on native vs common geometry, ROI center indexing, clipping, tie handling, numeric tolerances and handling of invalid output. | Adapter and scoring specification. |
| Approve a single native resolution, proposed RAPiD performance gate, descriptive native and grouped tables, resource budget, hardware, environment and eventual command. | Protocol freeze and decision-bearing run. |
| Verify frozen manifest revision/hashes, exact clip counts, local release inputs, GT/ROI and circle parameters, and baseline replay. | Sample and comparative claims; mismatches block full scoring. |
| Establish graph connectivity and approve a separate derivative validation design if white-box work is pursued. | Later gradient-based research only. |

## 16. Proposed implementation sequence

1. Resolve the provenance and licensing dossier for one official checkpoint. Stop if no eligible release is documented.
2. Trace the pinned inference and evaluator sources. Fill the configuration, geometry, acceptance and resource decisions in §15 and obtain review before implementation.
3. Verify inputs and implement adapters and synthetic conformance checks. Replay the baseline scorer and resolve discrepancies before comparative inference.
4. Run the fixed smoke prefix separately. Correct implementation errors against frozen fixtures, record revisions and invalidate affected runs. A protocol change requires renewed review.
5. Process the full manifest under the approved configuration, independently rescore saved predictions, reconcile counts and report both detector status and the separate gradient evidence status.

## 17. References to repository documents and source files

- **D** — [Phase 2 feasibility design](PHASE2_FEASIBILITY_DESIGN.md), especially Data and sample, Geometry, Matching and metrics, and Fixed decision rule.
- **R** — [Phase 2 feasibility results](PHASE2_FEASIBILITY_RESULTS.md), especially Overall, Circle-radius normalisation, Decision under the fixed rule, Runtime and reproducibility, and Six visualizations.
- **P** — [Phase 2 datasets](PHASE2_DATASETS.md), especially Comparison, Notes and risks, and WEPDTOF download and local release record.
- [README](../README.md), Study 2 status, Confirmatory GPU results files and Phase 2 feasibility. **M** — [execution manifest](EXECUTION_MANIFEST.json), environment, probe and target_range.
- Source entry points identified by D, R and README for later verification: `run.py`, `phase2_feasibility.py` (including `evaluate`) and `phase2_circle.py`. Their implementations were not audited for this draft. No RAPiD source file is cited as verified.
