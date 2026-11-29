# Final scientific and software review

Reviewed the completed studies at `fc9aee3` using archived results. The clean comparison and separate image-quality benchmark support submission as a bounded empirical study. The contribution is a matched, auditable comparison and a measurement of sensitivity on one overhead sample. Neither architecture-level superiority nor reliability on other installations follows from these data.

## Clean checkpoint comparison

The seed-0 sample balances scene and clip quotas and draws within temporal strata before scoring. This estimates pooled performance on the selected sample. A person appearing in multiple frames contributes multiple annotations. The 1,918 annotations are therefore neither distinct people nor independent experimental units. The feasibility study on these frames motivated the choice of RAPiD, so the comparison is conditional on that selection. Training footage independence is unestablished. Different training sets, preprocessing, NMS and box representations prevent isolation of an architectural effect.

The frozen scorer takes up to 300 score-ranked rows before exclusions and matches eligible detections to unused eligible GT within each frame, with stable tie order. TP uses the highest qualifying upright IoU, FP counts remaining eligible detections and FN counts unmatched GT. Thresholded recall pools TP/GT and precision pools TP/(TP+FP). AP averages the precision envelope over 101 recall levels down to score 0.001. Empty GT gives undefined recall and AP. Empty predictions with positive GT gives zero AP and undefined precision. The clipped upright evaluation measures a different geometry from native rotated IoU.

At IoU 0.30 the clean comparison is 1,038 versus 357 matches on identical GT. Explicit resampling of the archived clip counts reproduced the primary paired interval for the 35.51 percentage-point recall difference, 27.38 to 44.01. The RAPiD interval of 44.43–65.55% spans the mechanical 50% gate. The three radial estimates use 172 circle-covered frames, with only 95 inner-band annotations. Matching precedes attribution to radial bands. Position, scale, occlusion and scene composition can covary. The observed gradient is descriptive.

## YOLO11n image-quality benchmark

The protocol preceded readiness and pilot execution. All ten fixed modifications were reported. The repeat used the same 16 frames, testing computational repeatability. It supplied no independent validation population. The archived original invocation completed 2,200 pairs with zero failures and skips. This review replayed all 2,200 saved packets with zero new predictions, including the ordered manifest, packet checksums, identity checks, scoring and no-rewrite resume check. Recomputed statistics, CSV and SVG passed the existing byte-equality checks. Saved validation and the statistics digest matched the tracked aggregate archive.

An independent check summed per-clip TP, FP and GT for all 22 condition-by-IoU rows. Explicitly indexing clip counts by shared bootstrap draws reproduced all 40 overall paired recall and precision intervals. On 100 deterministic fixtures, weighted AP agreed with an independently expanded ranked detection list. Relative changes use the clean metric as denominator. Undefined estimates stay null and exports include finite replicate counts. Single-clip group intervals cannot measure between-clip uncertainty.

The primary blur hypothesis received no clear support from thresholded recall. Both blur intervals include zero. Seven of ten primary intervals include zero, which leaves changes in either direction compatible with those data. All are pointwise. The three intervals excluding zero do not establish family-wise discoveries. Percentile coverage may be unstable with 16 clips from 14 scenes, especially if clips from the same source are correlated. The bootstrap conditions on these clips and omits checkpoint selection, training and camera-population uncertainty.

## Findings and dispositions

| Severity | Location and evidence | Impact and disposition |
|---|---|---|
| High | The default report builder attempted to resolve absent commit `a4e3e1d` and exited before rendering. | Full archive reproduction failed. Pointed the builder and generated paper to reachable preliminary archive `131b6e8`; checked the preliminary result inputs against it and rebuilt all formats. Resolved. |
| Medium | The preliminary discussion attributed the observed contrast to perturbation direction alone and predicted an adaptive outcome without a corresponding control. | Narrowed the conclusion to the tested conditions and removed the unmeasured prediction. Resolved. |
| Medium | Table 5 associated TP and FP with a common annotation denominator. The abstract omitted the direction and uncertainty of the blur result. | Clarified the recall and precision denominators, distinguished thresholded recall from AP, and added the sampling design and limits of clip resampling to the paper. Resolved. |
| Medium | The report builder returned an empty section if the final YOLO11n JSON was absent. | A complete-looking paper could omit the completed study. The final builder now requires the archive. Resolved. |
| Medium | Seven PDF links pointed at the author's local checkout. | Kept navigable checkout links in HTML and removed local file actions from the portable PDF. Resolved. |
| Low | The paper paired the Park citation with inconsistent version metadata, claimed exhaustive independent review, and placed a general conclusion before the second study. | Updated the primary reference, qualified the audit trail and scoped the section heading. Resolved. |

No critical issue was identified. No correction changed a prediction, threshold, protocol, statistical estimate, interval or acceptance decision.

## Reproduction and submission scope

The README distinguishes two levels of reproduction. With the Git history, tracked aggregates, figures, report dependencies and supported Windows browser, another researcher can regenerate the paper and exports. Clip summaries also permit independent reconstruction of overall recall and precision contrasts. Exact rematching, AP and packet-level replay require the local prediction packets, pinned input files and environment. A fresh clone alone cannot reproduce that layer. The full entry point checks the historical readiness, pilot and repeat manifests, so its local commands assume those retained records.

The full CSV-based build and aggregate-only build were exercised. All four figures and five numbered tables appear in the seven-page paper. Numeric table cells were compared across formats. The 207 protected clean files matched `53a2ec6`. Phase 2 unittest discovery completed 47 passing test methods with zero failures and errors. One separate opt-in RAPiD class skip covered four unexecuted methods. An initial restricted-shell attempt encountered a fixture error and was stopped. The completed run used normal temporary-directory access.

The clean comparison is suitable for submission as a comparison of the evaluated checkpoints. The YOLO11n experiment is suitable as a separate non-adaptive benchmark with pointwise uncertainty. Sharing aggregate results and reproducing inference have distinct requirements. The existing usage review documents individual non-commercial use and the unresolved RAPiD checkpoint terms. Institutional or venue clearance has not been established by this audit. RAPiD robustness and its white-box objective remain open. Independent-camera replication is future work.
