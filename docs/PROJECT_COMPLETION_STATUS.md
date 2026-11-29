# Project completion status

Audit date: 2026-11-29. Initial branch rapid-comparison-protocol; HEAD 603ab3d.

| Phase | Status | Evidence / next dependency |
|---|---|---|
| A audit | VERIFIED COMPLETE | Frozen inputs and protected artifacts verified against their recorded identities. Focused Phase 2 tests passed. |
| B protocol | BLOCKED | Draft v0.2 approved by the researcher. Checkpoint usage evidence is required for the execution freeze. |
| C infrastructure | AWAITING APPROVAL | Frozen input bridge and runner verified with mocks. Real-data execution awaits approved scope. |
| D readiness | NOT STARTED | Readiness procedure and identity validator prepared. Researcher authorized readiness conditionally. Checkpoint usage remains unresolved. |
| E pilot | AWAITING APPROVAL | Procedure prepared for the first 16 frames (176 pairs per pass). Researcher conditionally authorized both passes. Requires applicable usage terms and readiness sign-off. |
| F full experiment | AWAITING APPROVAL | Requires successful pilot and explicit full-run approval. |
| G analysis | AWAITING APPROVAL | Paired scoring and JSON/CSV/SVG exports validated with synthetic fixtures. Research analysis requires approved complete artifacts. |
| H final report | BLOCKED | Final Markdown, HTML and PDF complete for verified findings. Robustness results remain pending. |

## Verified inventory and discrepancies
Existing modules: phase2_rapid adapter, phase2_rapid_geometry conversion/scoring interface, phase2_feasibility dataset/ROI/matching, phase2_rapid_run frozen resumable runner, phase2_rapid_aggregate bootstrap, phase2_circle radial geometry, and associated tests. Earlier attack.py/corruptions.py do not establish a RAPiD adversarial pipeline. Existing status report records completed clean comparison and earlier milestones; no clean inference rerun.

Manifest LF SHA256: 7d7b991b4947b3c6217643036a7c3d35acb538efbc3cb20dcbc6013aeada5359. Checkpoint: 246416300 bytes, SHA256 9da85a06000d66856c43c0b10629b35eedde09b0d91f5544478c6a4833a4813e. Upstream HEAD: 3e55294e0e419166bf152a15271c6b2fbd75b5cd. Environment: existing .venv, torch 2.15.0+cpu; no installations.

## Phase A verification and repository policy

The prior protocol and tracker milestone is commit `273e1e9`. The Phase A closeout and permanent policy are recorded by the commit that adds this entry and AGENTS.md. The completed evaluation is commit `53a2ec6`; its protected tree is `5f66a77855541720aa651a1a6c272079f2a91861`.

The restricted shell denied listing and reading the aggregate directory. An approved read-only shell found all five files in place (circle_coverage.json, comparisons.json, decision.json, metrics.json and summary.md) and reported a clean baseline diff. The checkout matched all 207 committed blobs: 200 byte-for-byte and seven after CRLF normalization. No recovery writes or permission changes were required.

The existing loader verified the protocol, ordered manifest and ground truth, fixed circles and both saved YOLO caches. All 200 local image digests and 32 annotation/ROI digests matched. The 200 frame logs matched the manifest in order, each marked complete. The failure log was empty. The archived overall metrics match the reported values at both IoUs. RAPiD recall at IoU 0.30 was 1,038/1,918 (54.12%). This clears the frozen 50% rule and matches the archived ACCEPT decision, with a 95% clip interval of 44.43% to 65.55%. The interval crosses the threshold. Recall for the fixed 172-frame radial subset was 83.16%, 68.94% and 41.69% from inner to outer.

Python 3.12.5 in the existing venv has NumPy, OpenCV, Pillow and CPU PyTorch. Pytest is absent. The restricted test attempt hit a fixture I/O error and was stopped. Re-running Phase 2 unittest discovery with writable TEMP/TMP in an approved shell gave 38 passes, zero failures, zero errors and one class-level skip (four checkpoint integration methods, opt-in unset). No dependency installations or inference experiments. Whole-tree whitespace validation passed with read access to the aggregates.

The older provenance document reflects an earlier unverified checksum status. The frozen protocol and local checks establish the technical identity. Checkpoint-specific permission remains unresolved, and possible source-footage overlap remains unexcluded. The draft protocol covers the required design and preserves PGD as an unresolved objective. Real-data readiness, pilot and full evaluation await their applicable approvals.

## Synthetic robustness milestone

Phase B draft refinement and the general portion of Phase C are complete. The runner validates configuration and decoded input identities, applies fixed conditions, records timing and scored rows, and atomically publishes per-pair results and per-attempt failure records. Resume rejects incompatible manifests and damaged results. Scoring export requires every expected frame and condition pair. The normal RAPiD adapter and frozen scorer were reused without edits.

Six new synthetic tests cover validation, transforms, serialization, failure and interruption recovery, paired scoring and baseline isolation. Phase 2 unittest discovery ran 44 passing tests with zero failures or errors and one class-level skip covering four opt-in integration methods. No real-data or checkpoint inference was run. This milestone changes RAPID_ADVERSARIAL_PROTOCOL.md, this tracker, phase2_rapid_robustness.py and tests/test_phase2_rapid_robustness.py.

## Frozen integration preparation

Draft v0.2 keeps the predetermined 11 conditions and the same seed. The review confirmed the BGR uint8 adapter contract and isolated identity control. It added objective readiness and pilot criteria, a resource-estimation procedure and the six outstanding approval decisions. White-box PGD remains unresolved. No usage, readiness, pilot or full-run approval was inferred.

Since e8d3572, the bridge binds the frozen manifest to verified file bytes and decoded pixel hashes and links scoring metadata to each run manifest. The planned counts are 1 readiness, 176 pilot per pass and 2,200 full pairs. It reuses unchanged inference and geometry interfaces. Paired analysis uses the existing matcher, pooling and bootstrap draws, with scene, clip and radial rows and explicit undefined estimates. It exports reproducible JSON, CSV and SVG in the run directory. Tests used temporary fixtures and mock outputs. No real-data pixels or model inference ran.

Phase 2 regression tests recorded 46 passes, zero failures, zero errors and one class-level skip covering four opt-in integration methods. Two new tests cover manifest plans and a synthetic end-to-end bridge, including identity, ROI, resume, incomplete-run rejection, metadata changes, radial coverage and deterministic exports. The protected baseline matches the evaluation commit per Git diff.

## Researcher decision and archived reporting

On 29 November 2026 Ashwin Lakshminarasimhan approved draft v0.2 and authorized readiness and the pilot subject to the conditions in the protocol approval record. The published WEPDTOF terms support the individual non-commercial research scope. The RAPiD code grant and published asset evaluation instructions leave the exact checkpoint usage terms unresolved. The full run is deferred. No inference ran, and there are no readiness, pilot or resource measurements.

The report now includes the clean comparison, paired recall difference, radial analysis, limitations and archive-only reproduction. The Markdown and HTML report and recall SVG are generated from immutable aggregate and log artifacts in 53a2ec6. Two archive-only builds produced identical Markdown, HTML and SVG bytes. No inference regression tests were rerun because the detector and scoring code are unchanged. The protected baseline was not rewritten.

## Final report and separate benchmark feasibility

Updated the existing report with a unified abstract, scope, discussion, conclusion, ethics and future work. The reproducible archive-only build prints the final PDF. Validated the paired recall difference and interval against the committed aggregates, inspected the rendered pages and verified that protected baseline files still match 53a2ec6.

The local and archived YOLO11n detection checkpoint SHA-256 matches the publisher's AGPL-3.0 asset. It is the recommended candidate for a separately authorized offline image-quality benchmark. No suitable purpose-built overhead checkpoint was verified. See [the feasibility review](ROBUSTNESS_MODEL_FEASIBILITY.md) for evidence, CPU and integration implications, and scientific limits. No weights were downloaded, no inference ran, and the separate benchmark has not been authorized or executed. Original RAPiD execution remains blocked on checkpoint terms. White-box PGD remains unresolved.

## Separate YOLO11n 1024 study

Ashwin Lakshminarasimhan authorized the separate offline study on 29 November 2026. [Protocol v1](YOLO11N_ROBUSTNESS_PROTOCOL.md) was frozen at commit `c4c5210`. The entry point reuses the archived YOLO CPU settings, upright geometry, frozen clip bootstrap and validated resumable runner. The checkpoint matched the archive and publisher asset. Full-scale execution still requires separate approval.

| Stage | Status | Complete pairs | Failures | Setup s | Processing wall s | Processing CPU s | Analysis s | Peak working set MiB | Local artifacts MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| readiness | VERIFIED COMPLETE | 1 | 0 | 2.58 | 9.40 | 9.12 | 0.00 | 409.4 | 0.07 |
| pilot | VERIFIED COMPLETE | 176 | 0 | 4.47 | 67.39 | 269.39 | 26.67 | 706.4 | 6.81 |
| repeat | VERIFIED COMPLETE | 176 | 0 | 3.87 | 65.37 | 265.62 | 35.51 | 715.2 | 6.81 |

Readiness matched the archived first frame within frozen tolerances. All 16 pilot identity controls matched their archived rows. All 352 pilot and repeat packets passed validation and resumed without rewrites. Independent passes matched transformed-pixel hashes, predictions within tolerance, ranks and exclusions. Paired statistics were identical apart from the run identity. CSV and SVG were byte-identical. Overall, scene, clip and radial exports were present. Pilot results are methodological checks, with inference restricted to the fixed pilot sample.

At IoU 0.30 the archived pilot reference had 24/138 matched eligible annotations (17.39% recall) across 16 clips. Local evidence, including per-condition storage and JSON/CSV/SVG exports, is in `results/phase2_yolo11n/robustness_v1/run-{readiness,pilot,repeat}/`. The raw records are Git-ignored.

For 2,200 pairs, scaling the slower pilot by 200/16 projects 14.0 minutes of processing and 56.1 CPU minutes at eight configured threads, plus setup and aggregation. Plan for about 25 minutes wall time including aggregation and verification. The full bootstrap may scale differently. Projected packet storage is 72.8 MiB. Reserve 100 MiB for one pass and its exports and 1.5 GiB RAM for headroom. These are estimates from the pilot, not full-run measurements.

Phase 2 regressions: 47 passed, zero failures, zero errors, one class-level skip covering four opt-in RAPiD methods. The protected clean baseline and final clean report remain unchanged. The original RAPiD study remains blocked on checkpoint terms, and white-box PGD remains unresolved.

The pilot was accepted and led to the full-run authorization below.

## YOLO11n full-run authorization

Ashwin Lakshminarasimhan approved the separate full offline 2,200-pair evaluation after accepting readiness, pilot and repeat evidence. Frozen protocol v1 remains at c4c5210. The new entry point validates the original manifest digests and saved pass records rather than repeating inference. The authorized planning budget is approximately 25 minutes wall time, 100 MiB of storage and 1.5 GiB RAM.

## Completed YOLO11n full benchmark

**VERIFIED COMPLETE.** Entry point commit `bd46a1b`. Frozen YOLO11n protocol v1 has SHA-256 `7d6eefeceae09fa9f8eabf3e7bd6c4ba7d5aeb8300068bddfb9ff744b632b0a6`. The validated run manifest digest is `f5ca510cd6246f0aa8a97f7ce9c9c75ead3a5ef6edb8578c5ed37a9e99a6af39`. The archive records the pinned dataset manifest, checkpoint, cache, environment, implementation and scoring-input identities.

| Quantity | Measured |
|---|---:|
| Expected and accepted pairs | 2,200 / 2,200 |
| Failed and skipped pairs | 0 / 0 |
| Verification-resumed packets | 2,200 |
| Total runner wall and process CPU | 16.86 / 59.16 min |
| Setup, processing and analysis wall | 18.93 / 763.38 / 165.80 s |
| Processing CPU | 3365.28 s |
| Peak working set | 732.8 MiB |
| Local run artifacts, excluding console log | 74.91 MiB |

All 200 identity controls matched the archived native order, coordinates, scores and flags within v1 tolerances. Every packet passed digest and configuration checks. Resume verified byte preservation. Clean overall counts, estimates and bootstrap intervals at both IoUs matched the original YOLO11n 1024 aggregates exactly. At IoU 0.30 clean recall was 18.61% (357/1,918). The primary pointwise 95% intervals included zero for 7 conditions, lay below it for 2 and above it for 1. Both blur recall intervals included zero.

The [aggregate archive](../report/data/yolo11n_v1.json) and CSVs include 748 pooled estimate rows and 2,040 paired metric rows. The [seven-page report](../report/report.pdf) includes pooled metrics, primary contrasts, bootstrap intervals and measured resources. Two archive-only builds reproduced Markdown, HTML, CSV and SVG byte for byte. The PDF passed seven-page layout, table caption, SVG and cross-format numerical checks. A separate analysis-only invocation resumed all 2,200 packets, performed zero inference and verified that its JSON, CSV and SVG bytes matched the original saved analysis. Phase 2 regressions recorded 47 passes, zero failures, zero errors and one opt-in RAPiD class skip. The original study remains independent. RAPiD robustness is unmeasured and white-box PGD remains unresolved.

Next action: use the completed benchmark as the reference for a separately pre-registered evaluation on independent cameras if extending generalizability.

## Submission review of the completed scope

The [final review](FINAL_RESEARCH_REVIEW.md) records the archive-only replay, independent reconstruction of 40 paired intervals and the clean primary interval, AP checks and seven-page manuscript inspection. The full report build now resolves the actual preliminary archive commit. Corrections affect presentation and reproduction. Experimental findings and frozen protocols are unchanged. The complete Phase 2 regression run passed 47 methods with one separate opt-in class skip. The two completed WEPDTOF studies are ready for scoped submission review. RAPiD robustness, white-box evaluation on WEPDTOF and cross-camera replication remain open.

The [research hurdles log](../RESEARCH_LOG.md) now summarizes the project from early experiments through submission review and points to the original detailed log in Git.

Final closeout: [handover and private backup procedure](FINAL_PROJECT_HANDOVER.md) and [research defence](RESEARCH_DEFENCE.md). Owner action remains necessary on archive visibility and backup destination.
