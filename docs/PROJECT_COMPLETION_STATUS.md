# Project completion status

Audit date: 2026-11-29. Initial branch rapid-comparison-protocol; HEAD 603ab3d.

| Phase | Status | Evidence / next dependency |
|---|---|---|
| A audit | VERIFIED COMPLETE | Frozen inputs and protected artifacts verified against their recorded identities. Focused Phase 2 tests passed. |
| B protocol | AWAITING APPROVAL | RAPID_ADVERSARIAL_PROTOCOL.md draft v0.2 specifies fixed conditions, seed encoding, preprocessing, paired analysis and pilot acceptance criteria. |
| C infrastructure | AWAITING APPROVAL | Frozen input bridge and runner verified with mocks. Real-data execution awaits approved scope. |
| D readiness | NOT STARTED | Readiness procedure and identity validator prepared. Real-data readiness requires approval. |
| E pilot | AWAITING APPROVAL | Procedure prepared for the first 16 frames (176 pairs per pass). Requires readiness and pilot approval. |
| F full experiment | AWAITING APPROVAL | Requires successful pilot and explicit full-run approval. |
| G analysis | AWAITING APPROVAL | Paired scoring and JSON/CSV/SVG exports validated with synthetic fixtures. Research analysis requires approved complete artifacts. |
| H final report | BLOCKED | Existing report retained; final robustness findings unavailable. |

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

Next action: record the researcher methodology decision, permitted WEPDTOF and checkpoint usage scope, and explicit one-frame readiness authorization in the protocol approval record.
