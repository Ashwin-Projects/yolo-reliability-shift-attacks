# Phase 2 RAPiD checkpoint provenance

**Current verification.** The technical provenance questions below describe the original candidate review. The completed comparison used the source revision and checkpoint SHA-256 pinned in [protocol v1.1](rapid_protocol_v1.1.md), with aggregate results committed at `53a2ec6`. The [current approval record](RAPID_ADVERSARIAL_PROTOCOL.md#approval-record) maintains the separate checkpoint usage limitation and scope of future runs.

## 1. Purpose and status

**CONDITIONAL TECHNICAL CANDIDATE — NOT YET CLEARED FOR USE**

This record applies the provenance requirements in sections 4–5 of the proposed Phase 2 protocol to one release asset. External claims below are attributed to the evidence supplied for this review. No external source or checkpoint binary was independently inspected. [Phase 2 RAPiD design](PHASE2_RAPID_DESIGN.md)

## 2. Official checkpoint identity

The candidate is `pL1_MWHB1024_Mar11_4000.ckpt` from the official `duanzhiihao/RAPiD` release tagged `v0.1`. The canonical URL identifies the asset. Its bytes and SHA-256 remain unverified. [Release v0.1](https://github.com/duanzhiihao/RAPiD/releases/tag/v0.1) · [Canonical checkpoint asset](https://github.com/duanzhiihao/RAPiD/releases/download/v0.1/pL1_MWHB1024_Mar11_4000.ckpt)

## 3. Architecture and release provenance

The official implementation identifies the detector as RAPiD. Its README documents a 1024 × 1024 input for this checkpoint. The supplied evidence leaves the exact architecture configuration, loader and immutable source commit unresolved. [Official implementation and README](https://github.com/duanzhiihao/RAPiD)

## 4. Documented training datasets

For this original 2020 checkpoint, the README names **COCO, MW-R and HABBOF** as training data and reports **85.8 AP at IoU 0.5 on CEPDOF**. [Official README](https://github.com/duanzhiihao/RAPiD)

The 2022 WEPDTOF paper describes a later RAPiD benchmark configuration trained on **COCO, MW-R, HABBOF and CEPDOF**, with WEPDTOF used for evaluation. The supplied evidence does not identify those benchmark weights as the v0.1 asset. [WEPDTOF paper](https://openaccess.thecvf.com/content/WACV2022/papers/Tezcan_WEPDTOF_A_Dataset_and_Benchmark_Algorithms_for_In-the-Wild_People_Detection_WACV_2022_paper.pdf)

## 5. WEPDTOF leakage assessment

WEPDTOF comprises 16 clips from 14 YouTube videos. The candidate's documented training list omits WEPDTOF. Source-video identities across datasets and checkpoint-specific validation and selection history remain unresolved. The available evidence cannot exclude shared frames, adjacent footage or re-encodings. [WEPDTOF dataset](https://vip.bu.edu/projects/vsns/cossy/datasets/wepdtof/) · [Official README](https://github.com/duanzhiihao/RAPiD)

## 6. Source-code licence

The repository carries a modified MIT licence with an explicit non-commercial restriction. The university project page states that access to the source code for non-commercial use requires completing its access form. Completion for this study is unverified. [Official repository](https://github.com/duanzhiihao/RAPiD) · [University project page](https://vip.bu.edu/projects/vsns/cossy/fisheye/rapid/)

## 7. Checkpoint-weight licence status

No separate, explicit licence for the checkpoint weights has been verified. The source-code terms and the public release URL alone do not establish permission to use the weights for this evaluation. [Release v0.1](https://github.com/duanzhiihao/RAPiD/releases/tag/v0.1) · [University project page](https://vip.bu.edu/projects/vsns/cossy/fisheye/rapid/)

## 8. Technical eligibility assessment

The official asset, documented input size and CEPDOF result justify considering this checkpoint for feasibility evaluation. Its performance on the frozen WEPDTOF sample, compatibility with the proposed scoring pipeline and support for input gradients remain unverified. Gradient support is a separate question for later adversarial research. [Phase 2 RAPiD design, sections 6–10](PHASE2_RAPID_DESIGN.md)

## 9. Outstanding verification requirements

- Obtain weight-specific terms or written permission covering the intended non-commercial evaluation. Document applicable source-access requirements and their fulfillment.
- Establish checkpoint-specific training, validation and selection splits and compare their source imagery with the 14 WEPDTOF source videos. Record coverage and any unresolved overlap.
- Before technical use, pin the release commit and matching architecture, loader and dependencies. Verify preprocessing, coordinate conventions and postprocessing against the proposed protocol. After acquisition is authorized, record the asset digest.

## 10. Final go/no-go recommendation

**CONDITIONAL TECHNICAL CANDIDATE — NOT YET CLEARED FOR USE**

Retain the checkpoint for provenance review. Technical eligibility depends on lineage and implementation checks. Legal permission depends on evidence covering this specific weight asset. Hold use pending resolution.
