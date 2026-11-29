# Research log: hurdles, fixes and open questions

## Early experiments: could we trust the measurements?

- **Old predictions could look like new results.** A short test could overwrite a full-run summary, and cached predictions could be reused after changing the image subset, settings, random seed or input view. We separated test outputs and checked the saved settings before reusing predictions.
- **Confidence only describes boxes the detector produces.** A missed person has no confidence score. We reported recall alongside calibration, aligned the treatment of crowd annotations across metrics, and kept outcomes with no eligible observations explicitly undefined.
- **Repeated views of one image inflated the apparent sample size.** The same COCO images appeared under several conditions. We removed an independence-based significance claim and described the pooled correlations as exploratory.
- **A successful script did not guarantee a valid comparison.** Early runs exposed broken entry points, incomplete cache records and a numerical check that could pass too easily. Before the confirmatory run, we fixed the execution path and froze the statistical choices, GPU settings and production manifest. [Confirmatory results](docs/CONFIRMATORY_RESULTS.md)

## Real fisheye footage: could we compare the detectors fairly?

- **The downloaded release differed from the published counts.** Some released images lacked annotations. We sampled from annotated frames, balanced scenes and clips, and froze the ordered 200-frame sample and its file hashes. The initial download preceded dataset registration; registration was subsequently recorded. [Dataset record](docs/PHASE2_DATASETS.md)
- **Distance from the image centre was misleading on cropped views.** Using the image half-diagonal left the outer band almost empty. We used estimated lens circles where available. This gives 172 frames and 1,757 eligible annotations for radial results, versus 200 frames and 1,918 annotations for overall results. People near the edge can also differ in size, pose and visibility.
- **RAPiD and YOLO describe a person with different boxes.** RAPiD produces rotated boxes and YOLO produces upright boxes. We kept the original predictions and scored both with upright boxes, shared region-of-interest rules and one-to-one matching. We enforced the inclusive confidence cutoff and fixed the 300-box cap before exclusions. Its effect on average precision relative to uncapped scoring remains unknown. [Frozen scoring rules](docs/rapid_protocol_v1.1.md)
- **Passing the recall target was easy to overstate.** RAPiD reached 54.12% on the sample, clearing the preset 50% rule. Its 95% interval across clips was 44.43–65.55%, so recall above 50% on new clips remains uncertain.

## Image-quality benchmark: what could we run and reproduce?

- **Verifying a checkpoint did not settle its usage terms.** We identified the exact RAPiD weights, but could not verify a grant covering that asset. Further RAPiD robustness runs stayed paused. A separately authorized YOLO11n study used publisher-identified weights and fixed image-quality changes. RAPiD robustness and the WEPDTOF white-box research question remain open. [Model evidence](docs/ROBUSTNESS_MODEL_FEASIBILITY.md)
- **Five baseline files appeared deleted.** The restricted shell could not read their directory. A read-only check found all five in place and verified all 207 protected files against the original archive, accounting for Windows line endings. Temporary-directory permissions also interrupted tests. With writable temporary storage, the final suite passed 47 methods; one opt-in RAPiD class was skipped.
- **A preprocessing difference could be mistaken for an image-quality effect.** We first compared unchanged images against archived YOLO predictions. A 16-frame pilot and independent repeat agreed. All 200 full-run identity checks passed, and all 2,200 saved frame-condition records survived resume checks without rewrites. [Execution evidence](docs/PROJECT_COMPLETION_STATUS.md)
- **More image versions did not mean more independent footage.** The benchmark still covered 16 clips from 14 scenes. We resampled whole clips and paired each modified result with its clean reference. Seven of ten recall-change intervals included zero. These intervals apply individually; they neither establish equivalence nor guarantee 95% coverage for all ten changes together.

## Final review: could someone else reproduce and explain the paper?

- **The quick report update hid a broken build.** The full builder referenced a commit absent from this repository. We traced the preliminary results to the reachable commit `131b6e8`, rebuilt the paper, and made a missing YOLO aggregate stop the build. The tracked aggregates reproduce the report; exact prediction-level replay also needs the retained local files.
- **Correct numbers could still tell the wrong story.** We clarified the precision and recall denominators, removed unsupported causal claims, corrected a citation and removed machine-local links from the PDF. The review independently reproduced the clean recall-difference interval and all 40 overall paired recall and precision intervals. Generalization to independent cameras and possible training-footage overlap remain unresolved. [Final scientific review](docs/FINAL_RESEARCH_REVIEW.md)

The detailed log through 5 November 2026 remains available locally with `git show 17fe1d6:RESEARCH_LOG.md`.
