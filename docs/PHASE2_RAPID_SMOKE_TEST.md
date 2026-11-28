# RAPiD isolated checkpoint smoke test

**PRELIMINARY TECHNICAL VALIDATION — NOT A WEPDTOF EVALUATION**

| Item | Observed status |
|---|---|
| Test status | Blocked at source acquisition. The approved clone exited with code 1 and Git reported `Could not resolve host: github.com`. Testing stopped there. |
| Source | Requested official repository `https://github.com/duanzhiihao/RAPiD`, tag `v0.1`, destination `C:/RAPiD-upstream-smoke`. No checkout completed. Commit SHA and tag unverified. |
| Checkpoint | Requested `pL1_MWHB1024_Mar11_4000.ckpt`. Expected size supplied for the test was 246,416,300 bytes. Download was never reached. Measured size and local SHA-256 are unavailable. |
| Environment | Python, PyTorch, Torchvision, NumPy, Pillow, OpenCV and CUDA availability were not checked. |
| Device | CPU requested. No device used for inference. |
| Loading and inference | Model initialization, parameter loading and inference on the bundled `images/exhibition.jpg` were never reached. |
| Detection output | No output exists. Detection count, six-column layout, finiteness, positive dimensions and confidence bounds are unmeasured. |
| Gradients | The tagged `api.py` and `models/rapid.py` were unavailable. Use of `torch.no_grad()`, prediction detachment and gradient compatibility remain unverified. |
| Licensing | The provenance record documents non-commercial source restrictions and an access form. Weight-specific permission remains unresolved. [Checkpoint provenance](PHASE2_RAPID_PROVENANCE.md) |
| Remaining blocker | GitHub hostname resolution failed during the clone. The smoke test requires access to the official source and release asset. |

## Pinned-commit retry · 2026-11-27

**COMPLETE**

**PRELIMINARY TECHNICAL VALIDATION — NOT A WEPDTOF EVALUATION**

### Acquisition and environment

The normal clone from the [official repository](https://github.com/duanzhiihao/RAPiD) succeeded with host network access. Default DNS and explicit A-record queries to both 1.1.1.1 and 8.8.8.8 resolved all five hosts. HTTPS requests to their roots returned 200 for github.com and api.github.com, 301 for raw.githubusercontent.com and codeload.github.com, and 404 for release-assets.githubusercontent.com. The latter was a response from the bare host. The actual release download succeeded. A direct HTTPS request to 1.1.1.1 with proxy bypass returned 301. The sandbox exposed proxy environment settings. Windows reported direct WinHTTP access, a disabled manual user proxy and no configured PAC URL. No network settings were changed.

| Item | Observed result |
|---|---|
| Source | Detached HEAD in `C:\RAPiD-upstream-smoke`. Local Git and the [official commit API](https://api.github.com/repos/duanzhiihao/RAPiD/commits/3e55294e0e419166bf152a15271c6b2fbd75b5cd) both returned `3e55294e0e419166bf152a15271c6b2fbd75b5cd`. |
| Checkpoint | Downloaded only [pL1_MWHB1024_Mar11_4000.ckpt](https://github.com/duanzhiihao/RAPiD/releases/download/v0.1/pL1_MWHB1024_Mar11_4000.ckpt) into the sibling checkout’s `weights` directory. The measured size matched the expected 246,416,300 bytes. Neither acquisition required a fallback. |
| SHA-256 | `9da85a06000d66856c43c0b10629b35eedde09b0d91f5544478c6a4833a4813e` (locally calculated). No publisher digest was used for comparison. |
| Runtime | Existing `C:\research\.venv`, Python 3.12.5, PyTorch 2.15.0+cpu, Torchvision 0.29.2+cpu, NumPy 2.5.4, Pillow 13.0.0, OpenCV 5.0.0, Matplotlib 3.11.2, tqdm 4.70.1 and pycocotools 2.0.11. Required imports succeeded. No packages were installed. |

### Bundled-image result

The official `Detector` initialized `rapid` with 61,523,734 trainable parameters. Initialization warned that separate ImageNet backbone weights were absent. The subsequent strict checkpoint load succeeded. The runner verified CPU placement and called `detect_one` on `images/exhibition.jpg` with `use_cuda=False` at construction, input size 1024, confidence threshold 0.30 and visualization disabled. The pinned inference path ran unmodified and required no CUDA statistics workaround.

| Check | Observed result |
|---|---|
| Returned detections | CPU float32 tensor with shape `(49, 6)`. Each row contains center x, center y, width, height, angle in degrees and confidence. |
| Numeric validation | All 294 values were finite. Minimum width was 18.5512 pixels and minimum height was 34.9730 pixels. Angles ranged from −93.8727° to 90.8716°. Confidence ranged from 0.330460 to 0.993071. All rows passed. |
| First row, rounded | `[265.331970, 273.559326, 56.877254, 100.572044, -41.533142, 0.993071]` |

### Gradient and evidence limits

The official Detector disables autograd around the model forward. The inference prediction layer also detaches its decoded output. Together these prevent backpropagation from the returned detections to the input image. Enabling autograd around the caller alone would leave both barriers in place. No differentiable path was implemented or tested. [Detector forward](https://github.com/duanzhiihao/RAPiD/blob/3e55294e0e419166bf152a15271c6b2fbd75b5cd/api.py#L138-L139) · [Prediction return](https://github.com/duanzhiihao/RAPiD/blob/3e55294e0e419166bf152a15271c6b2fbd75b5cd/models/rapid.py#L193)

This run establishes single-image execution and numeric validity only. Accuracy remains unmeasured. WEPDTOF was never evaluated. Checkpoint-specific licensing and potential overlap between training or selection imagery and the WEPDTOF videos remain unresolved. [Provenance record](PHASE2_RAPID_PROVENANCE.md)
