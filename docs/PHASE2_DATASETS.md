# Phase 2 datasets: real overhead fisheye images of people

Goal of Phase 2: decide whether YOLO11n can be used on real overhead fisheye images of people,
before any attack work. This document compares five candidate datasets. WEPDTOF was downloaded
on 2026-11-05 as recorded below; the other candidates have not been downloaded.

All sources were accessed on 2026-11-04. Where sources disagree, both values are given with
their source.

## Sources

- **BU VIP Lab pages** (dataset page and download page for each dataset):
  - [HABBOF](https://vip.bu.edu/projects/vsns/cossy/datasets/habbof/),
    [download](https://vip.bu.edu/projects/vsns/cossy/datasets/habbof/download)
  - [CEPDOF](https://vip.bu.edu/projects/vsns/cossy/datasets/cepdof/),
    [download](https://vip.bu.edu/projects/vsns/cossy/datasets/cepdof/download)
  - [WEPDTOF](https://vip.bu.edu/projects/vsns/cossy/datasets/wepdtof/),
    [download](https://vip.bu.edu/projects/vsns/cossy/datasets/wepdtof/download)
  - [MW-R](https://vip.bu.edu/mw-r)
- **Mirror Worlds raw videos:** [www2.icat.vt.edu/mirrorworlds/challenge/data.html](http://www2.icat.vt.edu/mirrorworlds/challenge/data.html).
  Unreachable on 2026-11-04 (connection refused, over both HTTP and HTTPS).
- **LOAF:** [project page](https://loafisheye.github.io/), [dataset page](https://loafisheye.github.io/dataset.html),
  [download page](https://loafisheye.github.io/download.html), and the paper (Yang et al.,
  ICCV 2023, [arXiv:2307.08252](https://arxiv.org/abs/2307.08252)).
- **Papers' comparison tables:**
  - Table 1 of the WEPDTOF paper (Tezcan et al., WACV 2022,
    [PDF](https://openaccess.thecvf.com/content/WACV2022/papers/Tezcan_WEPDTOF_A_Dataset_and_Benchmark_Algorithms_for_In-the-Wild_People_Detection_WACV_2022_paper.pdf)),
    abbreviated "WEPDTOF paper" below;
  - Table 1 of the LOAF paper, abbreviated "LOAF paper" below.

## Comparison

| | HABBOF | CEPDOF | WEPDTOF | MW-R | LOAF |
|---|---|---|---|---|---|
| **Official URL** | vip.bu.edu/.../habbof | vip.bu.edu/.../cepdof | vip.bu.edu/.../wepdtof | vip.bu.edu/mw-r (annotations); www2.icat.vt.edu/mirrorworlds (videos) | loafisheye.github.io |
| **Licence / terms** | Dataset page: "You may use this dataset for non-commercial purposes." Download page: Open Database License (ODbL 1.0) + Database Contents License. Cite Li et al., AVSS 2019. | Dataset page: "non-commercial purposes". Download page: ODbL 1.0 + DbCL. Cite the RAPiD paper (Duan et al., 2020). | "Non-commercial research use only" (the page also says "Creative Commons Attribution 4.0" but links the CC BY-NC 4.0 text). Cite Tezcan et al., WACV 2022. | Annotations: "You may use our annotations for non-commercial purposes." Cite MW and RAPiD. Videos: terms not checked (site unreachable). | CC BY-NC-SA 4.0 (LOAF paper). The project pages name no dataset licence; the download page asks users to read the Terms of Use, which it does not show. Faces are blurred in the public release. |
| **Commercial use** | No (dataset page) | No (dataset page) | No | No | No |
| **Registration** | Web form (name, institution, email) gives the download page | Same form | Same form plus captcha | Same form, plus the raw videos from the Mirror Worlds site | No form mentioned; Google Drive or Baidu links with an access code in the URL |
| **Annotation format** | Rotated boxes aligned with the body: one `.txt` per frame, `[class, x, y, w, h, R]`, R in degrees clockwise from vertical | Rotated boxes `[cx, cy, w, h, d]`, one COCO-like JSON per video, person IDs | Same format as CEPDOF (rotated boxes, person IDs) | Same format as CEPDOF | Radius-aligned boxes, COCO format, plus location and scene attributes |
| **Clips / scenes** | 4 clips, 2 rooms | 8 clips, 1 room (BU page and WEPDTOF paper; LOAF paper: 5 scenes) | 16 clips from 14 YouTube videos, 14 scenes | 19 clips, 7 scenes (WEPDTOF paper; LOAF paper: 6) | 51 scenes: 11 indoor, 40 outdoor (dataset page and paper text; paper table: 11 / 39; project page: 45) |
| **Frames** | 5,837 | 25,504 | 10,544 | 8,752 (WEPDTOF paper, LOAF paper, MW-R download steps); 8,572 (MW-R page text) | 42,942 (train 29,569 / val 4,600 / test 8,773) |
| **People** | 20,466 boxes; 1-6 per frame (WEPDTOF paper); 3-4 per video (BU page) | 173,073 boxes; up to 13 per frame | 93,363 boxes; 1-35 per frame; 188 identities | 22,825 boxes (LOAF paper); ~23k (MW-R page) | 457,762 boxes (LOAF paper table); 448K (project and dataset pages) |
| **Resolution** | 2,048 × 2,048 | 2,048 × 2,048 or 1,080 × 1,080 | Varies: 0.6 to 5 MP (WEPDTOF paper); max 2,592 × 1,944 (LOAF paper) | 1.1 to 2.2 MP (WEPDTOF paper); max 1,488 × 1,488 (LOAF paper) | 2,952 × 2,952; released at 512, 1k, 2k and 3k |
| **Download size** | HABBOF.zip, 3.2 GB | CEPDOF.zip, 9 GB | WEPDTOF.zip, 5.3 GB | Raw videos 1.7 GB (MW-R page); annotation size not stated | ~74 GB for all four resolutions; per-resolution sizes not stated |
| **Scene type** | Indoor (computer lab, conference room); staged | Indoor (one classroom); staged events: crowding, occlusion, low light | Indoor, in the wild (YouTube): varied cameras and lenses, occlusion, tiny people, children | Indoor (observation room, hallway) | Indoor and outdoor |

## Notes and risks

- **Licence wording differs within the BU pages.** For HABBOF and CEPDOF, the dataset page says
  non-commercial, while the download page names ODbL/DbCL. For WEPDTOF, the text says "CC BY 4.0"
  but links CC BY-NC 4.0 and says non-commercial. All five datasets allow research use, and none
  should be assumed to allow commercial use.
- **MW-R availability.** The Mirror Worlds site that hosts the raw videos refused connections on
  2026-11-04. The MW-R page says to contact the MW authors if the link has expired. Without the
  videos, the MW-R annotations cannot be used.
- **LOAF size and terms.**
  - The full release (~74 GB) is above the 10 GB limit. A single lower-resolution version may be
    smaller, but no per-resolution size is published.
  - The Terms of Use referred to on the download page are not shown on it.
  - Faces are blurred in the public release, so the images differ from what a camera records.
- **Counts differ between sources**, as shown in the table. The values from the dataset owner's
  page are given first.
- **Box type versus YOLO11n.** The four BU datasets use rotated, body-aligned boxes, and LOAF uses
  radius-aligned boxes. YOLO11n predicts axis-aligned boxes, so evaluation will need a defined
  conversion or matching rule. That choice belongs in the Phase 2 design, not here.

## Recommendation for a first study: WEPDTOF

WEPDTOF is the only candidate that meets every stated preference:

- **Research use allowed:** non-commercial research use, with citation.
- **No registration delay:** a web form with name, institution, email and captcha gives the download
  page. There is no approval step stated, and the files are hosted by BU.
- **Person boxes:** rotated, body-aligned boxes for every person, with identities; the format and
  toolkit are shared with CEPDOF.
- **Varied scenes:** 14 scenes from 14 different real-world videos, with different cameras, lenses
  and resolutions, 1-35 people per frame. Each of the other three BU datasets covers at most 7
  indoor scenes.
- **Small enough:** 5.3 GB.

The other candidates fall short as follows:

- **CEPDOF:** one room and 9 GB.
- **HABBOF:** two rooms and few people.
- **MW-R:** its video source is currently unreachable.
- **LOAF:** the most varied (including outdoor scenes), but ~74 GB with no published
  per-resolution size, and its faces are blurred.

**Limitations of WEPDTOF for this question:**
- All scenes are indoor.
- Frames within a clip are strongly correlated, so 16 clips is the effective scene-level sample size.
- The videos come from YouTube, so they may have been re-encoded and their resolution varies.

## WEPDTOF download and local release record

- **Download date:** 2026-11-05 (Asia/Calcutta).
- **Official download page:** https://vip.bu.edu/projects/vsns/cossy/datasets/wepdtof/download/
- **Archive source:** https://www.bu.edu/vip/files/WEPDTOF.zip (HTTP 200).
- **Local archive:** `data/WEPDTOF/WEPDTOF.zip`; the entire `data/WEPDTOF/` directory is gitignored.
- **Archive bytes:** 5,435,073,011.
- **SHA-256:** `21ab06344133d079ffae9b98b5836d9cdd7f01161ead533367b8986dc7f0c048`.
- **Transfer:** 465.0 seconds.
- **Registration:** the user submitted the WEPDTOF registration form on the official dataset
  page on 2026-11-05. The archive had already been downloaded earlier that day through the
  direct link on the download page, before the form was submitted. It is the same official file:
  the SHA-256 above is unchanged, and no file was downloaded again.
- **Extraction:** the `WEPDTOF/` archive prefix is removed, giving `frames/`, `annotations/`
  and `ROI_maps/` directly below `data/WEPDTOF/`. macOS resource forks and hidden metadata
  are omitted; ZIP member CRCs are checked while extracting.
- **Release content:** 10,544 JPEG frames, 16 annotation JSON files, 16 PNG ROI masks,
  93,364 person annotations; the JSON boxes are `[cx,cy,w,h,clockwise_degrees]`.
  This release has one more annotation than the published comparison-table count (93,363);
  feasibility uses the annotations as released, without deleting any to match the paper.
  The annotation `images` lists contain 10,463 frames: 81 of the 500 `it_office` JPEGs
  are absent from its JSON image list (419 listed). These unlisted frames are not treated
  as empty annotated images and are not sampled. All 16 clips still enter sampling.
- **Scene grouping fixed before inference:** 14 scenes. `jewelry_store` and
  `jewelry_store_2` form one scene; `large_office` and `large_office_2` form one scene.
  The other clips (`call_center`, `convenience_store`, `empty_store`, `exhibition`,
  `exhibition_setup`, `it_office`, `kindergarten`, `printing_store`, `repair_store`,
  `street_grocery`, `tech_store`, `warehouse`) each form one scene. Clip identities
  remain separate during sampling and reporting.
- **ROI/calibration:** all 16 clips supply ROI masks matching their image dimensions.
  The masks define annotated regions, not a calibrated fisheye circle; no calibrated
  circle center/radius is supplied. The feasibility design therefore uses image centers
  and half-diagonal normalization. ROI validity is nonzero mask intensity, as fixed in
  the design (the warehouse mask includes antialiased/intermediate values).

Source format references: the official
[WEPDTOF page](https://vip.bu.edu/projects/vsns/cossy/datasets/wepdtof/) describes excluded
peripheral regions, and the linked
[CEPDOF toolkit](https://github.com/duanzhiihao/CEPDOF_tools) specifies rotated boxes.
