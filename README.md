# Panorama Stitching with SIFT + RANSAC

CityU **EE4211 Computer Vision** course project — a small, fully reproducible panorama stitcher with a quantitative evaluation on 14 image pairs, plus ablation studies and a failure analysis.

**Pipeline:** SIFT keypoints → Lowe ratio test (0.8) → RANSAC homography → bilinear warp → per-channel gain compensation → distance-weighted feathering.

![Harbour panorama (pair 13, PSNR 27.7 dB)](figures/13_harbour_stitch.jpg)

*Pair 13 — 1101 matches, 992 inliers (90.1%), reprojection RMSE 0.51 px.*

---

## Results

All 14 pairs are resized to 1600 px on the long edge. `m` = matches after the ratio test, `inl` = RANSAC inliers, `RMSE` = RMS reprojection error on inliers, `PSNR_gain` = PSNR in the overlap after gain compensation.

| # | Scene | Source | m | inl | rate | RMSE (px) | PSNR_raw | PSNR_gain | SSIM | Status |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | Campus A | ours | 674 | 321 | 0.476 | 1.34 | 20.58 | 22.92 | 0.433 | ok |
| 2 | Campus B | ours | 1273 | 989 | 0.777 | 1.61 | 19.05 | 19.75 | 0.261 | ok |
| 3 | Library indoor | ours | 712 | 508 | 0.713 | 1.26 | 20.05 | 23.17 | 0.454 | ok |
| 4 | Desktop (two laptops) | ours | 18 | 7 | 0.389 | 1.03 | 13.13 | 13.60 | 0.517 | fail |
| 5 | Desktop (retaken) | ours | 69 | 30 | 0.435 | 0.74 | 15.62 | 15.47 | 0.341 | partial |
| 6 | Ceiling lamps | ours | 40 | 6 | 0.150 | 1.07 | 13.84 | 17.28 | 0.370 | fail |
| 7 | Bookshelf | ours | 396 | 272 | 0.687 | 1.36 | 23.59 | 24.10 | 0.376 | ok |
| 8 | Blank white desk | ours | 0 | 0 | — | — | — | — | — | fail (no keypoints) |
| 9 | Potted plant (camera shift) | ours | 20 | 4 | 0.200 | — | 8.73 | 9.34 | 0.195 | fail (parallax) |
| 10 | Floor tiles | ours | 3 | 0 | 0.000 | — | — | — | — | fail (no homography) |
| 11 | Same view, ±2 EV | ours | 282 | 201 | 0.713 | 1.15 | 5.88 | 13.47 | 0.678 | photometric test |
| 12 | Prague map (planar, scanned) | OpenCV sample | 1418 | 1374 | 0.969 | 0.28 | 21.60 | 21.64 | 0.279 | ok |
| 13 | Harbour | OpenCV sample | 1101 | 992 | 0.901 | 0.51 | 22.89 | 27.72 | 0.473 | ok |
| 14 | Cathedral interior | OpenCV sample | 1108 | 984 | 0.888 | 1.22 | 24.61 | 24.98 | 0.446 | ok |

12 of 14 pairs yield a homography. The two that do not (8, 10) are kept **on purpose**: they show the boundary of the model rather than a bug.

### Ablations (same matches, three variants)

| Removal | Effect on RMSE (px) | Effect on PSNR |
|---|---|---|
| **No RANSAC** (plain least squares on all matches) | 1.26–1.61 → **30.6–806.3** | drops 0.5–9 dB |
| **No homography** (translation only) | → **39.7–942.5** | drops |
| **Nearest instead of bilinear** | unchanged | **0.00–2.03 dB** lower |
| **No gain compensation** | unchanged | up to **7.6 dB** lower |

### Photometric study (pair 11, ±2 EV)

Raw overlap PSNR is **5.88 dB**; after per-channel gain compensation it is **13.47 dB (+7.59 dB)** — while geometric ablations leave it unchanged, confirming the compensation is purely photometric. The measured gains are ≈3.5–3.8 rather than 2⁴ = 16 because the images are sRGB-encoded: 2^(4/2.2) ≈ 3.5.

One honest negative result: on pair 5 (similar exposures) gain compensation *hurts* slightly (−0.15 dB). It should therefore be enabled conditionally.

---

## Repository layout

```
stitch.py                 main pipeline + metrics + ablations (single file)
metrics.py                independent re-implementation of the metrics (cross-check)
results/                  results.csv / results.json / homographies.json (frozen snapshot)
figures/                  selected stitched images and failure cases
docs/report_data_pack.md  tables, findings, figure captions, limitations, references
docs/references.bib       BibTeX for the 6 references
tools/download_public_data.py  fetch the 3 OpenCV sample pairs used here
data/                     put your images here (not tracked, see data/README.md)
```

## Quick start

```bash
pip install -r requirements.txt

# 1) put your own pairs in data/ (naming and the PAIRS table are described in data/README.md)
# 2) or fetch the 3 public pairs
python tools/download_public_data.py

# run everything (main pipeline + 3 ablations for each pair)
python stitch.py

# run one group only (NOTE: this overwrites results.csv)
python stitch.py --pairs 13

# main pipeline only, no ablations
python stitch.py --no-ablation

# cross-check metrics (independent implementation)
python metrics.py --check        # 3 unit tests with known answers
python metrics.py --all          # writes results/metrics_crosscheck.csv
```

Outputs: `results/results.csv`, `results/homographies.json` and, per group, `<id>_stitch.jpg`, `<id>_stitch_crop.jpg`, `<id>_match.jpg`, `<id>_noRANSAC.jpg`, `<id>_nearest.jpg`, `<id>_translation.jpg`.

Tested with Python 3.13, `opencv-python-headless 5.1.0`, `numpy 2.5.4` on CPU.

## What is implemented

| Stage | Details | Where |
|---|---|---|
| Keypoints | SIFT, `nfeatures=6000`, geometric filter on SIFT scale ratio (0.8–1.25) and orientation (≤20°) | `feature_match` |
| Matching | brute-force kNN (k=2), Lowe ratio 0.8, matches from img2 to img1 | `feature_match` |
| Geometry | `cv2.findHomography` with RANSAC, threshold 4.0 px; H maps img2 → img1 | `estimate_homography` |
| Warping | canvas = union of both images, translation-compensated, `INTER_LINEAR` | `warp_canvas` |
| Photometry | per-channel gain = mean(overlap)/mean(overlap) → applied to the warped image | `gain_compensate` |
| Blending | distance-transform feathering (weights normalised over the overlap) | `feather_blend` |
| Cropping | largest axis-aligned rectangle fully inside the valid mask | `largest_inner_rect` |
| Metrics | reprojection RMSE, PSNR (grayscale, overlap only), SSIM (11×11 Gaussian, σ=1.5) | `metrics.py` |

## Findings

1. **RANSAC is necessary, not cosmetic.** With plain least squares the RMSE explodes from ~1.3 px to 30–806 px because a handful of wrong matches dominate the solution.
2. **A homography is required.** Translation-only alignment reaches 39–942 px RMSE: camera rotation introduces a projective component that pure translation cannot express.
3. **Planar scenes are the theoretical best case.** The flat map (pair 12) gives 0.969 inlier ratio and 0.28 px RMSE; natural scenes land at 1.2–1.6 px because of parallax and depth.
4. **Gain compensation fixes brightness, never geometry.** On the ±2 EV pair it adds +7.6 dB while every geometric ablation leaves the value untouched.
5. **Failure has four distinct causes**, each breaking one assumption of the model: low texture (pairs 6, 8), repeated texture/structure (4, 10), parallax from a close object or a translating camera (5, 9), and exposure difference (11).
6. **SSIM alone is misleading.** On pair 1 the no-RANSAC version scores a *higher* SSIM (0.541 vs 0.434) because heavy misalignment blurs both images towards each other. Always report RMSE and PSNR alongside.

## Dataset and attribution

* **Pairs 1–11** are photos taken for this project (campus, indoor scenes, and deliberately bad captures). **Not included in the repo** — see `data/README.md` for how to reproduce them.
* **Pairs 12–14** come from OpenCV `opencv_extra` → `testdata/stitching/` (`prague1/2.jpg`, `boat1/2.jpg`, `a1/a2.png`), **Apache License 2.0**, fetched by `tools/download_public_data.py`.

## Reproducibility note

`metrics.py` is an independent re-implementation of the metric functions, used to verify the pipeline. On pair 1 the two implementations agree on PSNR within **0.04 dB** (20.58 vs 20.62) and on RMSE within **0.07 px**; SSIM differs (0.434 vs 0.762) only because of the window definition (11×11 Gaussian vs the 7×7 uniform default of `skimage`), which is documented in `docs/report_data_pack.md`.

## Report material

`docs/report_data_pack.md` contains the tables, the 10 findings sentences, figure captions, limitations and the reference list used in the 4-page CVPR-style report. `docs/references.bib` holds the six BibTeX entries (Lowe 2004; Brown & Lowe 2007; Fischler & Bolles 1981; Hartley & Zisserman 2004; Szeliski 2006; OpenCV extra data).

## Limitations

* Two images only — no multi-view bundle adjustment.
* Assumes a pure rotation or a planar scene; parallax is not modelled.
* Global per-channel gain only (no vignetting or white-balance drift modelling).
* Parameters fixed (ratio 0.8, RANSAC 4.0 px), not tuned.

## Author

**Qiu Xiting** — City University of Hong Kong, EE4211 Computer Vision (2026/27 Semester A).
Group project; the report lists all group members.

## License

Code released under the MIT License (see `LICENSE`). The OpenCV sample images keep their own Apache-2.0 license.
