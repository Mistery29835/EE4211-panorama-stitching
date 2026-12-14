#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
metrics.py — independent implementation of the evaluation metrics.

This is a second, self-contained implementation of the metric functions
(PSNR / RMSE / SSIM) used to cross-check the numbers produced by stitch.py.
It deliberately does not import stitch.py.

Usage:
    python metrics.py --check
    python metrics.py --all --data data --out results/metrics_crosscheck.csv

Notes:
    * Passed H must be the matrix from results/homographies.json (img2 -> img1).
    * PSNR is computed on grayscale, inside the overlap only, per the protocol
      documented in docs/report_data_pack.md.
"""
import argparse
import csv
import json
import math
import os

import numpy as np

try:
    import cv2
except ImportError:  # 沒裝也能跑 --check
    cv2 = None

MAXV = 255.0
K1, K2, L = 0.01, 0.03, 255.0
C1 = (K1 * L) ** 2
C2 = (K2 * L) ** 2


# ------------------------------------------------------------------ 1) MSE
def mse(a, b, mask=None):
    """Mean squared error over all channels.

    a, b : HxW or HxWxC, uint8/float
    mask : HxW bool, True = 计入（None = 全部）
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.ndim == 3:
        d2 = ((a - b) ** 2).mean(axis=2)          # 每像素跨通道平均
    else:
        d2 = (a - b) ** 2
    if mask is not None:
        if mask.sum() == 0:
            return float("nan")
        d2 = d2[mask]
    return float(d2.mean())


# ------------------------------------------------------------------ 2) PSNR
def psnr(a, b, mask=None):
    """10*log10(MAX^2 / MSE). MAX = 255 for 8-bit images."""
    m = mse(a, b, mask)
    if not np.isfinite(m) or m <= 1e-12:
        return float("inf")
    return float(10.0 * math.log10(MAXV ** 2 / m))


# ------------------------------------------------------------------ 3) SSIM
def _gauss_win(win=11, sigma=1.5):
    """1-D Gaussian, returned as separable 2-D window."""
    x = np.arange(win) - (win - 1) / 2.0
    g = np.exp(-(x ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return np.outer(g, g)


def _filt(img, k):
    """Valid convolution via FFT (no scipy dependency)."""
    h, w = img.shape
    kh, kw = k.shape
    fh, fw = h + kh - 1, w + kw - 1
    K = np.fft.rfft2(k, s=(fh, fw))
    I = np.fft.rfft2(img, s=(fh, fw))
    out = np.fft.irfft2(I * K, s=(fh, fw))
    return out[kh - 1:, kw - 1:]      # valid 区域


def ssim(a, b):
    """Standard SSIM on grayscale, 11x11 Gaussian window, sigma=1.5."""
    if cv2 is not None and np.asarray(a).ndim == 3:
        a = cv2.cvtColor(np.asarray(a), cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(np.asarray(b), cv2.COLOR_BGR2GRAY)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    k = _gauss_win(11, 1.5)
    mu1 = _filt(a, k)
    mu2 = _filt(b, k)
    s11 = _filt(a * a, k) - mu1 ** 2
    s22 = _filt(b * b, k) - mu2 ** 2
    s12 = _filt(a * b, k) - mu1 * mu2
    num = (2 * mu1 * mu2 + C1) * (2 * s12 + C2)
    den = (mu1 ** 2 + mu2 ** 2 + C1) * (s11 + s22 + C2)
    return float((num / den).mean())


# --------------------------------------------------- 4) 重投影 RMSE
def reprojection_rmse(p_src, p_dst, H, inlier_mask=None):
    """p_src: Nx2 (img2 点), p_dst: Nx2 (img1 点), H: 3x3 (img2->img1)."""
    p = np.asarray(p_src, dtype=np.float64).reshape(-1, 2)
    q = np.asarray(p_dst, dtype=np.float64).reshape(-1, 2)
    H = np.asarray(H, dtype=np.float64)
    hom = np.hstack([p, np.ones((len(p), 1))]) @ H.T
    proj = hom[:, :2] / hom[:, 2:3]
    d = np.linalg.norm(proj - q, axis=1)
    if inlier_mask is not None:
        d = d[np.asarray(inlier_mask).astype(bool)]
    if len(d) == 0:
        return float("nan")
    return float(np.sqrt((d ** 2).mean()))


# --------------------------------------------------- 5) 一組圖的完整評估
def load_img(path, max_w=1600):
    if cv2 is None:
        raise RuntimeError("需要 opencv：pip install opencv-python-headless")
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    if w > max_w:                      # 必须先缩小，H 也是在缩小后的坐标上算的
        s = max_w / w
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return img


def warp_to_ref(img2, H, size_wh):
    """用 H(img2->img1) warp，画布 = img1 与 img2 的并集，自动补平移。"""
    w, h = size_wh
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    c = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    xmin = min(0.0, float(c[:, 0].min()))
    ymin = min(0.0, float(c[:, 1].min()))
    xmax = max(float(w), float(c[:, 0].max()))
    ymax = max(float(h), float(c[:, 1].max()))
    ox, oy = int(round(-xmin)), int(round(-ymin))
    W = int(round(xmax - xmin))
    Hh = int(round(ymax - ymin))
    T = np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1]], dtype=np.float64)
    M = T @ H
    warped = cv2.warpPerspective(img2, M, (W, Hh), flags=cv2.INTER_LINEAR)
    ones = np.ones(img2.shape[:2], np.uint8) * 255
    mask = cv2.warpPerspective(ones, M, (W, Hh), flags=cv2.INTER_NEAREST)
    return warped, mask, (ox, oy)


def evaluate_pair(img1_path, img2_path, H):
    """计算 psnr_raw / psnr_gain / ssim / overlap。"""
    img1 = load_img(img1_path)
    img2 = load_img(img2_path)
    h1, w1 = img1.shape[:2]
    warped2, m2, (ox, oy) = warp_to_ref(img2, np.asarray(H, dtype=np.float64), (w1, h1))
    Hh, Ww = warped2.shape[:2]
    canvas1 = np.zeros((Hh, Ww, 3), np.uint8)
    m1 = np.zeros((Hh, Ww), np.uint8)
    y1, y2 = oy, oy + h1
    x1, x2 = ox, ox + w1
    canvas1[y1:y2, x1:x2] = img1
    m1[y1:y2, x1:x2] = 255
    overlap = (m1 > 0) & (m2 > 0)

    a = canvas1
    b = warped2
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    raw = psnr(ga, gb, overlap)          # 约定：PSNR 在灰階上算（與 SSIM 同一組輸入）

    # 2) 逐通道增益补偿后再次计算
    gains = []
    b_gain = b.astype(np.float64).copy()
    for ch in range(3):
        ma = a[..., ch][overlap].mean()
        mb = b[..., ch][overlap].mean()
        g = ma / mb if mb > 1e-6 else 1.0
        gains.append(float(g))
        b_gain[..., ch] *= g
    b_gain = np.clip(b_gain, 0, 255).astype(np.uint8)

    gbg = cv2.cvtColor(b_gain, cv2.COLOR_BGR2GRAY)
    return dict(psnr_raw=raw, psnr_gain=psnr(ga, gbg, overlap), ssim=ssim(ga, gbg),
                overlap_px=int(overlap.sum()), gains=tuple(gains))


# ------------------------------------------------------------------ check
def _check():
    import numpy as _np
    ok = True

    a = _np.full((3, 3), 100, _np.uint8)
    b = a.copy()
    b[1, 1] = 116
    p = psnr(a, b)
    e = 10 * math.log10(255 ** 2 / (16 ** 2 / 9))
    print(f"[1] PSNR   got {p:.3f}  expect {e:.3f}", "OK" if abs(p - e) < 0.01 else "FAIL")
    ok &= abs(p - e) < 0.01

    img = (_np.random.RandomState(0).rand(32, 32) * 255).astype(_np.uint8)
    s = ssim(img, img)
    print(f"[2] SSIM   got {s:.6f}  expect 1.000000", "OK" if abs(s - 1.0) < 1e-6 else "FAIL")
    ok &= abs(s - 1.0) < 1e-6

    src = _np.array([[0, 0], [10, 20], [33, 7]], float)
    H = _np.array([[1, 0, 5], [0, 1, -3], [0, 0, 1]], float)
    dst = src + _np.array([5, -3])
    r = reprojection_rmse(src, dst, H)
    print(f"[3] RMSE   got {r:.6f}  expect 0.000000", "OK" if r < 1e-9 else "FAIL")
    ok &= r < 1e-9

    print("\nALL PASS" if ok else "\nSOME FAILED")
    return 0 if ok else 1


def _all(data_dir, out_csv, h_json):
    H = json.load(open(h_json, encoding="utf-8"))
    rows = []
    for g in sorted(H, key=int):
        rec = H[g]
        p1 = os.path.join(data_dir, rec["img1"])
        p2 = os.path.join(data_dir, rec["img2"])
        r = evaluate_pair(p1, p2, rec["H"])
        r["group"] = g
        r["desc"] = rec["desc"]
        rows.append(r)
        print(f"g{g:>2} {rec['desc'][:18]:<18} psnr_raw={r['psnr_raw']:6.2f} "
              f"psnr_gain={r['psnr_gain']:6.2f} ssim={r['ssim']:.3f} ov={r['overlap_px']}")
    if out_csv:
        with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("wrote", out_csv)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/metrics_crosscheck.csv")
    ap.add_argument("--h", default="results/homographies.json")
    args = ap.parse_args()
    if args.check or not (args.check or args.all):
        raise SystemExit(_check())
    _all(args.data, args.out, args.h)
