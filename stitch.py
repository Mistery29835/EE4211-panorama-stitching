"""
stitch.py — EE4211 Course Project: Panorama Stitching baseline
SIFT -> ratio test 0.8 -> RANSAC homography -> warp -> feather blend, with metrics.

Usage:
  python stitch.py                      # run all pairs found in --data
  python stitch.py --pairs 1,9          # only those groups
  python stitch.py --no-ablation        # only the main pipeline
"""
import os
import time
import json
import argparse
import numpy as np
import cv2

BASE = os.path.dirname(os.path.abspath(__file__))
PROJ = BASE  # script sits at the repo root
DEFAULT_DATA = os.path.join(PROJ, "data")
OUT = os.path.join(PROJ, "results")
MAX_W = 1600

# group -> (left/middle image pair, description)
PAIRS = {
    1: ("school_l.jpg", "school_m.jpg", "校園遠景 A"),
    2: ("school2_l.jpg", "school2_m.jpg", "校園遠景 B"),
    3: ("school3_l.jpg", "school3_m.jpg", "校園遠景 C"),
    4: ("desktop1.jpg", "desktop2.jpg", "桌面近景 A"),
    5: ("computer_1.jpg", "computer_2.jpg", "桌面近景 B（電腦，重拍）"),
    6: ("ceilinglight1.jpg", "ceilinglight2.jpg", "天花板燈具（室內低紋理）"),
    7: ("books1.jpg", "books2.jpg", "書架（豐富紋理）"),
    8: ("puretable1.jpg", "puretable2.jpg", "純白低紋理桌面（失敗類）"),
    9: ("plant1.jpg", "plant2(move right).jpg", "視差（近物 + 相機橫移）"),
    10: ("floor1.jpg", "floor2.jpg", "重複紋理（地板）"),
    11: ("exposure_p2.jpg", "exposure_m2.jpg", "同場景 ±2EV（曝光差，補充實驗）"),
    12: ("public/prague1.jpg", "public/prague2.jpg", "公開資料集 A：布拉格地圖（平面文件）"),
    13: ("public/boat1.jpg", "public/boat2.jpg", "公開資料集 B：港口船隻（OpenCV samples）"),
    14: ("public/a1.png", "public/a2.png", "公開資料集 C：哥德教堂室內（OpenCV samples）"),
}

HSTORE = {}


# ---------------------------------------------------------------- utilities
def load(path, max_w=MAX_W):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    h0, w0 = img.shape[:2]
    if w0 > max_w:
        s = max_w / w0
        img = cv2.resize(img, (int(round(w0 * s)), int(round(h0 * s))), interpolation=cv2.INTER_AREA)
    return img, (w0, h0)


def ssim(a, b, win=11):
    """Plain SSIM (Gaussian window), inputs float32 grayscale 0..255."""
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    mu_a = cv2.GaussianBlur(a, (win, win), 1.5)
    mu_b = cv2.GaussianBlur(b, (win, win), 1.5)
    sa = cv2.GaussianBlur(a * a, (win, win), 1.5) - mu_a ** 2
    sb = cv2.GaussianBlur(b * b, (win, win), 1.5) - mu_b ** 2
    sab = cv2.GaussianBlur(a * b, (win, win), 1.5) - mu_a * mu_b
    num = (2 * mu_a * mu_b + C1) * (2 * sab + C2)
    den = (mu_a ** 2 + mu_b ** 2 + C1) * (sa + sb + C2)
    return float(np.mean(num / den))


def psnr(a, b, mask):
    if mask is None or mask.sum() < 10:
        return float("nan")
    d = (a.astype(np.float32) - b.astype(np.float32))[mask > 0]
    mse = float(np.mean(d ** 2))
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def warp_canvas(img1, img2, H, interp=cv2.INTER_LINEAR):
    """Warp img2 by H into a canvas that holds img1 and the warped img2."""
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    corners = np.array([[0, 0], [w2, 0], [w2, h2], [0, h2]], dtype=np.float32).reshape(-1, 1, 2)
    warped_c = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    all_c = np.vstack([warped_c, [[0, 0], [w1, 0], [w1, h1], [0, h1]]])
    xmin, ymin = np.floor(all_c.min(axis=0)).astype(int)
    xmax, ymax = np.ceil(all_c.max(axis=0)).astype(int)
    T = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], dtype=np.float64)
    Ht = T @ H
    W, Hh = xmax - xmin, ymax - ymin
    w2img = cv2.warpPerspective(img2, Ht, (W, Hh), flags=interp, borderValue=(0, 0, 0))
    m2 = cv2.warpPerspective(np.full((h2, w2), 255, np.uint8), Ht, (W, Hh), flags=cv2.INTER_NEAREST)
    c1 = np.zeros((Hh, W, 3), np.uint8)
    m1 = np.zeros((Hh, W), np.uint8)
    c1[-ymin:-ymin + h1, -xmin:-xmin + w1] = img1
    m1[-ymin:-ymin + h1, -xmin:-xmin + w1] = 255
    return c1, m1, w2img, m2


def largest_inner_rect(mask):
    """Largest axis-aligned rectangle fully inside mask (binary 0/255)."""
    m = (mask > 0).astype(np.uint8)
    h, w = m.shape
    heights = np.zeros(w, np.int32)
    best = (0, 0, 0, 0)  # x, y, w, h
    best_area = 0
    for y in range(h):
        heights = np.where(m[y] > 0, heights + 1, 0)
        stack = []
        for x in range(w + 1):
            cur = heights[x] if x < w else 0
            start = x
            while stack and stack[-1][1] >= cur:
                xs, hh = stack.pop()
                area = hh * (x - xs)
                if area > best_area:
                    best_area = area
                    best = (xs, y - hh + 1, x - xs, hh)
                start = xs
            stack.append((start, cur))
    return best


def gain_compensate(c1, m1, c2, m2):
    """Match mean brightness of c2 to c1 over the overlap (per channel)."""
    ov = (m1 > 0) & (m2 > 0)
    if ov.sum() < 100:
        return c2, np.ones(3, np.float32)
    g = []
    for ch in range(3):
        a = c1[..., ch][ov].astype(np.float32).mean()
        b = c2[..., ch][ov].astype(np.float32).mean()
        g.append(a / b if b > 1e-3 else 1.0)
    g = np.array(g, np.float32)
    out = np.clip(c2.astype(np.float32) * g[None, None, :], 0, 255).astype(np.uint8)
    return out, g


def feather_blend(c1, m1, c2, m2):
    d1 = cv2.distanceTransform(m1, cv2.DIST_L2, 5).astype(np.float32)
    d2 = cv2.distanceTransform(m2, cv2.DIST_L2, 5).astype(np.float32)
    s = d1 + d2 + 1e-6
    w1 = (d1 / s)[..., None]
    w2 = (d2 / s)[..., None]
    out = c1.astype(np.float32) * w1 + c2.astype(np.float32) * w2
    only1 = (m1 > 0) & (m2 == 0)
    only2 = (m2 > 0) & (m1 == 0)
    out[only1] = c1[only1]
    out[only2] = c2[only2]
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- pipeline
def feature_match(g1, g2, ratio=0.8, geom_filter=True):
    t0 = time.perf_counter()
    sift = cv2.SIFT_create(nfeatures=6000)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    t_sift = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw = bf.knnMatch(d1, d2, k=2) if (d1 is not None and d2 is not None) else []
    good = [nn[0] for nn in raw if len(nn) == 2 and nn[0].distance < ratio * nn[1].distance]
    n_ratio = len(good)
    if geom_filter and good:
        keep = []
        for m in good:
            a, b = k1[m.queryIdx], k2[m.trainIdx]
            sr = b.size / max(a.size, 1e-6)
            da = abs(((a.angle - b.angle + 180.0) % 360.0) - 180.0)
            if 0.8 <= sr <= 1.25 and da <= 20.0:
                keep.append(m)
        good = keep
    t_match = (time.perf_counter() - t0) * 1000

    p1 = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    p2 = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    return dict(k1=k1, k2=k2, good=good, p1=p1, p2=p2,
                n_kp1=len(k1), n_kp2=len(k2), n_raw=len(raw), n_ratio=n_ratio,
                n_good=len(good), t_sift=t_sift, t_match=t_match)


def estimate_homography(p1, p2, use_ransac=True, thresh=4.0):
    t0 = time.perf_counter()
    if len(p1) < 4:
        return None, None, 0, (time.perf_counter() - t0) * 1000
    method = cv2.RANSAC if use_ransac else 0
    H, mask = cv2.findHomography(p1, p2, method, thresh)
    t = (time.perf_counter() - t0) * 1000
    if H is None:
        return None, None, 0, t
    if mask is None:
        mask = np.ones((len(p1), 1), np.uint8)
    return H, mask.ravel().astype(bool), int(mask.sum()), t


def reprojection_rmse(p1, p2, H, sel=None):
    if H is None or len(p1) == 0:
        return float("nan")
    proj = cv2.perspectiveTransform(p1, H).reshape(-1, 2)
    d = np.linalg.norm(proj - p2.reshape(-1, 2), axis=1)
    if sel is not None:
        d = d[sel]
    return float(np.sqrt(np.mean(d ** 2))) if len(d) else float("nan")


def translation_homography(p1, p2, mask=None):
    a = p1.reshape(-1, 2)
    b = p2.reshape(-1, 2)
    if mask is not None and mask.sum() >= 1:
        a, b = a[mask], b[mask]
    t = np.median(b - a, axis=0)
    return np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1]], dtype=np.float64), t


def run_pair(group, f1, f2, data_dir, desc="", ablations=True):
    path1, path2 = os.path.join(data_dir, f1), os.path.join(data_dir, f2)
    img1, size1 = load(path1)
    img2, size2 = load(path2)
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    fm = feature_match(g1, g2)
    # H maps img2 -> img1 (so that img2 can be warped into img1's frame)
    H, inl, n_in, t_h = estimate_homography(fm["p2"], fm["p1"], use_ransac=True)
    rmse_in = reprojection_rmse(fm["p2"], fm["p1"], H, inl)
    rmse_all = reprojection_rmse(fm["p2"], fm["p1"], H, None)

    rows = []
    stitched_ok = False
    if H is not None and n_in >= 4:
        t0 = time.perf_counter()
        c1, m1, c2, m2 = warp_canvas(img1, img2, H, cv2.INTER_LINEAR)
        overlap = (m1 > 0) & (m2 > 0)
        ga = cv2.cvtColor(c1, cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(c2, cv2.COLOR_BGR2GRAY)
        p_raw = psnr(ga, gb, overlap)
        # gain compensation then blend
        c2g, gains = gain_compensate(c1, m1, c2, m2)
        gbg = cv2.cvtColor(c2g, cv2.COLOR_BGR2GRAY)
        p_gain = psnr(ga, gbg, overlap)
        stitched = feather_blend(c1, m1, c2g, m2)
        t_warp = (time.perf_counter() - t0) * 1000
        s = ssim(ga, gbg) if overlap.sum() > 100 else float("nan")
        # auto crop
        full = ((m1 > 0) | (m2 > 0)).astype(np.uint8) * 255
        x, y, bw, bh = largest_inner_rect(full)
        if bw > 50 and bh > 50:
            cropped = stitched[y:y + bh, x:x + bw]
        else:
            cropped = stitched
        out_img = os.path.join(OUT, f"{group:02d}_stitch.jpg")
        cv2.imwrite(out_img, stitched)
        if cropped is not stitched:
            cv2.imwrite(os.path.join(OUT, f"{group:02d}_stitch_crop.jpg"), cropped)
        vis = cv2.drawMatches(img1, fm["k1"], img2, fm["k2"], fm["good"], None,
                              matchColor=(0, 255, 0), singlePointColor=(0, 0, 255),
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        cv2.imwrite(os.path.join(OUT, f"{group:02d}_match.jpg"), vis)
        p = p_gain
        stitched_ok = True
    else:
        p = s = float("nan")
        p_raw = p_gain = float("nan")
        t_warp = float("nan")
        gains = np.array([np.nan] * 3)

    if H is not None:
        HSTORE[str(group)] = dict(desc=desc, img1=f1, img2=f2,
                                 H=H.tolist(), size1=list(size1), size2=list(size2))
    rows.append(dict(group=group, desc=desc, variant="main(RANSAC,bilinear)",
                     img1=f1, img2=f2, size1=f"{size1[0]}x{size1[1]}", size2=f"{size2[0]}x{size2[1]}",
                     n_kp1=fm["n_kp1"], n_kp2=fm["n_kp2"], n_good=fm["n_good"],
                     n_inliers=n_in, inlier_ratio=(n_in / fm["n_good"] if fm["n_good"] else 0.0),
                     rmse_inlier=rmse_in, rmse_all=rmse_all,
                     psnr_db=p, psnr_raw=p_raw, ssim=s,
                     gain_r=float(gains[0]), gain_g=float(gains[1]), gain_b=float(gains[2]),
                     t_sift_ms=fm["t_sift"], t_match_ms=fm["t_match"], t_ransac_ms=t_h, t_warp_ms=t_warp,
                     stitched=stitched_ok))

    if ablations and H is not None:
        # 1) no RANSAC
        H0, _, n0, t0_ = estimate_homography(fm["p2"], fm["p1"], use_ransac=False)
        ok0 = H0 is not None and np.isfinite(H0).all()
        p0 = s0 = float("nan")
        if ok0:
            try:
                c1, m1, c2, m2 = warp_canvas(img1, img2, H0, cv2.INTER_LINEAR)
                st0 = feather_blend(c1, m1, c2, m2)
                cv2.imwrite(os.path.join(OUT, f"{group:02d}_noRANSAC.jpg"), st0)
                ov = (m1 > 0) & (m2 > 0)
                p0 = psnr(cv2.cvtColor(c1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(c2, cv2.COLOR_BGR2GRAY), ov)
                s0 = ssim(cv2.cvtColor(c1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(c2, cv2.COLOR_BGR2GRAY)) if ov.sum() > 100 else float("nan")
            except Exception:
                ok0 = False
        rows.append(dict(group=group, desc=desc, variant="ablation:no-RANSAC",
                         img1=f1, img2=f2, size1=f"{size1[0]}x{size1[1]}", size2=f"{size2[0]}x{size2[1]}",
                         n_kp1=fm["n_kp1"], n_kp2=fm["n_kp2"], n_good=fm["n_good"],
                         n_inliers=n0, inlier_ratio=float("nan"),
                         rmse_inlier=reprojection_rmse(fm["p2"], fm["p1"], H0, None), rmse_all=np.nan,
                         psnr_db=p0, ssim=s0,
                         t_sift_ms=fm["t_sift"], t_match_ms=fm["t_match"], t_ransac_ms=t0_, t_warp_ms=np.nan,
                         stitched=bool(ok0)))

        # 2) nearest neighbour interpolation
        c1, m1, c2, m2 = warp_canvas(img1, img2, H, cv2.INTER_NEAREST)
        st_nn = feather_blend(c1, m1, c2, m2)
        cv2.imwrite(os.path.join(OUT, f"{group:02d}_nearest.jpg"), st_nn)
        ov = (m1 > 0) & (m2 > 0)
        rows.append(dict(group=group, desc=desc, variant="ablation:nearest",
                         img1=f1, img2=f2, size1=f"{size1[0]}x{size1[1]}", size2=f"{size2[0]}x{size2[1]}",
                         n_kp1=fm["n_kp1"], n_kp2=fm["n_kp2"], n_good=fm["n_good"],
                         n_inliers=n_in, inlier_ratio=(n_in / fm["n_good"] if fm["n_good"] else 0.0),
                         rmse_inlier=rmse_in, rmse_all=rmse_all,
                         psnr_db=psnr(cv2.cvtColor(c1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(c2, cv2.COLOR_BGR2GRAY), ov),
                         ssim=ssim(cv2.cvtColor(c1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(c2, cv2.COLOR_BGR2GRAY)),
                         t_sift_ms=fm["t_sift"], t_match_ms=fm["t_match"], t_ransac_ms=t_h, t_warp_ms=np.nan,
                         stitched=True))

        # 3) translation only
        Ht, tvec = translation_homography(fm["p2"], fm["p1"], inl)
        c1, m1, c2, m2 = warp_canvas(img1, img2, Ht, cv2.INTER_LINEAR)
        st_t = feather_blend(c1, m1, c2, m2)
        cv2.imwrite(os.path.join(OUT, f"{group:02d}_translation.jpg"), st_t)
        ov = (m1 > 0) & (m2 > 0)
        rows.append(dict(group=group, desc=desc, variant="ablation:translation-only",
                         img1=f1, img2=f2, size1=f"{size1[0]}x{size1[1]}", size2=f"{size2[0]}x{size2[1]}",
                         n_kp1=fm["n_kp1"], n_kp2=fm["n_kp2"], n_good=fm["n_good"],
                         n_inliers=n_in, inlier_ratio=(n_in / fm["n_good"] if fm["n_good"] else 0.0),
                         rmse_inlier=reprojection_rmse(fm["p2"], fm["p1"], Ht, None), rmse_all=np.nan,
                         psnr_db=psnr(cv2.cvtColor(c1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(c2, cv2.COLOR_BGR2GRAY), ov),
                         ssim=ssim(cv2.cvtColor(c1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(c2, cv2.COLOR_BGR2GRAY)),
                         t_sift_ms=fm["t_sift"], t_match_ms=fm["t_match"], t_ransac_ms=t_h, t_warp_ms=np.nan,
                         stitched=True))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--pairs", default="")
    ap.add_argument("--no-ablation", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    groups = [int(x) for x in args.pairs.split(",") if x.strip()] if args.pairs else sorted(PAIRS)

    all_rows = []
    for g in groups:
        f1, f2, desc = PAIRS[g]
        if not (os.path.exists(os.path.join(args.data, f1)) and os.path.exists(os.path.join(args.data, f2))):
            print(f"[skip] group {g}: file missing")
            continue
        print(f"[run ] group {g}: {f1} + {f2}  ({desc})")
        rows = run_pair(g, f1, f2, args.data, desc, ablations=not args.no_ablation)
        for r in rows:
            print("   {:<28} m={:<5} inl={:<5} ratio={:<6.3f} rmse={:<6.2f} psnr={:<6.2f} ssim={:<5.3f} {}".format(
                r["variant"], r["n_good"], r["n_inliers"],
                r["inlier_ratio"] if r["inlier_ratio"] == r["inlier_ratio"] else -1,
                r["rmse_inlier"] if r["rmse_inlier"] == r["rmse_inlier"] else -1,
                r["psnr_db"] if r["psnr_db"] == r["psnr_db"] else -1,
                r["ssim"] if r["ssim"] == r["ssim"] else -1,
                "OK" if r["stitched"] else "FAIL"))
        all_rows.extend(rows)

    if all_rows:
        import csv
        csv_path = os.path.join(OUT, "results.csv")
        keys = list(all_rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in all_rows:
                w.writerow(r)
        with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
            json.dump(all_rows, f, ensure_ascii=False, indent=1)
        if HSTORE:
            with open(os.path.join(OUT, "homographies.json"), "w", encoding="utf-8") as f:
                json.dump(HSTORE, f, ensure_ascii=False, indent=1)
            print("wrote", os.path.join(OUT, "homographies.json"), f"({len(HSTORE)} groups)")
        print("\nwrote", csv_path, f"({len(all_rows)} rows)")


if __name__ == "__main__":
    main()
