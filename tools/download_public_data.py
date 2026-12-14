#!/usr/bin/env python3
"""Download the three public benchmark pairs used in this project.

Source: OpenCV `opencv_extra`, directory `testdata/stitching/` (Apache-2.0).
    https://github.com/opencv/opencv_extra/tree/4.x/testdata/stitching

Usage:
    python tools/download_public_data.py [--out data/public]
"""
import argparse
import os
import sys
import urllib.request

BASE = "https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/stitching/"
FILES = ["prague1.jpg", "prague2.jpg", "boat1.jpg", "boat2.jpg", "a1.png", "a2.png"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("data", "public"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ok = 0
    for name in FILES:
        dst = os.path.join(args.out, name)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            print(f"skip  {name} (already present)")
            ok += 1
            continue
        url = BASE + name
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ee4211-project"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
                f.write(r.read())
            print(f"ok    {name}  {os.path.getsize(dst) // 1024} KB")
            ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"FAIL  {name}: {e}", file=sys.stderr)
    print(f"\n{ok}/{len(FILES)} files ready in {args.out}")
    return 0 if ok == len(FILES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
