# Data

The images are **not** included in this repository. Put them here and `stitch.py` will pick them up.

```
data/
├── school_l.jpg      school_m.jpg
├── school2_l.jpg     school2_m.jpg
├── school3_l.jpg     school3_m.jpg
├── desktop1.jpg      desktop2.jpg
├── computer_1.jpg    computer_2.jpg
├── ceilinglight1.jpg ceilinglight2.jpg
├── books1.jpg        books2.jpg
├── puretable1.jpg    puretable2.jpg
├── plant1.jpg        plant2(move right).jpg
├── floor1.jpg        floor2.jpg
├── exposure_p2.jpg   exposure_m2.jpg
└── public/
    ├── prague1.jpg   prague2.jpg
    ├── boat1.jpg     boat2.jpg
    ├── a1.png        a2.png
```

## Group table (must match `PAIRS` in `stitch.py`)

| # | file 1 | file 2 | meant to test |
|---:|---|---|---|
| 1 | `school_l.jpg` | `school_m.jpg` | campus, coarse baseline |
| 2 | `school2_l.jpg` | `school2_m.jpg` | campus, more overlap |
| 3 | `school3_l.jpg` | `school3_m.jpg` | indoor library (best of the phone set) |
| 4 | `desktop1.jpg` | `desktop2.jpg` | repeated structure: two identical laptops |
| 5 | `computer_1.jpg` | `computer_2.jpg` | retake, close object (bottle ghosting) |
| 6 | `ceilinglight1.jpg` | `ceilinglight2.jpg` | low texture: ceiling |
| 7 | `books1.jpg` | `books2.jpg` | rich texture: bookshelf (clean success) |
| 8 | `puretable1.jpg` | `puretable2.jpg` | no texture: blank white desk |
| 9 | `plant1.jpg` | `plant2(move right).jpg` | parallax: near object + lateral camera shift |
| 10 | `floor1.jpg` | `floor2.jpg` | repeated texture: floor tiles |
| 11 | `exposure_p2.jpg` | `exposure_m2.jpg` | same view, ±2 EV (photometric study) |
| 12 | `public/prague1.jpg` | `public/prague2.jpg` | planar document (scanned map) |
| 13 | `public/boat1.jpg` | `public/boat2.jpg` | harbour, rotation only |
| 14 | `public/a1.png` | `public/a2.png` | cathedral interior, low light |

Pairs 12–14 are downloaded by `python tools/download_public_data.py`.
Pairs 1–11 are our own captures; to re-shoot them, see the protocol below.

## Capture protocol (what makes a pair succeed)

* **Stand still and only rotate** — no translation. Rotation about the optical centre keeps the homography exact.
* **Overlap 50–60%** between the two frames (~30–40° rotation).
* **No zoom change**; lock exposure and white balance; disable HDR/night modes.
* **Avoid** large uniform areas, periodic textures, and repeated identical objects.
* A pair needs at least ~4 correct matches; low-texture frames can contain as few as 1 SIFT keypoint (see pair 8).
