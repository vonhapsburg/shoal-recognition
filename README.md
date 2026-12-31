# Shoal Recognition

**Shoal (sandbar / mid-channel bar / point bar) detection and segmentation from satellite imagery.**

A deterministic, training-free image-analysis algorithm for extracting shoal outlines from visible-light RGB satellite screenshots of the Yarlung Tsangpo (雅鲁藏布江) braided river reaches. Input: an image or a folder of images. Output: annotated image, binary mask, GeoJSON vector outlines, per-shoal statistics with metric area, and a diagnostic montage.

> 中文说明：本仓库是"基于卫星影像的洲滩识别算法 v2"。README 为英文，算法详细设计见 [`docs/algorithm_design_zh.md`](docs/algorithm_design_zh.md)（中文）。原工作名 *shoal_v2*。

---

## Highlights

- **Deterministic & explainable** — every parameter maps to a physical judgement (how yellow is still sand, how big is still a shoal, how close to water counts as shoal). No GPU, no training data, no network needed at inference.
- **Dependency-light** — core only needs `numpy` + `Pillow`. `scipy` / `scikit-image` are optional accelerators (distance transform, contour extraction).
- **Turbid-water aware** — the Yarlung Tsangpo is sediment-laden: water is often bright and beige, not dark. Water is detected by a 3-cue vote (dark / clear-green / turbid-anchored) instead of a single brightness threshold.
- **Corridor prior** — a river corridor is built from the water mask by a distance transform; candidate search is restricted to it, which removes bare sand far from the river.
- **Dual candidate paths** — closed blocks (islands) ↔ bright sand regions, corresponding to mid-channel bars vs point/bank bars; a vegetation path (GLI) covers vegetated islands.
- **Boundary refinement** — local re-classification on a narrow band around each shoal boundary.
- **Vectorisation + metric area** — GeoJSON outlines and `area_m2` via GSD = 156543.03392·cos(lat)/2^zoom; closes the loop from image to area to database.
- **Diagnostics** — 9-panel debug montage and per-image adaptive thresholds recorded in `params.json`.

## Results (measured on 707 positives, 426 negatives, 30 water-only screenshots, 80 scenes)

| Metric | v2 | v1 (previous tool) |
|---|---|---|
| Positive images with ≥1 shoal detected | **700/707 = 99.0%** | 701/707 = 99.2% |
| Negative (bare-land) images with ≥1 detection | 186/426 = 43.7% | 164/426 = 38.5% |
| Water-screenshot images with ≥1 detection | 15/30 | 13/30 |
| Median detections per positive image | 10 | 9 |

The precision–recall trade-off is a tunable Pareto frontier (spectral-verification gate):
recall 99.7% → 52.8% negative images flagged · 99.0% → 43.7% · 98.3% → 40.1% · 96.5% → 29.8%.
Default = 99.0% recall point (screening use case: a missed shoal costs more than a false positive).
For a cleaner result: `--spec-s-max 0.22` (98.3% recall / 40.1% negatives flagged).

Note on the negative set: it contains ~10% water pixels (rivers run through the "bare land" crops), so
some flagged regions may be genuine small shoals. Some detections are true shoals that the negative label
ignores. See `docs/evaluation_results_zh.md` for the full report including area calibration against the
243 shoal records from the project PDFs (detected/true area ratio median ≈ 0.3, mostly because only the
bare-sand core is enclosed).

## Quick start

```bash
pip install -r requirements.txt        # numpy, Pillow  (optional: scipy, scikit-image)
cd shoal_v2                             # not required, run from repo root as module

# single image with mask + vector + 9-panel debug montage
python -m shoal_v2.cli examples/inputs/shoal_001.png -o out --save-mask --save-vector --debug

# batch, 6 processes
python -m shoal_v2.cli examples/inputs -o out --workers 6 --save-mask --save-vector
```

Outputs:

```
out/
├── annotated/<name>.png     original + yellow fill + red contour + id
├── masks/<name>.png         binary mask (white = shoal)
├── vector/<name>.geojson    outlines (pixel coords; --lon-lat W N converts to lon/lat)
├── debug/<name>_debug.png   9-panel diagnostics (--debug)
├── shoals.csv               per-shoal stats incl. area_px, area_m2, ring_water, ...
├── candidates.csv           pre-verification candidates (spectral features)
└── params.json              per-image adaptive thresholds
```

## Method in one paragraph

`HSV + visible-light indices (VARI/GLI/pseudo-NDWI) + local texture` → **water** = union of dark-water
(`V < t1`, not reddish), clear-water (green–blue excess) and turbid-water (low saturation + smooth
texture + anchored to confirmed water); `t1,t2` come from a 3-class Otsu on V → **corridor** = pixels
within `r_corr` (distance transform) of the largest water bodies → **candidates** = enclosed blocks
(water-surround ratio, corridor fraction, bright or vegetated) ∪ bright-sand regions
(`V ≥ t_sand`, `S ≤ sat_max`) → **4-way filter** (area, near-water fraction, ring-water fraction,
shape) → **boundary refinement** (local Otsu on a ±2 px band) → **spectral verification**
(mean S ≤ 0.24, mean V ≥ t_sand−10 or ring_water ≥ 0.35, ring ≥ 0.35; edge-touching relaxed) →
**vectorise + area**.

Steps in code: `shoal_v2/core.py` (colour spaces, morphology, connected components, Otsu) ·
`water.py` · `corridor.py` · `candidates.py` · `refine.py` · `vector.py` · `detect.py` · `cli.py`.

## Key CLI options

| Option | Default | Meaning |
|---|---|---|
| `--sat-max` | 0.34 | maximum saturation of "sand" pixels |
| `--sand-margin` | 22 | sand brightness threshold ≥ water threshold + this margin |
| `--corridor-ratio` | 0.055 | corridor radius as a fraction of the short side |
| `--corridor-mode` | short_side | or `river_width` (isoperimetric diameter of main river) |
| `--surround-min` | 0.70 | minimum water-surround ratio of a closed block |
| `--min-ring-water` / `--edge-ring-water` | 0.20 / 0.10 | candidate ring-water thresholds |
| `--spec-s-max` / `--spec-v-margin` / `--spec-ring` | 0.24 / 10 / 0.35 | spectral verification gate |
| `--zoom` / `--lat-ref` | 16 / 29.3 | GSD for m² conversion (Google Earth zoom level) |
| `--no-refine` / `--no-verify` | — | disable boundary refinement / spectral verification |

Full list: `python -m shoal_v2.cli -h`; details in `docs/algorithm_design_zh.md`.

## Repository layout

```
shoal_v2/              the algorithm package (run with `python -m shoal_v2.cli`)
  README.md            Chinese parameter reference
  train_unet.py        optional PyTorch U-Net training script (stage-2, needs torch)
  dl_prep_labels.py    pseudo-label dataset preparation for the DL route
docs/
  algorithm_design_zh.md    full design document (Chinese)
  evaluation_results_zh.md  evaluation report (Chinese)
examples/              6 example inputs + annotated / masks / vector / 2 debug montages
results/               v2 detection CSVs for the four evaluation sets
scripts/              evaluation helpers
requirements.txt
```

## Evaluation helper

```bash
python scripts/summarize_results.py --images <image-dir> --csv <shoals.csv> --set pos
```

prints how many images got ≥1 detection, per-image count stats, and how many images were missed
(for a positive set) — the same metric definitions used in the report.

## Scope and limitations

- Works on true-colour visible-light imagery where the river is visible and shoals are mostly bare sand.
- Degrades when: the image contains almost no water (no corridor/ring evidence); heavily vegetated
  islands (only the closed-block outline or bare-sand part is captured); dry riverbed of sand colour
  similar to the channel; mountain shadow cast on the channel; strong per-scene illumination differences
  (always re-tune on representative images first).
- `area_m2` relies on the zoom/latitude GSD assumption. Calibrate with known shoals before ingestion:
  `GSD' = GSD · sqrt(r)` where `r` = median detected/true area ratio.
- The algorithm is not a deep model: it does not "learn from mistakes", it applies rules.
  A U-Net stage-2 recipe is scaffolded in `train_unet.py` (pseudo-labels from v2 → manual fixes → train).

## Suggested topics

`remote-sensing` · `satellite-imagery` · `image-segmentation` · `shoal` · `sandbar` · `river` · `yarlung-tsangpo` · `computer-vision`
