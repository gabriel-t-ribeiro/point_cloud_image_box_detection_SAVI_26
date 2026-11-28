# SAVIBoxes – Trabalho 1 (SAVI 2026/27)

Estimates the pose and the dimensions of boxes on a table from several RGB-D point clouds.
The assignment is in [`SAVI_26-27/Trabalho1/readme.md`](SAVI_26-27/Trabalho1/readme.md).

## Repository layout

```
AGENTS.md            rules for AI assistants working on this repo
SAVI_26-27/          professor's course repository (git submodule) – do not edit
docs/                GitHub Pages companion site (interactive extras, not a replacement for this README)
gw/                  our code
    main.py                  entry point: ./main.py --scene <folder> --num_boxes N
    registration.py          Part 1 – align the cameras (FPFH + RANSAC + ICP)
    registration_custom.py   Dinis's hand-written RANSAC, for comparison
    photometry.py            Extra  – gain/bias exposure correction across cameras
    segmentation.py          Part 2 – table plane, table frame, objects & chromaticity split
    contact_plot.py          side view of a stack fitted without / with the contact residual (Pages figure)
    segmentation_plots.py    figures of the table-plane choice (docs/assets/segmentation/)
    bounding_box.py          Part 3 – initial box per object (planes / open3d / open3d_minimal)
    optimization.py          Part 3 – joint nonlinear least-squares box fitting + split search
    optimization_plots.py    cost & convergence plots
    evidence.py              Extra  – face-evidence detector for unknown --num_boxes
    evaluation.py            errors & 3D IoU against ground_truth.json
    evaluate.py              standalone evaluator & optimization GIF generator
    benchmark_noise.py       Levels 1 & 2 sensor-noise sweep (bounding box vs. optimization)
    requirements.txt
    scenes/                  scenes generated with the simulator (not committed, see step 3)
```

## Tutorial: running the code

### 1. Get the code (with the submodule)

```bash
git clone --recurse-submodules https://github.com/gabriel-t-ribeiro/point_cloud_image_box_detection_SAVI_26.git
cd point_cloud_image_box_detection_SAVI_26
```

Already cloned without `--recurse-submodules`, or after a `git pull`:

```bash
git submodule update --init
```

### 2. Install the Python packages

```bash
pip install -r gw/requirements.txt
```

(Python 3.10+; a virtual environment is recommended: `python3 -m venv .venv && source .venv/bin/activate`.)

### 3. Generate test scenes with the professor's simulator

The scenes are about 40 MB each, so they are not in git. Generate them into `gw`:

```bash
cd SAVI_26-27/Trabalho1/simulator
./savi_box_simulator.py --batch configs/level_1.json configs/level_2.json --output ../../../gw/scenes
cd ../../../gw
```

- `configs/` has one example per level (`level_1`, `level_2`, `level_3_*`, `level_4`); `--batch configs/level_*.json` makes all of them.
- `--no_noise` gives perfect sensor data (useful to check that a method is right before tuning it for noise).
- Without `--batch` the simulator opens a window where you can move boxes and cameras and **Export scene**.

Each scene folder has `point_clouds/000.ply ...`, `rgb/`, `intrinsics.json`, `config.json` and `ground_truth.json`.

### 4. Run

From inside `gw`:

```bash
./main.py --scene scenes/level_1 --num_boxes 1
./main.py --scene scenes/level_2 --num_boxes 3 --show
```

| Option | Meaning |
|---|---|
| `--scene` | scene folder (required) |
| `--num_boxes` | number of boxes in the scene (optional: without it the number is decided by the data, see *Unknown number of boxes*) |
| `--show` | open the 3D windows of each step (close each window to continue) |
| `--registration custom` | use Dinis's RANSAC instead of Open3D's (for comparison) |
| `--output` | where to write `result.json` (default: inside the scene folder) |

`./main.py --help` shows the same.

### 5. Read the output

The program prints, for each part:

- **Part 1 – registration**: RANSAC/ICP fitness per camera and, if the scene has `ground_truth.json`, the translation (mm) and rotation (deg) error of each camera.
- **Part 2 – segmentation**: the table found, the objects found, and their precision / recall (measured on the cloud aggregated with the *true* transforms, so registration errors do not count).
- **Part 3 – boxes**: each box (`x, y, z, yaw, length x width x height` in the table frame) and, with ground truth, the errors and the 3D IoU (the metric of the presentation day).

It writes `result.json` in the format of the assignment (`cameras` with `T_camera0_camera`, `boxes` with `T_camera0_box`, `length`, `width`, `height`).

A full run takes about 3 minutes per scene (most of it is registration).

### 6. Change parameters

The parameters are at the top of each module, with a comment saying what they do:

- `registration.py`: `FEATURE_VOXEL`, `ICP_VOXEL`, `ICP_THRESHOLDS` (one value per ICP pass), `RANSAC_ATTEMPTS`, `REFINEMENT_PASSES`, and the noise filters `MAX_DEPTH`, `OUTLIER_NEIGHBOURS`, `ICP_ROBUST_KERNEL` (off by default).
- `segmentation.py`: plane and clustering thresholds (`PLANE_DISTANCE`, `MIN_TABLE_AREA`, `OBJECT_CLUSTER_EPS`, ...).
- `bounding_box.py`: outlier removal and `PERCENTILE`.
- `optimization.py`: `OUTLIER_NEIGHBOURS`, `OUTLIER_STD` (flying-pixel filter before the fit, `0` = off), `CONTACT_GAP`, `CONTACT_WEIGHT` (stacked boxes rest on the box below, `0` = off), `ACCEPT_COST_DROP`, `RESIDUAL_DBSCAN_EPS`, `F_SCALE`, ...
- `evidence.py`: `FACE_DISTANCE`, `MIN_FACE_POINTS` (when a face counts as unexplained).

## Pipeline & Results (simulator, default noise)

An interactive visual companion to this report is available in [`docs/index.html`](docs/index.html). All required methods, results, error tables, plots, and answers are documented below.

### Part 1 — Camera Registration (`gw/registration.py`)

Each RGB-D cloud is captured in its own camera frame. For each camera $i$, we estimate $T_{0,i}$ (camera $i \to$ camera `000`):

1. **Initial estimate:** FPFH features + RANSAC against neighbour $i - 1$, chained as $T_{0,i} = T_{0,i-1} T_{i-1,i}$. RANSAC runs 5 times and distinct solutions are kept as candidates. Camera `007` is also matched directly against camera `000` to close the camera ring.
2. **Coarse-to-fine ICP:** Point-to-plane ICP (`4 cm` then `1 cm`) against all already-aligned clouds; the candidate with highest fitness wins.
3. **Global refinement (3 passes):** Every camera — including camera `000` — is refined against all others, then all poses are re-expressed in the refined camera-`000` frame: $T_i \leftarrow T_0^{-1} T_i$.

| Scene | Before ring closure & cam-000 refinement | Now (mean over cameras) |
|---|---|---|
| `level_1` | 5.9 mm / 0.26° | **3.1 mm / 0.10°** |
| `level_2` | 7.1 mm / 0.40° | **3.0 mm / 0.16°** |
| `level_3_heights` | 100 mm (camera `007` lost) | **3.6 mm / 0.13°** |
| `level_3_stacked` | 120 mm (camera `007` lost) | **4.4 mm / 0.19°** |
| `level_4` | 8.3 mm / 0.36° | **2.7 mm / 0.08°** |

*Difficulties solved:* In `level_3_heights` and `level_3_stacked`, RANSAC `007 -> 006` slipped by ~1 m while `007 -> 000` succeeded every time (fixed by ring closure). Leaving camera `000` fixed caused cameras `001`–`007` to agree with each other while drifting ~0.4° relative to `000` (fixed by refining `000` and re-anchoring $T_i \leftarrow T_0^{-1} T_i$).

### Extra — Photometric Correction (`gw/photometry.py`)

When scenes are generated with `--exposure_changes`, each camera $i$ applies an unknown per-image gain and bias to R, G, and B: $c_i = s_i c + b_i$. We estimate each camera **relative to camera `000`** ($s_0 = 1, b_0 = 0$) using `scipy.optimize.least_squares` (`soft_l1`, `f_scale = 0.03`) on overlapping 3D point pairs within `5 mm` after registration (up to 3000 unclipped pairs per camera pair):

$$r_{ij} = c_i - \left[\frac{s_{i0}}{s_{j0}}(c_j - b_{j0}) + b_{i0}\right]$$

Comparing in camera $i$'s raw colour space avoids the trivial scale-shrink bias that occurs when dividing both sides by $s$. Each cloud is then corrected via $\hat{c}_i = \text{clip}((c_i - b_{i0}) / s_{i0}, 0, 1)$.

#### Impact on `level_4` with `--exposure_changes`

| `level_4` (`--exposure_changes`) | Points with no clear colour | Segmentation recall (3 boxes) | Box 3D IoU |
|---|---|---|---|
| Without correction | 16.0 % | 0.70 / 0.91 / 0.80 | 0.953 |
| With correction | **2.9 %** | **0.92 / 0.91 / 0.91** | **0.957** |

#### Estimated vs. Ground-Truth Gain ($s_{i0}$) and Bias ($b_{i0}$) on `level_4`

| Image | $s$ (estimated) | $s$ (ground truth) | $b$ (estimated) | $b$ (ground truth) |
|---|---:|---:|---:|---:|
| `001` | 1.025 | 1.027 | +0.017 | +0.016 |
| `002` | 0.779 | 0.779 | +0.009 | +0.007 |
| `003` | 0.933 | 0.935 | −0.022 | −0.024 |
| `004` | 0.917 | 0.921 | −0.081 | −0.084 |
| `005` | 0.979 | 0.983 | −0.043 | −0.047 |
| `006` | 0.968 | 0.973 | −0.045 | −0.049 |
| `007` | 1.129 | 1.179 | +0.061 | +0.044 |

*Note:* Image `007` overlaps `006` and `000` mainly on surfaces with a narrow colour range, where a slightly smaller $s$ with a larger $b$ predicts almost the same colours — the corrected colours are still accurate. On scenes without exposure changes, the solver estimates $s \approx 1, b \approx 0$ and leaves the clouds unchanged.

### Part 2 — Table Plane Detection & Object Segmentation (`gw/segmentation.py`)

#### Table plane detection

The table is the first horizontal plane, closest to camera 000 first, that (after the SVD refit) covers ≥ 60 % of its
rectangle on a 2 cm grid (`MIN_TABLE_FILL`, with the box footprints filled by `scipy.ndimage.binary_fill_holes`),
has ≥ 0.25 m², and does not lie on another table-shaped plane (stack rule: box tops are 2–60 cm above the table and
inside its rectangle). The floor (≥ 4 m²) is removed with a ±10 cm slab, and RANSAC looks for up to 12 planes.

Right table out of 6 RANSAC seeds (clouds aggregated with the true poses):

| Scene | Before | + coverage | + fill holes | + floor removal | + stack rule, 8 planes | + 12 planes (now) |
|---|---|---|---|---|---|---|
| levels 0–4 (6 scenes) | 36/36 | 36/36 | 36/36 | 36/36 | 36/36 | **36/36** |
| big_boxes | 2/6 (4 crashes) | 0/6 | 2/6 | 2/6 | 6/6 | **6/6** |
| big_boxes_edge | 0/6 | 0/6 | 5/6 | 4/6 | 4/6 | **6/6** |
| big_boxes_flush | – | – | – | 1/6 | 5/6 | **6/6** |
| tops_flush | – | – | – | 6/6 | 6/6 | **6/6** |

The `big_boxes*` and `tops_flush` scenes are stress tests: four boxes of the same height whose tops together look
like a table. Checking for points under a plane (`BELOW_CHECK`) did not separate tables from box tops (41 % vs
38–50 % of cells), so it is off.

End to end on `stress_test3` (8 boxes, stacks of 2–3; `--num_boxes 8`, 3 runs of each version, estimated camera poses):

| Version | Right table | Box IoU per run | Mean IoU |
|---|---|---|---|
| before the fix (`e3d8c51`) | 1/3 | 0.965, 0.089 (box tops chosen, 0.54 × 0.42 m), 0.000 (a 4.34 × 0.55 m band chosen) | 0.351 |
| now | 3/3 | 0.963, 0.959, 0.967 | 0.963 |

The third run before the fix and the first one now had identical camera poses (3.59 mm / 0.192°): same input, wrong
table and no boxes before, right table and 0.963 now. When the old code found the table its fit was as good (0.965):
the fitting code did not change.

![big_boxes: candidate planes](docs/assets/segmentation/big_boxes_candidates.png)
![big_boxes: coverage grid without / with hole filling](docs/assets/segmentation/big_boxes_coverage.png)

Regenerate with `./segmentation_plots.py --scene <scene> --poses true --seed 0 --output_dir ../docs/assets/segmentation`
(from `gw/`). Interactive version: section 3 of the GitHub Pages site ([`docs/index.html`](docs/index.html#table)).

#### Separating objects on the table (Levels 1–4)

1. **Table frame:** Origin at the centre of the table top, $+z$ up, $+x$ along the long side (`cv2.minAreaRect`).
2. **Crop:** Keep points more than `8 mm` above the table and inside its footprint.
3. **Euclidean clustering:** DBSCAN (`cluster_dbscan`, `eps = 1.5 cm`).
4. **Colour split (Level 4):** Touching boxes of different colours form one geometric cluster. Projecting RGB into chromaticity $(r, g) = (R, G)/(R + G + B)$ removes illumination/shading differences between tops and sides. Real box colours appear as sharp peaks in the 2D chromaticity histogram (2–9 % of cluster points in the peak bin vs. ~0.01 % for mixed seam colours), so a `0.3 %` threshold isolates them. Each point is assigned to its nearest peak within `0.06` and each colour group is clustered again. Single-colour clusters are left untouched, so Levels 1–3 are unaffected.

### Part 3 — Box Fitting & Least-Squares Optimization (`gw/bounding_box.py`, `gw/optimization.py`)

#### Initial box estimate (`--bbox planes` vs. `open3d` / `open3d_minimal`)

Open3D's oriented bounding box (`open3d` / `open3d_minimal`) encloses all points, so extreme noisy points inflate the box and PCA axes can tilt along point-cloud diagonals. Our default initializer (`--bbox planes`) fits each box directly from its faces in the table frame using per-point surface normals:
- **Top:** histogram peak of vertical-normal points ($|n_z| > 0.95$) in the top `3 cm`, then median within `4 mm`.
- **Yaw:** circular mean of horizontal wall normals ($|n_z| < 0.3$) via $\text{yaw} = \frac{1}{4}\arg\sum e^{4i\theta}$, followed by a refinement pass dropping normals $> 10^\circ$ off.
- **Walls:** median position along each wall normal ($|n \cdot \text{axis}| > 0.8$).
- **Bottom:** table plane (`z = 0`) if within `2 cm`, otherwise 1st percentile.

#### Joint nonlinear least-squares optimization

Each box is parameterized by 7 variables in the table frame: $(x, y, z, \text{yaw}, L, W, H)$. All boxes are optimized jointly with `scipy.optimize.least_squares` (`loss="soft_l1"`, `f_scale = 0.01 m`) combining five residual terms:
1. **Point-to-surface distance:** For each point $q$ in a box's local frame, with $d = |q| - \frac{1}{2}(L, W, H)$,
   $$D(q) = \|\max(d, 0)\|_2 + |\min(\max_k d_k, 0)|$$
   Points take the minimum distance across boxes (no hard outer association loop). Penalizing interior points (the second term) prevents a box from swallowing points at zero cost.
2. **Face support (box $\to$ points):** $6 \times 6$ sample points on every visible face must have a nearby cloud point. Without this, boxes grow into empty space for free (on `level_4`, three thin slabs covering the footprint achieved IoU `0.142`).
3. **Non-overlap:** Penetration depth between every pair of boxes via the Separating Axis Theorem (SAT).
4. **Size regularization:** Small pull on $L + W$ to break ties on unobserved faces.
5. **Colour residual (Level 4):** $\frac{\sigma_g}{\sigma_c}\|c - c_k\|_2$ ($\sigma_g = 2\text{ mm}, \sigma_c = 0.15$), where a full colour mismatch costs ~`6 mm` — enough to lock the seam between flush boxes without pulling points off their geometric surface.

**Split search (Level 3):** When fewer boxes exist than `--num_boxes`, boxes are added one at a time by testing candidate splits (new box on unexplained points, trimming, horizontal or vertical splits) on a 12 000-point sample, selecting the lowest-cost candidate, and refining the winner on a 60 000-point sample followed by a full-cloud polish.

![level_3_heights: start](docs/assets/optimization/level_3_heights_1_start.png)
![level_3_heights: split search](docs/assets/optimization/level_3_heights_2_split_search.png)
![level_3_heights: final fit](docs/assets/optimization/level_3_heights_3_final.png)
![level_3_heights: cost per iteration](docs/assets/optimization/level_3_heights_4_cost.png)

*End-to-end optimization on `stress_test3` (8 boxes in 4 clusters, mean 3D IoU `0.967`, green = estimated, red = ground truth):*

![stress_test3 optimization animation](docs/assets/optimization/stress_test3_fit.gif)

#### Results across Levels 1–4 (3D IoU, same segmentation and camera poses)

| Scene | `open3d` OBB | `open3d_minimal` OBB | Ours (`planes`) | Least squares (`optimization`) |
|---|---:|---:|---:|---:|
| `level_1` | 0.707 | 0.902 | **0.977** | **0.977** |
| `level_2` | 0.603 | 0.886 | **0.985** | 0.984 |
| `level_3_aligned` | 0.271 | 0.312 | 0.336 | **0.632** |
| `level_3_heights` | 0.278 | 0.303 | 0.484 | **0.976** |
| `level_3_rotated` | 0.190 | 0.201 | 0.279 | **0.977** |
| `level_3_widths` | 0.224 | 0.284 | 0.309 | **0.967** |
| `level_3_stacked` | 0.601 | 0.898 | **0.974** | 0.972 |
| `level_4` | 0.498 | 0.894 | 0.913 | **0.966** |

- **Levels 1 & 2:** One box per cluster with clean faces; `planes` and `optimization` both reach `0.977`–`0.985` IoU and beat Open3D's bounding boxes by `+0.07` to `+0.38`.
- **Level 3 (same-colour touching boxes):** Every single-box bounding-box method fails on merged clusters (`0.19`–`0.48`), whereas the least-squares split search recovers `level_3_heights` (`0.976`), `level_3_rotated` (`0.977`), `level_3_widths` (`0.967`), and `level_3_stacked` (`0.972`).
- **Why `level_3_aligned` is fundamentally unsolvable (`0.632`):** Two identical-colour, equal-width, equal-height boxes placed completely flush share coplanar top and side faces. There is no geometric step and no colour boundary in the point cloud, so any split plane along the shared length explains all 3D points with identical cost.

#### Unknown number of boxes (no `--num_boxes`): three fixes

Without `--num_boxes`, `evidence.py` finds the faces (tops and walls, from the point normals) that no box explains, and a cluster gets another box only if a split candidate lowers its cost by more than `ACCEPT_COST_DROP = 30 %`. Two problems showed up on our scenes.

**1. `level_3_widths`: the side-by-side split was never proposed (IoU `0.25`).** One box fitted over the two touching boxes has a yaw `~2.4°` off (the footprint is T-shaped), so *all* its walls are more than `FACE_DISTANCE = 5 mm` from the data: 4 regions of unexplained faces. `_propose_split_candidates` clustered them again with DBSCAN (`3 cm`) together with the high-residual points; the walls meet at the corners, so this gave one cluster around the whole box. The carve candidate keeps the part of the box on the far side of the cluster (5th–95th percentiles along the box axes) — with the cluster everywhere, nothing was left, and it returned `None`. Only the equal halves (a real local minimum: `soft_l1` barely pulls on a wall 5 cm away) and the z split remained, and the z split won with one box floating 2 cm above the other. The cost was not the problem: started from the true boxes it is `0.0146`, against `0.2248` for the stacked answer.
**Fix:** one carve candidate per region of unexplained faces (each region is one wall, so it has a far side). The region of the narrow box's wall gives exactly the true boxes.

**2. `stress_test3`: the bottom of the floating box went 8 mm down.** It is not the table snap (that only applies to boxes that start below `TABLE_Z_SNAP = 2.5 cm`). No camera sees the bottom of a floating box, so no points hold that face, and ~100 mixed pixels under its edge (where the depth jumps from the box to the table behind it) pulled it down: the point term is lowest with the bottom at `9.0 cm` instead of `10.0 cm`.
**Fix (S1):** statistical outlier removal before the fit, the same filter as `bounding_box.py`: for every point the mean distance $\bar d_i$ to its `OUTLIER_NEIGHBOURS = 20` nearest neighbours; points with $\bar d_i > \mu + 2\sigma$ (`OUTLIER_STD = 2.0`) are removed (2.7 % of the points on `stress_test3`, 0.1 s). We also tested **S2** (treat the bottom face as never seen: no face-support residual) and **S3** (after the fit, the bottom of a box resting on nothing = 1st percentile of its wall points):

| Part 3 only, true camera poses | `stress_test3` IoU | raised boxes: z / H error (mm) — stacked, **floating**, stacked | `stress_test3` time | 10 scenes |
|---|---:|---|---:|---:|
| before the fixes | 0.978 | +3/−3, **−8/+8**, +3/−3 | 21.8 s | 33.4 s |
| **S1 (kept)** | **0.987** | +2/−2, **+2/−2**, +2/−2 | **16.5 s** | **29.1 s** |
| S2 | 0.977 | +3/−3, −8/+8, +3/−3 | 22.1 s | 32.9 s |
| S3 | 0.982 | +3/−3, +3/−3, +3/−3 | 23.0 s | 33.7 s |
| S1 + S2 | 0.941 | +2/−2, +2/−2, **+12/−13** | 17.4 s | 29.9 s |
| S1 + S3 | 0.986 | +2/−2, +3/−3, +2/−2 | 16.6 s | 29.2 s |

S2 does nothing for the floating box (the stray points act through the point term) and breaks the small cube on top of the stack: its bottom-face samples were what held its bottom. S3 fixes the floating box alone but adds nothing to S1. S1 also makes the fit faster (fewer stray points to explain).

**3. `stress_test3`: the stacked boxes ended a few mm above the box below.** After S1 the box on box 1 sat `2.2 mm` above it and the small cube `4.8 mm` above its support (true poses; tops within `0.1 mm`). The optimizer has no notion of "resting": the bottom of a stacked box is never seen, its face samples are hidden (they touch the box below), so only the few wall points right next to the seam place it, among thousands of others: with the cube's bottom anywhere between `224` and `228 mm` the cost changes by `0.2 %`, and the fit stops somewhere in that flat valley. A gap costs nothing. For the table we already assume contact (`TABLE_Z_SNAP`).
**Fix:** the same assumption for boxes on boxes. At the start of each fit, `_contacts()` finds every box whose bottom starts within `CONTACT_GAP = 1 cm` of another box's top with its centre over that box (same cluster or a neighbouring one), and `_fit_boxes` adds the residual `CONTACT_WEIGHT · (bottom − top of the support)` (`CONTACT_WEIGHT = 100`). A floating box has nothing under it and is left alone.

| Part 3 only, true poses, same input | `stress_test3` IoU | on box 1: z / H error, IoU | cube on top: z / H error, IoU | floating box | `level_3_stacked` | time, 10 scenes |
|---|---:|---|---|---|---:|---:|
| S1, no contact | 0.980 | +2.2/−2.1 mm, 0.968 | +4.8/−4.7 mm, 0.928 | +2.4/−2.4 mm, 0.984 | 0.994 | 30.9 s |
| **S1 + contact (kept)** | **0.994** | **+0.0/−0.0 mm, 0.999** | **+0.0/+0.0 mm, 0.992** | +2.0/−2.0 mm, 0.986 | **0.999** | 34.0 s |

![stress_test3 stack, side view, without and with the contact residual](docs/assets/optimization/stress_test3_contact.png)

*Side view of the `stress_test3` stack (points in a 6 mm slice through it, true poses; green = fit, red dashed = ground truth). Without contact the box on box 1 sits `2.4 mm` and the cube `2.7 mm` above their supports, although the cube's wall points reach the seam (zoom); with the contact residual both gaps are `0.0 mm`. Made with `cd gw && ./contact_plot.py --output ../docs/assets/optimization/stress_test3_contact.png` (~50 s; seeded segmentation, so the gaps differ slightly from the table above).*

The other 8 scenes are unchanged. (This table and the last column below come from a rebuilt input: Open3D's RANSAC in the segmentation is not seeded, so `stress_test3` without contact gave `0.980` here instead of `0.987`.)

**Tested, not kept: weighting each point by its depth noise.** The simulator adds depth noise $\sigma = \texttt{depth\_std}\cdot z^2$ (`savi_box_simulator.py`; $z$ = depth along the camera's optical axis), the usual model of an RGB-D camera, so a point at 1.5 m is 2.25× noisier than one at 1 m. Least squares assumes the same $\sigma$ for every residual; the textbook fix is to divide each residual by its own $\sigma$ (as `GEOMETRY_SIGMA` / `COLOUR_SIGMA` do for the two kinds of error): $r_i \to r_i\,(z_{ref}/z_i)^2$, with $z_{ref}$ the median depth (so the weights average ~1 and `F_SCALE` keeps its meaning). Which camera saw a point is lost in the aggregation, so $z_i$ was its depth in the nearest camera that has it in front (occlusions ignored). Only the distance term was weighted, not the colour term.

| `stress_test3`, Part 3 only | mean IoU | box 1 / box 7 IoU | Part 3 time |
|---|---:|---:|---:|
| true poses, no weighting | **0.994** | **0.998 / 0.990** | 25.7 s |
| true poses, depth weighting | 0.992 | 0.985 / 0.985 | **16.0 s** |
| estimated poses, no weighting | **0.978** | **0.988 / 0.983** | 20.0 s |
| estimated poses, depth weighting | 0.977 | 0.979 / 0.978 | **16.0 s** |

On the other 9 scenes (true poses) the IoU changed by at most `0.001`; all 10 took `26.2 s` instead of `35.3 s`. No gain in accuracy, for two reasons: the 2 mm voxel averaging over 8 cameras leaves little random noise (and the weights only vary over about $(1.5/1.0)^2$, while every face has thousands of points), and what is left is mostly camera misalignment — a systematic offset between the clouds, which a random-noise $\sigma$ does not describe. The only gain was speed (down-weighting the noisiest points smooths the cost, so `least_squares` stops sooner), not worth `−0.001` to `−0.013` IoU on some boxes. The two touching boxes 1 (brown) and 7 (purple) are where the end-to-end runs vary: their shared wall moves a few mm with the registration (with the true poses both are `0.99`+), so the colour box is not grown by colour noise or the overlap term.

All 10 scenes, no `--num_boxes`, Part 3 only with the true camera poses (so registration does not change the comparison):

| Scene | boxes found / true | before | + carve per region | + S1 | + contact (current) |
|---|---:|---:|---:|---:|---:|
| `level_0_empty` | 0 / 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| `level_1` | 1 / 1 | 0.998 | 0.998 | 0.999 | 0.999 |
| `level_2` | 3 / 3 | 0.998 | 0.998 | 0.999 | 0.999 |
| `level_3_aligned` | 1 / 2 | 0.350 | 0.350 | 0.350 | 0.350 |
| `level_3_heights` | 2 / 2 | 0.989 | 0.989 | 0.991 | 0.992 |
| `level_3_rotated` | 2 / 2 | 0.999 | 0.999 | 0.999 | 0.999 |
| `level_3_widths` | 2 / 2 | **0.252** | **0.993** | 0.994 | **0.994** |
| `level_3_stacked` | 2 / 2 | 0.993 | 0.993 | 0.994 | **0.999** |
| `level_4` | 3 / 3 | 0.996 | 0.996 | 0.997 | 0.998 |
| `stress_test3` | 8 / 8 | 0.978 | 0.978 | **0.987** | **0.994** |
| time, all 10 scenes | | 33.4 s | 32.8 s | 29.1 s | 34.0 s |

`level_3_aligned` finds 1 box: the two boxes are flush with the same height and colour, so no face is left unexplained and no box is invented. End to end on `stress_test3` (estimated camera poses, `./main.py --scene scenes/stress_test3`): with S1, 8/8 boxes, mean IoU `0.965`–`0.969`, floating box `0.928 → 0.953`–`0.970`, `83`–`94 s`; with the contact residual too, mean IoU `0.974`, box on box 1 `0.950 → 0.981`, cube `0.916 → 0.964`, both gaps `0.0 mm`, `100 s` in total (registration `72 s`, segmentation `4 s`, boxes `24 s`). The two touching boxes on the table lost ~0.015 in that run (their shared wall moved 4 mm): registration noise, since with the true poses both improve with contact (`0.994 → 0.998`, `0.983 → 0.990`).

**Parameter convergence.** `optimization_params.png` used to show only the final fit, which starts from boxes the search had already fitted, so every line was flat. It now follows the fits that made the result: each cluster's first fit, the accepted split candidate of each round (found in the trace: the candidate whose boxes are where the next fit of that cluster, or the final fit, starts) and the final fit. Each box is drawn as its distance to its final value (log scale), so the plot needs no ground truth:

![stress_test3: parameter convergence over the accepted fits](docs/assets/optimization/stress_test3_params.png)

*`stress_test3`: cluster 1 starts as one box (Boxes 1–4 together, ~13 cm off) and gains a box at each accepted split (a new line starts where the split puts it); cluster 2 gets its second box at `c2 split 6/8`; in the final fit the stacked boxes settle onto their supports (contact residual) and the last millimetres go. Rejected candidates are left out.*

#### Level 4: Colour-Corruption Stress Test (3 Approaches Compared)

To measure how much each Level 4 approach depends on accurate point colours, we randomly corrupted 0 %, 10 %, 20 %, and 30 % of object points before segmentation by assigning them the colour of *another* box, then ran the full pipeline:

| Approach \ Corrupted points | 0 % (real scene) | 10 % | 20 % (stress) | 30 % (stress) |
|---|---:|---:|---:|---:|
| 1. Split by colour $\to$ bounding box (`planes`) | 0.913 | 0.919 | **0.819** | **0.463** |
| 2. Split by colour $\to$ fit each box (fixed association) | **0.966** | 0.963 | 0.640 | 0.243 |
| 3. Colour in the objective (ours) | **0.966** | **0.966** | 0.642 | 0.462 |
| Geometry only (no colour term) | 0.959 | 0.959 | 0.561 | 0.253 |

- **Why we keep Approach 3:** Approach 1 only leads at 20–30 % wrong colours (far harsher than simulator noise: after photometric correction only `2.9 %` of points lack a clear colour, mostly at seams). On real scenes it loses `0.053` IoU (`0.913` vs. `0.966`), and on same-colour touching boxes (Level 3) bounding boxes cannot split the cluster at all. At 20–30 % corruption, the drop in Approaches 2 and 3 comes from corrupted initial colour groups rather than the optimizer itself — when initialized from clean boxes, Approach 3 still reaches `0.965`.

![level_4: start](docs/assets/optimization/level_4_1_start.png)
![level_4: final fit](docs/assets/optimization/level_4_2_final.png)
![level_4: cost per iteration](docs/assets/optimization/level_4_3_cost.png)

#### Levels 1 & 2: Bounding Box vs. Optimization & Noise Sensitivity

To treat the bounding-box baselines fairly against optimization, `gw/bounding_box.py` applies statistical outlier removal (`remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)`) before computing `open3d`, `open3d_minimal`, and `planes`.

We generated Level 1 (1 box) and Level 2 (3 separated boxes) scenes with `savi_box_simulator.py` across 5 noise multipliers (`0.0x` = `--no_noise`, `0.5x`, `1.0x` = `base.json` default, `2.0x`, `3.0x` scaling `depth_std`, `flying_pixels`, `edge_dropouts`, `color_std`, `blur_px`, and `misalignment_px`):

#### Level 1 (1 box)

| Noise | `open3d` IoU (Pos / Yaw) | `open3d_minimal` IoU (Pos / Yaw) | `planes` IoU (Pos / Yaw) | `optimization` IoU (Pos / Yaw) |
|---|---|---|---|---|
| `0.0x` (no noise) | 0.743 (9.4 mm / 2.17°) | 0.996 (0.2 mm / 0.00°) | **0.997** (0.2 mm / 0.01°) | **0.997** (0.2 mm / 0.00°) |
| `0.5x` | 0.842 (1.8 mm / 3.31°) | 0.944 (1.2 mm / 0.01°) | **0.992** (0.6 mm / 0.03°) | **0.992** (0.6 mm / 0.01°) |
| `1.0x` (default) | 0.762 (3.1 mm / 5.23°) | 0.888 (2.8 mm / 0.11°) | **0.966** (2.2 mm / 0.14°) | 0.965 (2.1 mm / 0.10°) |
| `2.0x` | 0.522 (23.8 mm / 8.24°) | 0.701 (18.7 mm / 0.10°) | 0.693 (32.6 mm / 0.51°) | **0.711** (30.7 mm / 0.03°) |
| `3.0x` | 0.000 (table seg. failed) | 0.000 (table seg. failed) | 0.000 (table seg. failed) | 0.000 (table seg. failed) |

#### Level 2 (3 separated boxes)

| Noise | `open3d` IoU (Pos / Yaw) | `open3d_minimal` IoU (Pos / Yaw) | `planes` IoU (Pos / Yaw) | `optimization` IoU (Pos / Yaw) |
|---|---|---|---|---|
| `0.0x` (no noise) | 0.631 (13.2 mm / 11.70°) | 0.997 (0.1 mm / 0.00°) | **0.998** (0.1 mm / 0.01°) | **0.998** (0.1 mm / 0.00°) |
| `0.5x` | 0.632 (7.2 mm / 18.35°) | 0.929 (1.3 mm / 0.14°) | **0.994** (0.4 mm / 0.02°) | **0.994** (0.4 mm / 0.01°) |
| `1.0x` (default) | 0.574 (14.4 mm / 17.28°) | 0.881 (2.3 mm / 0.16°) | **0.986** (0.8 mm / 0.07°) | 0.985 (0.8 mm / 0.06°) |
| `2.0x` | 0.630 (9.8 mm / 7.27°) | 0.797 (4.4 mm / 0.65°) | 0.957 (2.4 mm / 0.46°) | **0.958** (2.3 mm / 0.48°) |
| `3.0x` | 0.098 (200.9 mm / 34.19°) | 0.145 (191.9 mm / 34.87°) | 0.044 (123.0 mm / 37.96°) | **0.204** (202.0 mm / 33.03°) |

![Noise sensitivity: Bounding Box vs. Optimization](gw/noise_sensitivity.png)

**Does optimization bring any advantage over the bounding box on Level 1 & 2, and from what noise level?**
- **At `0.0x` (no noise):** No — `open3d_minimal` (`0.996`–`0.997`), `planes` (`0.997`–`0.998`), and `optimization` (`0.997`–`0.998`) all solve the problem equally well. (`open3d` PCA OBB already drops to `0.631`–`0.743` because PCA axes tilt along the point cloud diagonal.)
- **Starting from `0.5x` noise (and clearly at `1.0x` default noise):** Yes, compared to Open3D's bounding box (`open3d_minimal` drops from `0.996` → `0.944` at `0.5x`, `0.888` at `1.0x`, and `0.701` at `2.0x` on Level 1). Because `open3d_minimal` fits the convex hull of extreme points, remaining depth noise and edge artifacts inflate the box even after statistical outlier removal. Both `planes` (median face planes) and `optimization` (nonlinear least squares with `soft_l1` Huber-like loss) remain at `0.965`–`0.994` IoU through `1.0x`, with `optimization` gaining a slight edge at `2.0x` (`0.711` vs `0.693` on Level 1; `0.958` vs `0.957` on Level 2).
- **At `3.0x` noise:** Upstream table-plane segmentation breaks down first (`table 3.08 × 1.50 m` on Level 1), limiting all box-fitting methods.

Reproduce from `gw/` with `../.venv/bin/python benchmark_noise.py`.

## Getting the professor's updates

1. On GitHub, open our fork `gabriel-t-ribeiro/SAVI_26-27` and click **Sync fork**.
2. In this repo:

```bash
git submodule update --remote SAVI_26-27
git commit -am "Update professor's material"
git push
```

Never commit changes inside `SAVI_26-27/`; copy a file into `gw` if you want to change it.

## AI use declaration

While developing this project, the authors used Claude (Anthropic, Claude Opus 5.5) and Gemini 4 (Google) to help
write, review and debug the code, to explain the methods and their parameters, to run and compare experiments, to
generate figures, and to draft and edit the documentation, this README and the GitHub Pages site. After using these
tools, the authors reviewed, tested and edited the content as needed and take full responsibility for the code, the
results and the integrity of this work.
