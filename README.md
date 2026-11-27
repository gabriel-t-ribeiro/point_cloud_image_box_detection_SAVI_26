# SAVIBoxes – Trabalho 1 (SAVI 2026/27)

Estimates the pose and the dimensions of boxes on a table from several RGB-D point clouds.
The assignment is in [`SAVI_26-27/Trabalho1/readme.md`](SAVI_26-27/Trabalho1/readme.md).

## Repository layout

```
AGENTS.md            rules for AI assistants working on this repo
SAVI_26-27/          professor's course repository (git submodule) – do not edit
Trabalho1/           our code
    main.py              entry point: ./main.py --scene <folder> --num_boxes N
    registration.py      Part 1 – align the cameras (FPFH + RANSAC + ICP)
    registration_custom.py   Dinis's hand-written RANSAC, for comparison
    segmentation.py      Part 2 – table plane, table frame, objects on the table
    segmentation_plots.py    figures of the table-plane choice (docs/assets/segmentation/)
    bounding_box.py      Part 3 – base method: z-up bounding box per object
    evaluation.py        errors against ground_truth.json
    requirements.txt
    scenes/              scenes generated with the simulator (not committed, see step 3)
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
cd SAVI_26-27/gw/simulator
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
| `--num_boxes` | number of boxes in the scene (required) |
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

## Current results (simulator, default noise)

| | Level 1 (1 box) | Level 2 (3 boxes) |
|---|---|---|
| Registration error (mean) | 5.9 mm, 0.27° | 6.6 mm, 0.37° |
| Segmentation | 1/1 found, precision 0.998, recall 0.94 | 3/3 found, precision 0.99, recall 0.92–0.96 |
| Bounding box 3D IoU | 0.903 | 0.879 |

Still to do: the main Part 3 method (fitting with `scipy.optimize.least_squares`), levels 3 and 4, and the robustness items in the GitHub issues.

### Table plane detection (Part 2)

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

### Levels 1 & 2: Bounding Box vs. Optimization & Noise Sensitivity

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
