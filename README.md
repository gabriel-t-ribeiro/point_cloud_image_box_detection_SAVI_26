# SAVIBoxes – Trabalho 1 (SAVI 2026/27)

Estimates the pose and the dimensions of boxes on a table from several RGB-D point clouds.
The assignment is in [`SAVI_26-27/Trabalho1/readme.md`](SAVI_26-27/Trabalho1/readme.md).

## Repository layout

```
AGENTS.md            rules for AI assistants working on this repo
SAVI_26-27/          professor's course repository (git submodule, our fork): only the simulator's --depth_scale_std and --depth_quant_px are ours
docs/                GitHub Pages companion site (interactive extras, not a replacement for this README)
gw/                  our code
    main.py                  entry point: ./main.py --scene <folder> --num_boxes N
    demo.sh                  one command: our saved result on stress_test3 in a 3D window (./demo.sh run: compute it again)
    run_presentation.py      presentation day: run main.py on every scene of a folder, save the results
    show_result.py           show a saved result (boxes over the cloud, optional GIF) without running again
    registration.py          Part 1 – align the cameras (FPFH + RANSAC + ICP)
    registration_study.py    Part 1 analysis: background removal, chaining, overlay figure (answers below)
    segmentation_recall_plot.py  Part 2 figure: where the segmentation loses points (recall)
    level3_ambiguity_plot.py Part 3 figure: Level 3 cases that cannot be solved (cost as the seam moves)
    photometry_plot.py       Extra figure: the images before / after the exposure correction
    photometry_cloud_plot.py Extra figure: the point cloud before / after the exposure correction
    colour_weight_study.py   Level 4: how to weigh colour vs geometry (COLOUR_SIGMA sweep with wrong colours)
    segmentation_result_plot.py  Part 2 figure: the segmented objects over the grey cloud
    depth_scale_plot.py      Extra figure: what a per-camera depth scale error does to a cloud
    depth_quant_plot.py      Extra figure: depth quantization of a stereo camera
    sensor_effects_compare.py Extra: depth scale error vs quantization (registration, end to end, true poses)
    icp_study.py             Part 1: 1 vs 2 vs 3 ICP passes and their tolerances (one pair with pictures, whole scenes)
    icp_passes_plot.py       Part 1 figure: error per scene and time vs number of ICP passes
    coverage_trap_plot.py    Part 2 figure: why MIN_TABLE_FILL rejects the plane through the box tops
    render_scene.py          screenshots of a saved result (room, our boxes green, true boxes red), off-screen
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

### Quick look: one command

After steps 1–2 below (clone with the submodule, install the packages in `.venv`):

```bash
cd gw && ./demo.sh
```

shows our saved result on `stress_test3` (8 boxes: touching, stacked, one floating) in ~15 s, without computing anything: the boxes are printed, and a 3D window opens with our boxes (green) and the true boxes (red) over the point cloud (drag to rotate, scroll to zoom, `Q` to close). `./demo.sh run` runs the whole program on the scene first (~2 min) and prints the errors against the ground truth; `./demo.sh run scenes/level_4 3` does the same on another scene.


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
| `--output` | where to write `result.json` (default: inside the scene folder) |

`./main.py --help` shows the same.

### 5. Read the output

The program prints, for each part:

- **Part 1 – registration**: RANSAC/ICP fitness per camera and, if the scene has `ground_truth.json`, the translation (mm) and rotation (deg) error of each camera.
- **Part 2 – segmentation**: the table found, the objects found, and their precision / recall (measured on the cloud aggregated with the *true* transforms, so registration errors do not count).
- **Part 3 – boxes**: each box (`x, y, z, yaw, length x width x height` in the table frame) and, with ground truth, the errors and the 3D IoU (the metric of the presentation day).

It writes `result.json` in the format of the assignment (`cameras` with `T_camera0_camera`, `boxes` with `T_camera0_box`, `length`, `width`, `height`).

A full run takes about 1.5–2 minutes per scene (most of it is registration).

### 6. Change parameters

The parameters are at the top of each module, with a comment saying what they do:

- `registration.py`: `FEATURE_VOXEL`, `ICP_VOXEL`, `ICP_THRESHOLDS` (one value per ICP pass), `RANSAC_ATTEMPTS`, `REFINEMENT_PASSES`, and the noise filters `MAX_DEPTH`, `OUTLIER_NEIGHBOURS`, `ICP_ROBUST_KERNEL` (off by default).
- `segmentation.py`: plane and clustering thresholds (`PLANE_DISTANCE`, `MIN_TABLE_AREA`, `OBJECT_CLUSTER_EPS`, ...).
- `bounding_box.py`: outlier removal and `PERCENTILE`.
- `optimization.py`: `OUTLIER_NEIGHBOURS`, `OUTLIER_STD` (flying-pixel filter before the fit, `0` = off), `CONTACT_GAP`, `CONTACT_WEIGHT` (stacked boxes rest on the box below, `0` = off), `ACCEPT_COST_DROP`, `RESIDUAL_DBSCAN_EPS`, `F_SCALE`, ...
- `evidence.py`: `FACE_DISTANCE`, `MIN_FACE_POINTS` (when a face counts as unexplained).

## Pipeline & Results (simulator, default noise)

An interactive visual companion to this report is available in [`docs/index.html`](docs/index.html). All required methods, results, error tables, plots, and answers are documented below.

> **Settings and dates.** The results below were measured with the code of the day they were written. On **2 Dec** two defaults changed after the studies in this report: **3 ICP passes** (4 → 2 → 1 cm, was 4 → 1 cm; registration error 3.1 → 2.3 mm on 11 scenes, see "How many ICP passes") and **`MIN_TABLE_FILL = 75 %`** (was 60 %; see Part 2). Box results change little (`stress_test3` 0.974 → 0.982, `level_4` 0.957 end to end); the tables of the older sections were not all measured again.

### Part 1 — Camera Registration (`gw/registration.py`)

Each RGB-D cloud is captured in its own camera frame. For each camera $i$, we estimate $T_{0,i}$ (camera $i \to$ camera `000`):

1. **Initial estimate:** FPFH features + RANSAC against neighbour $i - 1$, chained as $T_{0,i} = T_{0,i-1} T_{i-1,i}$. RANSAC runs 5 times and distinct solutions are kept as candidates. Camera `007` is also matched directly against camera `000` to close the camera ring.
2. **Coarse-to-fine ICP:** Point-to-plane ICP (`4 cm`, `2 cm`, then `1 cm`; until 2 Dec `4 cm` then `1 cm`) against all already-aligned clouds; the candidate with highest fitness wins.
3. **Global refinement (3 passes):** Every camera — including camera `000` — is refined against all others, then all poses are re-expressed in the refined camera-`000` frame: $T_i \leftarrow T_0^{-1} T_i$.

| Scene | Before ring closure & cam-000 refinement | With them, 2 ICP passes (Nov) | 3 ICP passes (2 Dec, translation) |
|---|---|---|---:|
| `level_1` | 5.9 mm / 0.26° | 3.1 mm / 0.10° | **2.4 mm** |
| `level_2` | 7.1 mm / 0.40° | 3.0 mm / 0.16° | **0.9 mm** |
| `level_3_heights` | 100 mm (camera `007` lost) | 3.6 mm / 0.13° | **3.3 mm** |
| `level_3_stacked` | 120 mm (camera `007` lost) | 4.4 mm / 0.19° | **2.3 mm** |
| `level_4` | 8.3 mm / 0.36° | 2.7 mm / 0.08° | **3.0 mm** |

(Mean over the cameras, one run each; the last column is from `./icp_study.py scene`, which reports the translation only.)

*Difficulties solved:* In `level_3_heights` and `level_3_stacked`, RANSAC `007 -> 006` slipped by ~1 m while `007 -> 000` succeeded every time (fixed by ring closure). Leaving camera `000` fixed caused cameras `001`–`007` to agree with each other while drifting ~0.4° relative to `000` (fixed by refining `000` and re-anchoring $T_i \leftarrow T_0^{-1} T_i$).

#### Registration error of every camera

Translation (mm) / rotation (°) of every camera vs. the ground truth (rotation error = angle of $R_{est}^T R_{gt}$; camera `000` is the reference, error 0). Default noise, one end-to-end run each (`./main.py`, then `./evaluate.py`), with **2 ICP passes** (before 2 Dec; with 3 passes the mean errors are 0.9–3.3 mm, see "How many ICP passes"):

| Camera | `level_1` | `level_2` | `level_3_aligned` | `level_3_heights` | `level_3_rotated` | `level_3_widths` | `level_3_stacked` | `level_4` | `stress_test3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `001` | 3.6 / 0.04 | 2.5 / 0.17 | 1.4 / 0.09 | 3.7 / 0.16 | 2.4 / 0.07 | 3.1 / 0.04 | 5.2 / 0.23 | 2.9 / 0.10 | 2.7 / 0.15 |
| `002` | 4.2 / 0.03 | 4.2 / 0.16 | 2.7 / 0.05 | 3.6 / 0.13 | 3.1 / 0.08 | 3.8 / 0.03 | 5.0 / 0.21 | 4.1 / 0.11 | 2.4 / 0.16 |
| `003` | 4.0 / 0.04 | 6.1 / 0.23 | 3.8 / 0.12 | 4.4 / 0.17 | 4.5 / 0.11 | 4.0 / 0.06 | 6.2 / 0.22 | 6.2 / 0.17 | 4.3 / 0.19 |
| `004` | 6.0 / 0.07 | 6.8 / 0.26 | 6.0 / 0.14 | 7.3 / 0.24 | 8.6 / 0.17 | 7.7 / 0.12 | 8.1 / 0.28 | 8.6 / 0.23 | 5.4 / 0.23 |
| `005` | 1.1 / 0.04 | 2.7 / 0.20 | 1.2 / 0.10 | 3.5 / 0.22 | 3.3 / 0.14 | 1.4 / 0.07 | 4.7 / 0.29 | 3.7 / 0.12 | 4.0 / 0.23 |
| `006` | 0.8 / 0.04 | 1.2 / 0.14 | 2.2 / 0.09 | 1.3 / 0.16 | 1.3 / 0.11 | 1.0 / 0.06 | 2.3 / 0.20 | 5.3 / 0.10 | 2.1 / 0.17 |
| `007` | 0.6 / 0.02 | 1.9 / 0.05 | 1.5 / 0.03 | 1.7 / 0.02 | 1.9 / 0.03 | 0.2 / 0.02 | 3.4 / 0.05 | 5.2 / 0.07 | 0.8 / 0.04 |
| **mean** | **2.5 / 0.03** | **3.2 / 0.15** | **2.4 / 0.08** | **3.2 / 0.14** | **3.1 / 0.09** | **2.6 / 0.05** | **4.4 / 0.19** | **4.5 / 0.11** | **2.7 / 0.15** |

(`level_2` has a ninth cloud, `008`, with no true pose; it is registered but not in the table.) RANSAC is not seeded, so a second run differs by ~1 mm per camera.

![level_1: aggregated cloud with the estimated poses over the one with the true poses](docs/assets/registration/level_1_overlay.png)

*Our aggregated cloud (orange, estimated poses) over the one built with the true poses (blue). Left: our registration — the two clouds coincide (2.5 mm). Right, for comparison: a failed registration (a pruning of the ICP candidates we tried and reverted lost cameras `005`–`007`, ~66° off): the table and the box appear twice, and the side slice shows a ghost wall inside the box. Made with `./registration_study.py overlay --scene scenes/level_1 --result <good>/result.json <bad>/result.json --label ... --output ...`.*

#### Analysis questions (Part 1)

**What happens to ICP if the background is removed, leaving only the table and the boxes? Why?** It gets much worse. Experiment (`./registration_study.py background --scene scenes/level_1 --runs 2`): the same registration from scratch, once with the whole clouds and once with every cloud cropped to the table top and what is on it (36 % of the points; the table region is found with our own registration and segmentation):

| `level_1`, 2 runs | mean error | worst camera | time |
|---|---:|---:|---:|
| whole clouds (table + boxes + background) | **2.7–2.8 mm / 0.08°** | 6–7 mm | 154–191 s |
| only the table and the boxes | 13.9 mm / 0.32° | 35 mm (camera `004`) | 5–9 s |

Point-to-plane ICP minimises the distance of each point *along the normal* of its match. The table top is one large plane: it fixes only 3 of the 6 degrees of freedom (height, roll, pitch), and the cloud can slide along it and turn around its normal at almost no cost. Only the few walls of the box constrain those three, and they are small, partly hidden and symmetric. The background (floor, room walls, furniture) has surfaces in every orientation, so all 6 degrees of freedom are constrained. The cropped clouds are 20× faster, but the in-plane drift adds up along the chain (13.5 mm at `001` → 35 mm at `004`). That is why the assignment asks ICP to use the full cloud.

**What happens to the error when many images are chained? Does the last one align with the first?** Chaining composes the pairwise estimates, $T_{0,i} = T_{0,i-1}\,T_{i-1,i}$, so their errors add up. Experiment (`./registration_study.py chain --scene scenes/level_1`), the chain alone vs. with the refinement passes:

| `level_1` | `001` | `002` | `003` | `004` | `005` | `006` | `007` | mean | last vs. first |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| chain only (`REFINEMENT_PASSES = 0`) | 2.5 | 6.7 | 9.7 | **14.8** | 9.3 | 9.4 | 4.6 | 7.1 mm | 4.6 mm |
| chain + 3 refinement passes (ours) | 3.1 | 3.6 | 4.4 | 7.4 | 3.1 | 1.1 | 1.8 | **3.1 mm** | **1.8 mm** |

Without anything else the error would keep growing to the last camera, which would not line up with the first (in `level_3_heights` / `level_3_stacked`, before the fixes below, camera `007` was ~1 m off). Two things close the loop: the last camera is also RANSAC-matched directly with camera `000` (*ring closure*), so the error peaks in the middle of the ring (`004`, the camera farthest from `000` both ways) instead of at the end; and the refinement passes re-align every camera — `000` included — against *all* the others, which spreads the remaining error: mean 7.1 → 3.1 mm, worst 14.8 → 7.4 mm, last vs. first 1.8 mm. The per-camera table above has the same shape in every scene (peak at `004`).

**What effect do registration errors have on the aggregated cloud?** Each camera's points are placed with its own pose, so an error in a pose shifts that camera's copy of every surface. A few millimetres make the surfaces thicker and the walls slightly doubled, and the boxes come out a few mm too big or shifted: `level_1` reaches 3D IoU `0.999` with the true poses (Part 3 alone) and `0.977` end to end with our 2.5 mm registration; the shared wall of two touching boxes (`stress_test3`) moves by a few mm from run to run. A lost camera puts a whole rotated copy of the scene in the cloud (figure above, right): ghost walls inside the box and a second table, which the segmentation and the fit then have to explain — `level_1` fell to IoU `0.507` and `level_3_widths` to `0.209` in that run.

#### How many ICP passes, and with which tolerance? (1 vs 2 vs 3 ICPs)

In Parte 08 (exercise 3) running ICP twice — a coarse pass, then a fine one starting where the first ended — "improved results a lot", and our registration kept it: `ICP_THRESHOLDS = [0.04, 0.01]` (max correspondence distance of each pass) — until this study: **since 2 Dec we use 3 passes, `[0.04, 0.02, 0.01]`**. Why it helps: RANSAC works on 5 cm voxels, so its start can be several cm off; a pass with a small tolerance only "sees" correspondences closer than its tolerance and can stall, while a wide one pulls the cloud in but is also attracted by wrong pairs; going from wide to narrow gets both. `./icp_study.py` measures it.

**One pair, the same RANSAC start** (`./icp_study.py pair --scene scenes/level_1`, camera 001 onto 000, ~10 s):

| ICP schedule | error vs true pose | fitness at 1 cm | ICP time |
|---|---:|---:|---:|
| RANSAC start (no ICP) | 96.0 mm / 3.85° | 0.153 | — |
| 1 ICP: 1 cm | 22.2 mm / 1.26° | 0.232 | 1.9 s |
| 2 ICPs: 4 cm → 1 cm (before) | 2.2 mm / 0.24° | 0.247 | 3.1 s |
| **3 ICPs: 4 cm → 2 cm → 1 cm (now)** | **2.1 mm / 0.16°** | 0.248 | 3.5 s |
| 4 ICPs: 8 cm → 4 cm → 2 cm → 1 cm | 5.2 mm / 0.32° | 0.247 | 2.4 s |
| 2 ICPs: 2 cm → 1 cm | 4.5 mm / 0.30° | 0.246 | 2.0 s |

(Open3D's RANSAC is not reproducible even with a seed: another run of the same command started 51 mm off, with 1 ICP 15.4 mm, 2 ICPs 4.6 mm, 3 ICPs 2.1 mm, 4 ICPs 5.2 mm, 2 cm → 1 cm 3.3 mm — the same ranking.)

![1 vs 2 vs 3 vs 4 ICPs on one pair](docs/assets/registration/icp_passes_pair.png)

*Camera 001 (orange) aligned onto camera 000 (blue) from the same RANSAC start; for each schedule a 2 cm side slice through the box and, below it, a zoom across its wall: from RANSAC the two copies of the wall are ~10 mm apart; one fine pass leaves them a few mm apart, and more, gentler passes bring them together.*

**Whole scenes** (`./icp_study.py scene --scene ...`: the full registration, chain + ring + 3 refinement passes, once per schedule; mean / worst camera error in mm, one run each; 3–4 scenes ran at the same time, so their times are not used; see the timing below):

| Scene | 1 ICP: 1 cm | 2 ICPs: 4 → 1 cm (before) | **3 ICPs: 4 → 2 → 1 cm (now)** | 2 ICPs: 2 → 1 cm |
|---|---:|---:|---:|---:|
| `level_1` | 4.4 / 11.5 | 2.9 / 7.8 | 2.4 / 6.3 | 2.0 / 3.4 |
| `level_2` | | 3.0 / 6.5 | **0.9 / 1.6** | 1.1 / 1.9 |
| `level_3_heights` | | **2.1** / 7.1 | 3.3 / 5.5 | 2.5 / 5.2 |
| `level_3_rotated` | | 2.4 / 5.6 | 1.8 / 3.4 | 2.6 / 6.1 |
| `level_3_widths` | | 2.7 / 8.6 | 1.9 / 3.3 | **17.1 / 29.4** |
| `level_3_stacked` | | 3.9 / 7.8 | 2.3 / 4.3 | 2.2 / 4.9 |
| `level_4` | **41.3 / 86.6** | 4.1 / 6.6 | 3.0 / 4.2 | 3.3 / 4.9 |
| `level_4_exposure` | | 4.5 / 8.4 | 2.9 / 4.1 | 3.2 / 4.6 |
| `stress_test` | | 2.6 / 4.9 | 2.3 / 4.3 | **54.1 / 88.9** |
| `stress_test2` | | 2.8 / 5.5 | 2.5 / 4.0 | 2.5 / 4.7 |
| `stress_test3` | 5.5 / 9.7 | 3.4 / 6.6 | 1.7 / 2.9 | 1.8 / 3.7 |
| **mean (11 scenes)** | | **3.1** | **2.3** | 2 failures |

- **One pass is not enough:** a single 1 cm pass cannot pull in a start that is a few cm off (`level_4`: 41 mm).
- **A narrower first pass is more precise but can fail:** 2 cm → 1 cm was the best in several scenes, but in 2 of 11 RANSAC's start was too far for 2 cm (17 and 54 mm).
- **Three passes get both:** the 4 cm pass keeps the reach, the 2 cm pass gets close with fewer wrong correspondences, the 1 cm pass settles: never failed, better than 4 → 1 cm in 10 of 11 scenes, mean error 3.1 → 2.3 mm (−27 %), worst camera at most 6.3 mm instead of 8.6, for ~23 s more per scene (see the timing below).

**Time, one registration at a time** (the times above ran 3–4 scenes at once): each extra pass costs ~23 s per scene, ~30 % — every RANSAC candidate of every camera and every refinement pass goes through all the passes.

| Scene | 2 ICPs: 4 → 1 cm | 3 ICPs: 4 → 2 → 1 cm | 4 ICPs: 8 → 4 → 2 → 1 cm |
|---|---:|---:|---:|
| `level_4` | 80 s, 4.2 / 6.6 mm | 103 s, 3.7 / 6.3 mm | 126 s, 2.9 / 5.6 mm |
| `stress_test3` | 67 s, 3.1 / 6.0 mm | 90 s, 1.8 / 3.1 mm | 111 s, 1.6 / 2.7 mm |

A fourth pass (8 cm first) improved these two scenes a little more, for another ~23 s, but on the single pair above it was worse than three (5.2 vs 2.1 mm: an 8 cm tolerance also accepts more wrong pairs), and it was not tried on the other 9 scenes.

![ICP passes: error per scene and time](docs/assets/registration/icp_passes_summary.png)

*Left: mean camera error of the whole registration per scene and schedule (log scale; 4 passes only measured on 2 scenes). Right: time and error vs the number of passes, one registration at a time. Reproduce from `gw/`: `./icp_passes_plot.py --output ...` (the measured numbers are in the script; `./icp_study.py scene ...` measures them again, ~45 min).*

**The whole program** (`main.py`, `stress_test3`, 8 boxes, one scene at a time — the professor's limit for the presentation is the half hour for all 5 scenes; ours is ~5 min per test):

| ICP schedule | time | 3D IoU |
|---|---:|---:|
| 2 ICPs: 4 → 1 cm (before) | 102 s | 0.974 |
| **3 ICPs: 4 → 2 → 1 cm (now)** | 116 s | 0.981 |
| 4 ICPs: 8 → 4 → 2 → 1 cm | 134 s | 0.373 |

All well under 5 min. The 0.373 is **not** the ICP: that run registered best of the three (1.3 mm mean), but the table detection picked the plane through the box tops (0.94 × 0.50 m, 64 % covered) instead of the table — the same weak spot as in "Tilted table" (it happens in ~1 of 8 runs on `stress_test3`; real tables are 94–98 % covered, that plane 61–64 %, against the `MIN_TABLE_FILL = 60 %` threshold of the time). **Fixed on 2 Dec:** `MIN_TABLE_FILL = 75 %`, which leaves a wide margin on both sides (the trap 0 of 8 runs after the change; `stress_test3` end to end with 3 ICP passes and 75 %: IoU 0.982 in 118 s).

![MIN_TABLE_FILL is a shape test](docs/assets/segmentation/coverage_trap.png)

*Why the coverage rejects it: it is a **shape** test, not a size test — how much of the rectangle around a plane's points is filled (2 cm cells; holes enclosed by covered cells, under the boxes, count as covered). The real table is one solid surface (97 %); the trap plane is the rims of two box clusters and the top of the small box at the same height, islands in a mostly empty rectangle (61 %). "Pick the biggest plane" would not be safer: in the tilted scenes a surface in the room (1.12 m²) was bigger than the table (1.01 m²). Its rectangle sticks out of the table (left), which is why the "lies on the table" rule did not catch it. Reproduce from `gw/`: `./coverage_trap_plot.py --output ...` (~10 s).*

**Adopted on 2 Dec:** `ICP_THRESHOLDS = [0.04, 0.02, 0.01]` (3 passes) in `registration.py`.

**On the tilted table it does not help** (`./icp_study.py pair --scene <30° tilted scene>`): there the RANSAC start itself is wrong — 737 mm / 33° off — and every schedule ends 0.47–0.71 m off: the ICP slides camera 001's table along camera 000's (one plane fixes only 3 of the 6 degrees of freedom, as in the background question above). Out of 20 RANSAC runs between these two cameras, **0** gave a start within 6 cm / 5° of the truth (on the 30° scene that works: 2 of 20, most others within 7–15 cm, which the coarse pass can pull in).

![The same on the tilted table](docs/assets/registration/icp_passes_pair_tilt30.png)

*30° tilted table: RANSAC's start is far off, and no ICP schedule recovers (top: the two tables end on the same plane, shifted). The wall zoom (bottom) is not meaningful here: the wall is tilted.*

### Extra — Photometric Correction (`gw/photometry.py`)

When scenes are generated with `--exposure_changes`, each camera $i$ applies an unknown per-image gain and bias to R, G, and B: $c_i = s_i c + b_i$. We estimate each camera **relative to camera `000`** ($s_0 = 1, b_0 = 0$) using `scipy.optimize.least_squares` (`soft_l1`, `f_scale = 0.03`) on overlapping 3D point pairs within `5 mm` after registration (up to 3000 unclipped pairs per camera pair):

$$r_{ij} = c_i - \left[\frac{s_{i0}}{s_{j0}}(c_j - b_{j0}) + b_{i0}\right]$$

Comparing in camera $i$'s raw colour space avoids the trivial scale-shrink bias that occurs when dividing both sides by $s$. Each cloud is then corrected via $\hat{c}_i = \text{clip}((c_i - b_{i0}) / s_{i0}, 0, 1)$.

#### Impact on `level_4` with `--exposure_changes`

| `level_4` (`--exposure_changes`) | Points with no clear colour | Segmentation recall (3 boxes) | Box 3D IoU |
|---|---|---|---|
| Without correction | 16.0 % | 0.70 / 0.91 / 0.80 | 0.953 |
| With correction | **2.9 %** | **0.92 / 0.91 / 0.91** | **0.957** |

![level_4_exposure: the images before and after the correction](docs/assets/photometry/level_4_exposure.png)

*`level_4` with `--exposure_changes`. Top: the 8 images as the cameras took them (the same table and boxes look brighter in some, e.g. `007`, and darker in others, e.g. `004`). Middle: the same images corrected to image `000`'s exposure with our estimated $s_{i0}, b_{i0}$ — the correction `main.py` applies to the clouds' colours, applied here to the images to show it. Bottom: estimated vs. true gain and bias (`ground_truth.json`, only to compare). Reproduce from `gw/`: `./photometry_plot.py --output ../docs/assets/photometry/level_4_exposure.png` (~90 s, it runs our registration first).*

![level_4_exposure: the point cloud before and after the correction](docs/assets/photometry/level_4_exposure_cloud.png)

*The same correction on the **point cloud** (`level_4_exposure`, our camera poses, seen from above the table). Left: the colours as the 8 cameras recorded them, each with its own exposure — every surface is a speckle of brighter and darker points (one shade per camera, see the zoom). Right: after correcting every image to image `000`'s exposure, each surface has one colour. This is what the colour split and the colour term of the fit work on. Reproduce from `gw/`: `./photometry_cloud_plot.py --output ../docs/assets/photometry/level_4_exposure_cloud.png` (~10 s).*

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

The table is the first horizontal plane, closest to camera 000 first, that (after the SVD refit) covers ≥ 75 % of its
rectangle on a 2 cm grid (`MIN_TABLE_FILL`, 60 % until 2 Dec, with the box footprints filled by `scipy.ndimage.binary_fill_holes`),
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

#### Tilted table (the professor's simulator, 1 Dec: `table.tilt_deg`)

The professor added an optional tilt of the table top to the simulator (the cameras stay level in the room). Our table detection failed on it: a table tilted 25° gave 0 objects. Three causes, three small fixes in `segmentation.py`:

1. **"Horizontal" was measured against camera 000's image.** A plane was a table candidate only if its normal was within `MAX_TILT_DEG = 45°` of "up" in camera 000's image, $[0, -1, 0]$ — but that camera looks down at the table, so its image "up" is already ~30° off the room's vertical, and a table tilted 25° was 55° away: never a candidate. **Fix:** the first huge horizontal plane is the floor (already detected and removed); its normal is the room's true vertical, and the next planes are measured against it.
2. **The tilted table is found late.** RANSAC takes the biggest planes first — the floor, its noisy layers, the walls — and the tilted table came 11th of the `MAX_PLANES = 12`. Simply allowing 20 planes broke `stress_test` and `stress_test3` (a plane through box tops and furniture at the same height then won). **Fix:** only when the table chosen has *no object on it*, look for up to `RETRY_MAX_PLANES = 24` planes and choose again (keeping the new table only if it has objects, so an empty table stays empty).
3. **"Same surface" was wrong for a tilted table.** Two planes at the same height count as one surface and the smaller is skipped; on a tilted table a *level* plane through its middle line (plus furniture at that height) "covered" the real table, and the bigger RANSAC copies of the table crossed camera 000's axis farther away than that level plane, so they were never tried. **Fix:** the two planes must also be nearly parallel (`SAME_LEVEL_MAX_ANGLE_DEG = 10`), and a bigger plane takes the place, in the order, of the smaller ones it covers.

Table detection on the true poses, 22 scenes × 3 runs (right = table normal within 3° of the true one and 1.2 × 0.8 m): **65/66**, all 54 runs of our 18 scenes still right, the tilted ones 11/12 (the miss is the steepest, 20° + 30°). End to end (our registration, `--num_boxes` known):

End to end (our registration, `--num_boxes` known, one run each unless noted), ordered by how much the table is tilted. "Total tilt" is the angle between the table and the floor; the tilt is given as rotations about the table's x and y axes.

| Total tilt | about x, y | Box layout | Registration error (mean) | 3D IoU | Verdict |
|---:|---|---|---:|---:|---|
| 10° | 10°, 0° | `level_2` | 1.5 mm | 0.987 | works |
| 18° | 15°, 10° | `level_4` | 2.5 mm | 0.974 | works |
| 25° | 0°, 25° | `level_3_heights` | 2.9 mm | 0.955 | works (**0.000 before the table fixes**: no table found) |
| 25° | 25°, 0° | `level_4` | 161 mm | 0.413 | registration partly fails |
| 30° | 30°, 0° | `level_2` | 3.0 mm | 0.987 | works |
| 30° | 0°, 30° | `level_4` | 912 mm | 0.000 | registration fails |
| 30° | 0°, 30° | `level_3_heights` | 1111 mm | 0.102 | registration fails |
| 36° | 20°, 30° | `level_2` | 1390 mm | 0.125 / 0.000 | registration fails (2 runs) |

**Reading it:** up to 18° every scene works; from 25° on, 2 of 6 work and it depends on the scene; every failure is a **registration** failure (cameras 0.16–1.4 m off), never the table detection (with the true poses the tilted table is found in 11 of 12 runs). These runs used 2 ICP passes and `MIN_TABLE_FILL = 60 %` (before the 2 Dec changes); the ICP passes cannot fix these failures (see below: RANSAC's start is wrong).

**So the table detection works on a tilted table, but above ~20° the registration often fails** (4 of the 6 scenes tilted 25° or more), depending on the layout — `level_2` at 30° works, `level_4` at 25° does not. It is not the table detection: registration does not use the table at all. In every failure the same thing happens: the first link of the chain (camera 001 against 000) gets a wrong pose, cameras 002–006, chained from it, follow it (~90° off, but consistent with each other), while 007, matched directly with 000 (ring closure), is right (6 mm); the refinement passes cannot recover from a consistent wrong group. The same cameras with the table flat register at 3 mm. **The wrong pose comes from RANSAC, not from ICP:** in 20 RANSAC runs between cameras 000 and 001 of the 30° scene, none gave a start within 6 cm / 5° of the truth, and no ICP schedule can recover from there (0.47–0.71 m) (see "How many ICP passes" above). Possible fixes (not done): try camera 001 also against camera 002 (more neighbours for RANSAC), or use the disagreement between the chain and the direct match of 007 (~90°) to flag the broken link and re-register that part of the ring.

![30° tilted table: what the registration failure looks like](docs/assets/registration/overlay_tilt_y30.png)

*`level_4` layout, table tilted 30° about y: our aggregated cloud (orange) over the one with the true poses (blue). Cameras 001–006 end 0.45–1.65 m off, 007 (matched directly with 000) 5 mm. The side view shows the wrong cameras still put the table at the right height and tilt; the top view shows their copies of the table and the box **rotated and slid within the table's plane**: the pose is pinned by the big plane and free inside it — the 3 of 6 degrees of freedom a plane leaves free (Part 1, background question). The same tilt about x (`level_2` layout) registers at 1–4 mm. Made with `./registration_study.py overlay`.*

**Why the tilt does this — what we know and what we don't.** Known: the table detection is fine; RANSAC never gives camera 001 a start near the truth (0 of 20 runs), and the wrong poses keep the table plane and turn/slide inside it. Not proven (hypothesis): tilted towards some cameras, the table top fills more of their view and dominates the FPFH matches, so RANSAC aligns "a big plane onto a big plane" and gets the in-plane rotation and position from the few other features, which differ a lot between two cameras that see the tilted table at 50–60° and the room behind it differently.

Why the tilt matters to the cameras (simulator ground truth): the cameras look down at the table at ~32°; tilting it by θ brings the downhill cameras to ~32° − θ above the table plane (at 35.5°, camera 003 is 3.5° *below* it). They still see the boxes' sides (15–16 k box points, vs 25–35 k), but the table top only edge-on or from under — less of the structure the pairwise match relies on near the table.

#### Separating objects on the table (Levels 1–4)

1. **Table frame:** Origin at the centre of the table top, $+z$ up, $+x$ along the long side (`cv2.minAreaRect`).
2. **Crop:** Keep points more than `8 mm` above the table and inside its footprint.
3. **Euclidean clustering:** DBSCAN (`cluster_dbscan`, `eps = 1.5 cm`).
4. **Colour split (Level 4):** Touching boxes of different colours form one geometric cluster. Projecting RGB into chromaticity $(r, g) = (R, G)/(R + G + B)$ removes illumination/shading differences between tops and sides. Real box colours appear as sharp peaks in the 2D chromaticity histogram (2–9 % of cluster points in the peak bin vs. ~0.01 % for mixed seam colours), so a `0.3 %` threshold isolates them. Each point is assigned to its nearest peak within `0.06` and each colour group is clustered again. Single-colour clusters are left untouched, so Levels 1–3 are unaffected.

#### What the segmentation returns

![Part 2 output: the segmented objects over the grey cloud](docs/assets/segmentation/segmentation_result.png)

*Aggregated cloud with our camera poses, seen from above in the table frame (the dashed rectangle is the table found). Grey is what the segmentation removes (light: the room, dark: the table); each colour is one set of object points. `level_2`: three separate boxes, three sets. `level_3_heights`: two touching boxes of the same colour stay **one** set (Part 3 splits it). `level_4`: touching boxes of different colours, split into three sets by colour. Reproduce from `gw/`: `./segmentation_result_plot.py --output ../docs/assets/segmentation/segmentation_result.png` (runs our registration, ~1.5 min per scene).*

#### Segmentation results (boxes found, precision, recall)

Measured on the cloud aggregated with the **true** poses, so registration errors do not count (`./evaluate.py --scene <scene> --eval_segmentation`). Each segmented set is matched with the true box that holds most of its points; *precision* = fraction of the set inside that box, *recall* = fraction of that box's points in the set.

| Scene | sets found / true boxes | precision (per set) | recall (per set) |
|---|---:|---|---|
| `level_0_empty` | 0 / 0 | — | — |
| `level_1` | 1 / 1 | 0.998 | 0.945 |
| `level_2` | 3 / 3 | 0.995, 0.994, 0.995 | 0.957, 0.942, 0.926 |
| `level_3_aligned` | 1 / 2 | 0.668 | 0.953 |
| `level_3_heights` | 1 / 2 | 0.753 | 0.963 |
| `level_3_rotated` | 1 / 2 | 0.589 | 0.951 |
| `level_3_widths` | 1 / 2 | 0.696 | 0.952 |
| `level_3_stacked` | 2 / 2 (two colours) | 0.998, 0.998 | 0.924, 0.981 |
| `level_4` | 3 / 3 (split by colour) | 1.000, 0.999, 0.999 | 0.915, 0.906, 0.907 |
| `stress_test3` | 4 / 8 | 0.450, 0.728, 0.992, 0.998 | 0.945, 0.949, 1.000, 0.927 |

- **Precision is ~1 whenever a set is one box**, including the colour split of Level 4. It is lower only where a set holds several touching boxes of the same colour (Level 3, two clusters of `stress_test3`): it is then compared with *one* of them. Part 3 splits those sets.
- **Recall is 0.91–0.96.** The figure shows where the missed points of each true box go:
  - **Cut at the table (red):** the crop keeps only points more than `MIN_HEIGHT = 8 mm` above the table. On `level_1` that's 5.5 % of the box's points: ~3.4 % are the bottom 8 mm of the walls, and ~2.1 % are table points that the metric counts as "the box's" because it uses a 5 mm margin around the true box (the spike at 0 mm). Only the first part is a real loss.
  - **No clear colour (purple, Level 4 only, ~3.5 % more):** the colour split leaves out points whose chromaticity is far from every colour peak. They sit on the **rim of every top** (the peak at 150 mm), not only at the seams between boxes, probably because edge pixels mix the box colour with the table or with the neighbouring box. They aren't lost: they go to Part 3 as "no colour" points.

![Where the segmentation loses points](docs/assets/segmentation_recall.png)

*Height above the table of every point of the true boxes (true poses, log scale), and Level 4 seen from above. Reproduce from `gw/`: `./segmentation_recall_plot.py ../docs/assets/segmentation_recall.png scenes/level_1 scenes/level_4` (~15 s).*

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

![stress_test3: a box floating above the table](docs/assets/optimization/stress_test3_floating_box.png)

*stress_test3 in the 3D view of `./show_result.py` (aggregated cloud with our camera poses): the box on the right **floats in the air** above the table, with nothing under it — on purpose, it is part of this stress scene. It is easy to detect in our result: its fitted base is at **z = 102 mm** (249 × 183 × 148 mm, rotated 26°) and no fitted box ends at that height under it, so it is neither on the table nor stacked. The fit keeps it there: the table snap only applies to boxes that start below 2.5 cm, and the contact residual only to a box with another box under it. (Before the outlier filter, ~100 mixed pixels under its edge pulled its bottom 8 mm down.)*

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
- **Level 3 (same-colour touching boxes):** Every single-box bounding-box method fails on merged clusters (`0.19`–`0.48`), whereas the least-squares split search recovers `level_3_heights` (`0.976`), `level_3_rotated` (`0.977`), `level_3_widths` (`0.967`), and `level_3_stacked` (`0.972`). Note that `level_3_stacked` has two colours (so the colour gives the seam); the same-colour stacked case is below.

#### Level 3 cases that cannot be solved (and why)

Two cases have **no information** about where one box ends and the other starts:

1. **`level_3_aligned`: two boxes side by side with the same width and height, flush.** The tops are one plane and the side walls are two planes; nothing in the cloud marks the seam.
2. **`level_3_stacked_same` (our scene, `gw/configs/level_3_stacked_same.json`): two boxes of the same colour and footprint, one on top of the other** (15 cm + 10 cm). The four walls are continuous from the table to the top; the seam between the boxes is never seen.

The figure checks this with the cost that `least_squares` minimises. Start from the two **true** boxes and move only the seam between them (every other parameter at its true value), then compute the cost for each seam position, without fitting. Where the data says where the seam is (`level_3_heights`, a control case), moving the seam 2 cm raises the cost by 600–800 %; in the two impossible cases the cost changes by less than ±0.2 % over ±6 cm: every seam explains the points equally well (the remaining wiggle is the point noise, far below the 2 % `TIE_TOLERANCE` of the split search).

![Level 3: cost of the fit as the seam moves](docs/assets/optimization/level3_ambiguity.png)

*Top: cost vs. seam position. Bottom: side view of the points with the true boxes (red, dashed) and the same boxes with the seam moved 4 cm (green). On `level_3_heights` the moved seam makes the tall box cover empty air and leaves tall-wall points outside it, so the cost jumps; in the other two the green boxes cover exactly the same points as the red ones. True poses. Reproduce from `gw/`: `./level3_ambiguity_plot.py --output ../docs/assets/optimization/level3_ambiguity.png` (~20 s).*

So with `--num_boxes 2` the optimizer has to place a seam somewhere, and any place is as good as the true one:

| Scene | Bounding box (`planes`) | Least squares | What the fit does |
|---|---:|---:|---|
| `level_3_aligned` | 0.336 | 0.632 | a seam along the length, not at the true one |
| `level_3_stacked_same` | 0.295 | 0.325 | two boxes **side by side**, each 25 cm tall (the true ones are stacked): also a zero-cost split |

On `level_3_stacked_same` the program warns that *"a box was added only because --num_boxes asks for it; the faces seen are explained by its 1 box(es)"* (112 s end to end). Without `--num_boxes`, both scenes give one box, which is the honest answer from the data. These cases are only solvable with information that is not in the geometry: a colour difference (`level_3_stacked`, Level 4) or a visible gap or step.

#### All the error metrics: bounding box vs. least squares

The assignment's base method (Open3D's minimal oriented bounding box, `--bbox open3d_minimal`) against our least-squares fit, end to end with the estimated poses (registration 2.5–4.5 mm in these runs), **without `--num_boxes`**. Mean absolute error over the true boxes that got a matching box (3D IoU matching, box symmetries taken into account for yaw and dimensions); a true box with no match counts as IoU 0.

| Scene | Method | 3D IoU | position (mm) | z (mm) | yaw (°) | length (mm) | width (mm) | height (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `level_1` | Open3D minimal OBB | 0.892 | 2.7 | 0.1 | 0.07 | 12.0 | 9.0 | 4.0 |
|  | least squares | **0.976** | 2.0 | 0.1 | 0.06 | 1.3 | 3.7 | 0.1 |
| `level_2` | Open3D minimal OBB | 0.887 | 2.5 | 0.0 | 0.12 | 9.7 | 8.1 | 4.3 |
|  | least squares | **0.987** | 0.8 | 0.0 | 0.11 | 1.0 | 0.9 | 0.0 |
| `level_3_aligned` | Open3D minimal OBB | 0.308 | 73.7 | 0.0 | 0.15 | 17.2 | 159.9 | 4.1 |
|  | least squares | **0.334** | 73.6 | 0.0 | 0.12 | 151.9 | 8.8 | 0.0 |
| `level_3_heights` | Open3D minimal OBB | 0.299 | 79.8 | 0.0 | 0.22 | 10.1 | 168.7 | 3.7 |
|  | least squares | **0.977** | 1.8 | 0.1 | 0.09 | 1.1 | 1.6 | 0.1 |
| `level_3_rotated` | Open3D minimal OBB | 0.201 | 132.4 | 0.1 | 3.25 | 280.0 | 49.3 | 4.5 |
|  | least squares | **0.970** | 2.2 | 0.1 | 0.03 | 1.3 | 2.2 | 0.1 |
| `level_3_widths` | Open3D minimal OBB | 0.284 | 90.6 | 0.0 | 0.03 | 186.5 | 12.3 | 4.0 |
|  | least squares | **0.968** | 1.2 | 0.0 | 0.07 | 2.2 | 3.0 | 0.1 |
| `level_3_stacked` | Open3D minimal OBB | 0.898 | 2.0 | 1.7 | 0.15 | 8.2 | 6.5 | 4.6 |
|  | least squares | **0.978** | 1.6 | 0.1 | 0.17 | 1.9 | 0.4 | 0.1 |
| `level_4` | Open3D minimal OBB | 0.891 | 3.7 | 0.1 | 0.15 | 4.7 | 10.4 | 3.9 |
|  | least squares | **0.964** | 1.5 | 0.1 | 0.10 | 0.6 | 4.0 | 0.1 |
| `stress_test3` | Open3D minimal OBB | 0.150 | 139.8 | 0.2 | 0.42 | 135.8 | 60.1 | 52.2 |
|  | least squares | **0.973** | 1.0 | 0.4 | 0.23 | 0.8 | 1.8 | 0.4 |

- **Where both find the boxes** (Levels 1, 2, 4, `level_3_stacked`), position and yaw are similar; the difference is in the **dimensions**: the bounding box is 5–12 mm too long and wide and ~4 mm too tall (it encloses the noisy points, see question 5 below), the least-squares box is within 0–4 mm (height within 0.1 mm).
- **Where one cluster holds several boxes** (Level 3, `stress_test3`), the bounding box covers the whole cluster (errors of 10–28 cm) and the second box is missing; the least-squares split recovers them (errors of 1–3 mm), except `level_3_aligned` (flush boxes of the same size and colour: nothing in the data shows the second box, see below).
- With `--num_boxes 2`, `level_3_aligned` gets `0.632` (table above): the count is then given and the bisection fallback adds the box the data cannot show.
- Estimated boxes over the true boxes: see the `level_3_heights` and `level_4` figures above (green = ours, red = true) and the `stress_test3` animation.

#### Analysis questions (Part 3)

**1. Can a box grow without the error increasing? In what situations, and why? What did we do?** Yes, with only the point → surface distance: that term only asks every *point* to be near *some* face, never every *face* to have points. So a box can grow at no cost wherever no point would end up farther from its faces: into empty space behind faces no camera sees (the bottom, faces hidden by a neighbouring box), or in a way that keeps the visible faces where the points are — on `level_4` three thin horizontal slabs covering the whole footprint explained the points as well as three boxes (IoU `0.142`). With colour and several boxes, a box can also cover a neighbour's points as long as each point is still near some face (the minimum over the boxes). What we did: (a) **face support**, a second term that samples 6 × 6 points on every *visible* face of every box and penalises the distance to the nearest data point (so empty faces cost; faces on the table or touching another box are not penalised) — the two terms together are a two-sided, Chamfer-like distance; (b) points **inside** a box count by their distance to the nearest face, so a box cannot swallow points; (c) the bottom of a box resting on the table is fixed at `z = 0`, and a stacked box rests on the box below (contact residual); (d) a small pull on $L + W$ for the ties that are left.

**2. Can two boxes occupy the same space? What happens if it is allowed?** Each point takes the *closest* box, so two boxes in the same place explain the points exactly as well as one: a duplicate is free. The search could then add boxes that only copy (or half-overlap) existing ones, and two touching boxes can overlap at their seam to share its points, which shifts both. We add the **penetration depth** of every pair of boxes — the smallest overlap along the 4 horizontal face normals (Separating Axis Theorem) and the vertical axis, 0 if they are apart — weighted by `OVERLAP_WEIGHT = 500`, so overlapping costs far more than any gain; a split is also kept only if it lowers the cost by more than 30 % and every box owns at least 100 points.

**3. Why does this fit not need an outer loop alternating between associating points and optimising?** The association is *inside* the residual function: in every evaluation each point's distance to every box is computed and the point takes the minimum (with colour: the box minimising $(d/\sigma_g)^2 + (c/\sigma_c)^2$). The residuals are then a function of the box parameters alone, so `least_squares` sees the association change as the boxes move — an ICP-style loop (fix the association, optimise, re-associate) is built into one objective. A wrong initial association costs nothing: it is recomputed at the next evaluation. The price is that the cost is only piecewise smooth (it has creases where a point is equidistant from two faces), which the trust-region steps and the `soft_l1` loss handle.

**4. Which points determine each parameter? Does a point in the middle of the box top help to estimate its length?** Each point is closest to one face, and its distance depends only on that face's parameters: a point on the top constrains the top height $z + H$; points on the two long walls constrain the width $W$, the position across them and the yaw; points on the two end walls constrain the length $L$ and the position along it; the yaw is fixed by the walls' directions. A point in the middle of the top is at distance $|q_z - H/2|$ from the box: its derivative with respect to $L$ is **zero**, so it does not help estimate the length (nor $W$, $x$, $y$ or the yaw). Only points near the ends — on the end walls, or top points beyond a wrong end — move $L$. The face-support term adds the converse: top samples beyond the real end have no data and pull $L$ back. This is also why the bottom of a stacked box is undetermined (no face sees it; we fix it with the contact residual) and why a few points can only move the faces they are on.

**5. Why is the bounding box so sensitive to noise? Which points does it use?** It uses only the **extreme points**: Open3D's oriented bounding box encloses every point (its faces lie on the convex hull; the PCA version also takes its axes from the hull's spread, the minimal version searches the smallest-volume box around the hull). One flying pixel, a mixed pixel at an edge, or a bit of the table moves a face out by its whole error, and all the other thousands of points on that face have no say. In the table above it is 5–12 mm too long and wide on every level even after statistical outlier removal, and in the noise study `open3d_minimal` falls from `0.996` (no noise) to `0.888` at the default noise. The least-squares fit uses all the points of a face, each with a bounded influence (`soft_l1`), and our `planes` initial box uses the median wall positions — both stay at `0.965`–`0.994`. The bounding box also cannot split a cluster of touching boxes and knows nothing about faces it does not see.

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

**Tested, not kept: weighting each point by its depth noise.** The simulator adds depth noise $\sigma = \sigma_d\, z^2$ ($\sigma_d$ = `depth_std` in `savi_box_simulator.py`; $z$ = depth along the camera's optical axis), the usual model of an RGB-D camera, so a point at 1.5 m is 2.25× noisier than one at 1 m. Least squares assumes the same $\sigma$ for every residual; the textbook fix is to divide each residual by its own $\sigma$ (as `GEOMETRY_SIGMA` / `COLOUR_SIGMA` do for the two kinds of error): $r_i \to r_i\,(z_{ref}/z_i)^2$, with $z_{ref}$ the median depth (so the weights average ~1 and `F_SCALE` keeps its meaning). Which camera saw a point is lost in the aggregation, so $z_i$ was its depth in the nearest camera that has it in front (occlusions ignored). Only the distance term was weighted, not the colour term.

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

#### Level 4: how to weigh the geometric and the colour errors (Parte 06, Ex. 3)

Distances (m) and colour differences (chromaticity, no unit) cannot be added as they are. Each error is divided by its **expected size** $\sigma$, so both become "how many $\sigma$ off" and can be summed (the maximum-likelihood weighting for Gaussian noise): a point pays $d/\sigma_g$ for its distance to the box and $c/\sigma_c$ for its colour difference to the box's colour (in metres in the code: $\frac{\sigma_g}{\sigma_c}\,c$).

- $\sigma_g$ = `GEOMETRY_SIGMA` = **2 mm** comes from the sensor: depth noise ~1.5 mm at the table and 2 mm voxels.
- $\sigma_c$ = `COLOUR_SIGMA` cannot simply be the colour noise. The chromaticity noise of one box is ~0.01, but the colour errors that matter are not noise: mixed pixels at the edges, shadows, exposure, a point of the wrong box. Those are **outliers**, and with $\sigma_c = 0.01$ one wrong-coloured point (difference ~0.47) costs 47 $\sigma$ — like a 9 cm distance — so a few of them pull the boxes off the geometry. $\sigma_c$ is therefore how much we *trust* the colour, and we chose it by experiment: **0.15**, so a full colour mismatch costs like a ~6 mm distance — enough to place the seam between two flush boxes, too little to pull a point off the surface it lies on.

The experiment (`./colour_weight_study.py`, 77 s): `level_4`, true poses, the segmentation and the initial boxes done *before* the colours are corrupted (so only the weighting is tested), `--num_boxes 3`; a fraction of the box points gets the colour of another box. Mean 3D IoU:

| `level_4` | 0 % wrong colours | 10 % | 20 % | 30 % |
|---|---:|---:|---:|---:|
| `COLOUR_SIGMA = 0.01` (the chromaticity noise) | 0.997 | 0.876 | 0.652 | 0.653 |
| `COLOUR_SIGMA = 0.03` | 0.997 | 0.993 | 0.989 | 0.960 |
| `COLOUR_SIGMA = 0.05` | 0.995 | 0.996 | 0.991 | 0.977 |
| **`COLOUR_SIGMA = 0.15` (ours)** | **0.998** | **0.996** | **0.995** | **0.995** |
| `COLOUR_SIGMA = 0.5` | 0.993 | 0.994 | 0.996 | 0.995 |
| geometry only (no colour term) | 0.991 | 0.991 | 0.991 | 0.991 |

- **Too much weight on colour** ($\sigma_c$ = 0.01–0.05): perfect with clean colours, but wrong colours drag the boxes (0.65 at 20 %).
- **Too little** ($\sigma_c$ = 0.5, or no colour): robust, but the colour no longer helps to place the seam between the flush boxes (0.991–0.993: the two touching boxes lose ~1 %).
- **0.15–0.5 is a plateau**; 0.15 is the best with clean colours and stays at 0.995 with 30 % wrong colours. So $\sigma_g$ is physical and $\sigma_c$ is tuned, but not sensitive: any value in the plateau works.
- With a clean start and the count known, colour adds little here (0.991 → 0.998); its job is the seam. When the colours are wrong *before* the segmentation, what fails is the start (the colour groups), not the weighting — see the stress test above.

#### Level 4: very similar colours

The colour split and the colour residual were also tested at the other extreme: not wrong colours, but almost equal ones. We created a new scene based on `level_3_aligned`: two aligned boxes with very similar colours, at a colour difference of $\Delta E_{2000} = 5.51$, close to the range (about 1–5) that the human eye can just tell apart. The program identified and separated the two boxes, with a mean IoU of `0.979` (`level_3_aligned`, same layout and same colour, cannot be solved: `0.334`).

![Scene with two aligned boxes of very similar colours](docs/assets/colors/similar_colours_scene.png)
![Estimated boxes (green) over the points of the two similar-colour boxes](docs/assets/colors/similar_colours_boxes.png)

*First image: the scene as a camera sees it (two aligned boxes, almost the same orange). Second image: the two boxes found, in green.*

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

## Extra — New simulator effects: per-camera depth scale error and depth quantization

### Effect 1: per-camera depth scale error

**The effect.** A real RGB-D camera measures depth with a small calibration error that differs from unit to unit (typically 0.5–2 %: the baseline and focal length of a stereo pair, or the projector of a structured-light camera, are never exactly the nominal ones). The professor's simulator has random noise per pixel (`depth_std`) but every camera measures the right scale on average. We added this effect to the simulator (our fork `SAVI_26-27`, `savi_box_simulator.py`): each image $i$ is a different camera with

$$z_{measured} = k_i\, z_{true}, \qquad k_i \sim \mathcal{N}(1,\ \sigma_k^2),$$

with $\sigma_k$ = `depth_scale_std` (e.g. 0.01 = 1 %),

applied before the existing depth noise. Since a pixel's point is $z\,K^{-1}[u, v, 1]^T$, scaling $z$ stretches that camera's whole cloud along its rays: a point 1.2 m away moves $(k_i - 1)\cdot 1.2$ m, e.g. 6 mm for $k_i = 1.005$. Each $k_i$ is written to `ground_truth.json` (`"depth_scale"`), like the photometry. It is off by default (`depth_scale_std = 0` in `base.json`): with it off, the generated scenes are byte-identical to the professor's version.

```bash
cd SAVI_26-27/Trabalho1/simulator
../../../.venv/bin/python savi_box_simulator.py --batch ../../../gw/scenes/level_1/config.json --depth_scale_std 0.01 --output <folder>
```

![What a depth scale error does to a cloud](docs/assets/depth_scale/depth_scale_explained.png)

*Left: one camera seen from the side — every point slides along its own ray by $(k-1)\cdot$distance, i.e. the whole cloud is scaled by $k$ around the camera; a plane stays a plane (the table sinks but stays flat), so each camera's table ends up at its own height: the layers in the figures below. Middle: the real size of the shift, 6 mm at 1.2 m for $k = 1.005$, 24 mm for $k = 1.02$. Right: two cameras with different $k$ see the box at two sizes and places; no rotation + translation can make the copies coincide, so ICP can only compromise. $k$ exaggerated to 1.08 in the drawings. Reproduce from `gw/`: `./depth_scale_plot.py --output ../docs/assets/depth_scale/depth_scale_explained.png`.*

**Results** (same scenes as `level_1` / `level_4`, same seed, so the same $k_i$ in both; one end-to-end run each, `--num_boxes` given, 157–191 s per run):

| Scene | depth scale std | $k_i$ range | registration mean / worst (mm) | 3D IoU | length / width error (mm) | height error (mm) |
|---|---:|---|---:|---:|---:|---:|
| `level_1` | 0 | 1 | 2.7 / 6.9 | **0.978** | 0.9 / 3.5 | 0.1 |
| `level_1` | 0.5 % | 0.994–1.007 | 23.0 / 37.5 | 0.014 (table failed) | — | — |
| `level_1` | 1 % | 0.988–1.014 | 34.5 / 68.8 | 0.891 | 5.6 / 16.2 | 0.1 |
| `level_1` | 2 % | 0.975–1.028 | 66.7 / 120.5 | 0.720 | 24.8 / 50.6 | 1.1 |
| `level_4` | 0 | 1 | 4.0 / 7.0 | **0.936** | 0.9 / 5.4 | 2.8 |
| `level_4` | 0.5 % | 0.994–1.007 | 20.1 / 28.3 | 0.855 | 11.7 / 6.5 | 0.2 |
| `level_4` | 1 % | 0.988–1.014 | 32.9 / 55.3 | 0.734 | 20.7 / 26.5 | 0.2 |
| `level_4` | 2 % | 0.975–1.028 | 64.1 / 107.2 | 0.447 | 38.1 / 64.6 | 0.4 |

![level_1 with 0.5 % depth scale error](docs/assets/depth_scale/level_1_depth_scale_0.005.png)
![level_1 with 2 % depth scale error](docs/assets/depth_scale/level_1_depth_scale_0.02.png)

*Our aggregated cloud (orange) over the one built with the true poses (blue). At 2 % even the true poses do not give one consistent cloud (blue side view: the table in layers a few cm apart), and ours shows the box several times. Made with `./registration_study.py overlay`.*

- **A small scale error costs far more than random noise.** 0.5 % of depth scale already multiplies the registration error by ~8 (2.7 → 23 mm) — compare with the noise study above, where doubling *all* the random noise still left Level 2 at `0.958` (Level 1 `0.711`). Random noise averages out over thousands of points; a scale error is **systematic**: no rigid transformation can make two clouds with different scales coincide, so ICP settles on a compromise pose for each camera, and the chain and the refinement passes spread the mismatch over all cameras.
- **What breaks first is segmentation, not the fit.** With 0.5 % on `level_1` the table appears as several layers; the table detection chose the lowest one (1.69 m from camera 000, the right one was at 1.51 m) and the other layer (255 k points) became an "object": one flat 1.2 m box, IoU 0.014. With 1 % the table was found and the box was fitted (0.891). These are single runs and RANSAC is not seeded: which layer wins is partly luck.
- **Heights stay right, lengths and widths do not.** The height is measured from the table, and the table and the box top come from the same cameras (both scaled the same way), so it stays within ~1 mm; the walls are seen by different cameras with different $k_i$, so each wall appears several times and the box grows by 5–65 mm.
- **What would fix it** (not done): estimate one $k_i$ per camera together with its pose — a similarity transform instead of a rigid one (the Umeyama method gives rotation, translation *and* scale in closed form), or the "joint optimization" extra (refine camera poses, their scales and the boxes together). The table plane and the box faces seen by several cameras are exactly the constraints that would pin the $k_i$ down.

### Effect 2: depth quantization (stereo cameras)

**The effect.** A stereo camera (e.g. Intel RealSense) does not measure depth directly: it measures the **disparity** $d$, how far a point shifts between its two images, and converts it, $z = f B / d$ ($f$ focal length in pixels, $B$ baseline between the two lenses). The disparity is measured in steps (its sub-pixel resolution, e.g. 1/8 px), so depth can only take some values — the same idea as quantizing a neural network's weights to 8 or 4 bits, here applied to a measurement. Since $z = fB/d$, the gap between two possible depths grows with the square of the distance:

$$\Delta z \approx \frac{z^2\,\Delta d}{f\,B}$$

7 mm at 1.2 m for $\Delta d$ = 1/8 px ($f$ = 525 px, $B$ = 5 cm), but 4 cm at 3 m and 12 cm at 5 m. We added it to the simulator after the random depth noise (`--depth_quant_px STEP`, `noise.depth_quant_px`, `noise.stereo_baseline`; off by default, scenes then byte-identical to the original).

![Depth quantization](docs/assets/depth_scale/depth_quant_explained.png)

*Top: measured vs true depth (a staircase) and the size of the steps vs distance (dashed: the depth scale shift, for comparison). Bottom: camera 000's points in a 4 cm strip through `level_1`, without and with 0.5 px steps — the flat table and the box top break into short tilted bands with gaps between them (the possible depths), the wall is sheared. Reproduce from `gw/`: `./depth_quant_plot.py --quantized <scene generated with --depth_quant_px 0.5> --output ...`.*

### The two effects compared

Same scenes and seed, both effects at a similar size **at 1.2 m** (where the table and the boxes are). For each scene: our registration end to end, and segmentation + fit alone on the clouds aligned with the **true** poses (`./sensor_effects_compare.py`, 3 min for the 14 scenes, after one `./main.py` run per scene; single runs):

| Scene | Effect | Size at 1.2 m | Registration mean | IoU end to end | IoU, true poses |
|---|---|---:|---:|---:|---:|
| `level_1` / `level_4` | none | — | 2.7 / 4.0 mm | 0.978 / 0.936 | 0.999 / 0.998 |
| `level_1` / `level_4` | depth scale, 0.5 % | 6 mm | 23 / 20 mm | 0.010 / 0.855 | 0.963 / 0.955 |
| `level_1` / `level_4` | depth scale, 1 % | 12 mm | 35 / 33 mm | 0.891 / 0.734 | 0.929 / 0.914 |
| `level_1` / `level_4` | depth scale, 2 % | 24 mm | 67 / 64 mm | 0.720 / 0.448 | 0.814 / 0.564 |
| `level_1` / `level_4` | quantization, 1/8 px | 7 mm | 471 / 383 mm | 0.838 / 0.499 | 0.999 / 0.977 |
| `level_1` / `level_4` | quantization, 1/4 px | 14 mm | 1501 / 1514 mm | 0.157 / 0.098 | 0.998 / 0.993 |
| `level_1` / `level_4` | quantization, 1/2 px | 27 mm | 1391 / 1396 mm | 0.021 / 0.096 | 0.992 / 0.978 |

(The end-to-end IoU here is measured in the ground-truth table frame, so it can differ by ~0.01 from what `main.py` prints.)

![Depth scale error vs depth quantization](docs/assets/depth_scale/sensor_effects_compare.png)

The two effects fail in **opposite places**:

- **Depth scale error: the data itself is inconsistent.** Even with the true poses the fit degrades (0.96 → 0.56): the cameras disagree about where the surfaces are, and no pose can fix that. Registration degrades only moderately (20–67 mm) — ICP finds a compromise.
- **Quantization: the fit does not care, registration collapses.** With the true poses the IoU stays at 0.977–0.999: each camera's steps fall in different places, so the 8 clouds together average them out, like noise. But registration fails already at 1/8 px (cameras off by 0.4–1.5 m). The reason is the $z^2$: registration relies on the **room** (see the background question in Part 1), and the room is 2–5 m away, where the steps are 4–12 cm and the walls and floor become stripes. Check: registering the 1/8 px `level_1` with only the points closer than 1.8 m (38 % of them) gives **7.6 mm** (5 s) instead of 483 mm with all of them; up to 3 m, 1382 mm.
- **What would fix each one** (not done): for the scale error, a similarity transform per camera (pose + scale, Umeyama) or the joint optimization; for the quantization, weighting or cutting the registration's points by distance (their depth error grows as $z^2$) — although on clean scenes the far room is what makes registration work, so the cut should depend on the sensor.

## Difficulties encountered

The main problems we hit, in pipeline order, and what solved them (details in the sections above):

1. **Registration lost cameras.** RANSAC between neighbours sometimes slid by ~1 m (`007 → 006` in `level_3_heights` / `level_3_stacked`), and with camera `000` fixed the other cameras agreed with each other while drifting ~0.4° from it. Solved with ring closure (the last camera also matched with `000`), several RANSAC attempts with ICP picking the best, and refinement passes that re-align every camera, `000` included. A later speed-up that refined only the best coarse-ICP candidate lost three cameras in 3 of 3 runs on `level_1` (IoU `0.977 → 0.507`), so it was reverted.
2. **Run-to-run variation.** RANSAC is not seeded, so two runs of the same code differ by ~1 mm in registration and up to ~0.01 in IoU. Small changes to the box fitting were therefore compared on the true poses (Part 3 alone, repeatable), and end-to-end results are single runs.
3. **The table plane.** RANSAC also finds the floor and the tops of big boxes; the tops of four large boxes formed a plane closer to camera `000` than the table. Solved with a coverage test of the candidate plane (with hole filling), a rule that rejects a plane lying on a larger one, and removal of the floor.
4. **Colours (Level 4).** The same box looks darker on its sides than on its top, and with `--exposure_changes` every camera sees different colours. Solved with chromaticity (brightness-free colour) peaks and, as an extra, the photometric correction of every image to image `000`.
5. **Bounding-box oversizing.** Open3D's box encloses the noisy points (questions above). Our initial box uses the median wall positions and the table plane for the bottom.
6. **Boxes growing for free, overlapping, or splitting wrongly.** The point → surface term alone let thin slabs cover the whole footprint (`level_4`, IoU `0.142`); solved with the face-support term, the overlap penalty and the interior-point penalty.
7. **Unknown number of boxes.** Deciding when a cluster holds another box needed its own evidence (unexplained faces) and an acceptance test; three bugs followed — the side-by-side split never proposed (`level_3_widths`), flying pixels pulling a floating box down, stacked boxes floating a few mm above their support. `level_3_aligned` stays unsolvable without `--num_boxes`: two flush boxes of the same size and colour look exactly like one.
8. **Misleading diagnostics.** The first cost plot compared costs over different numbers of points (search on 12 000, final fit on 60 000, polish on all), and the parameter plot showed only the final fit (flat lines); both were redone (cost per point, accepted fits only).
9. **Time.** Registration takes ~1.5 min per scene on the simulator scenes, which matters for the 20-minute presentation-day window; ICP uses a 1 cm voxel cloud and the box search a 12 000-point sample. Timing each stage of `register_scene` on a 7-camera scene (`caixa_3_no_ring`, 2.1 M points aggregated, 167 s in total, 154 s of it Part 1) showed that ICP, not RANSAC, is the cost:

   | Stage | Time | Share of the timed registration |
   |---|---:|---:|
   | Chain ICP (every RANSAC candidate, coarse + fine) | 75.2 s | 50.4 % |
   | Refinement passes (3 passes, every camera against all the others) | 56.0 s | 37.5 % |
   | RANSAC (5 attempts per neighbour) | 15.7 s | 10.5 % |
   | Preprocessing (features, FPFH, ICP clouds) | 2.2 s | 1.5 % |
   | Merging the ICP target in the chain | 0.1 s | 0.1 % |
   | **Total timed** | **149.2 s** | |

## Presentation day (2 December): running the professor's scenes

The professor publishes 5 new scenes (no `ground_truth.json`, no `config.json`, ~200 MB) in his repository at the start of the session; we have 30 minutes, then commit and push the **results** (never the scenes), and present from that commit (`git stash -u`, `git fetch`, `git checkout <commit>`).

**Setup (done the day before):** a separate copy of the professor's repository *next to* ours, `../SAVI_26-27_professor` (`git clone https://github.com/miguelriemoliveira/SAVI_26-27.git SAVI_26-27_professor`). The scenes must stay **outside** this repository: they must not be committed, and `git stash -u` would hide them during the presentation.

```bash
cd ../SAVI_26-27_professor && git pull && cd ../point_cloud_image_box_detection_SAVI/gw      # 1. get the scenes
source ../.venv/bin/activate
./run_presentation.py ../../SAVI_26-27_professor/Trabalho1/cenas_dia_apresentacao --boxes <scene>=<N> ...   # 2. number of boxes from his README
./show_result.py --scene ../../SAVI_26-27_professor/Trabalho1/cenas_dia_apresentacao/<scene>                 # 3. look at each one (no re-run)
cd .. && git add gw/results_presentation && git commit -m "Presentation results" && git push           # 4. by minute ~25
git tag -a apresentacao -m "Last commit before the evaluation" && git push origin apresentacao     # 5. tag it (also before the end)
```

The tag `apresentacao` marks the commit we present from, so it is easy to find in the commit list (`git checkout apresentacao` works like `git checkout <id>`). Create and push it together with the results, before the half hour ends. If it has to move to a later commit (still inside the half hour): `git tag -fa apresentacao -m "..." && git push -f origin apresentacao`.

- `run_presentation.py` runs `main.py` on every scene, 2 at a time, saves `result.json`, the trace, the plots and the log of each in `gw/results_presentation/<scene>/`, stops a scene after 8 min so one bad scene cannot use the half hour, and writes `summary.md`. `--skip_done` runs again only what has no result yet.
- `show_result.py` prints the boxes and opens the 3D view (our boxes over the cloud built with our poses) from the saved files in ~15 s; `--gif fit.gif` also saves the optimization.
- Do not `git commit -a`: only `gw/results_presentation` (and code) goes in, never `SAVI_26-27`.

**Dry run (1 Dec), 5 unseen scenes** made like the professor's (our configs with a new seed, one with exposure changes; ground truth and config deleted, scored afterwards with the ground truth regenerated from the same seed):

| Scene | like | time | mean 3D IoU |
|---|---|---:|---:|
| `cena_1` | `level_2` | 145 s | 0.990 |
| `cena_2` | `level_3_heights` | 174 s | 0.955 |
| `cena_3` | `level_4` + exposure changes | 151 s | 0.932 |
| `cena_4` | `level_3_stacked` | 163 s | 0.961 |
| `cena_5` | `stress_test3` (8 boxes) | 167 s | 0.973 |
| **all 5** (2 at a time) | | **7 min 43 s** | **0.962** |

The professor's `git stash -u` / `git checkout <commit>` / `git checkout main` / `git stash pop` sequence was also tried on a copy of the repository: the results are there at the commit, unsaved files come back after `stash pop`. Everything shown at the presentation must be in that commit (code included).

**Known weak spots** (if a scene tests them): cameras not in a ring (`random_camera`: registration fails), two boxes of the same colour flush or stacked with the same footprint (cannot be solved, see Level 3), colours closer than $\Delta E_{2000} \approx 5$ (tested down to 5.51, see Level 4), a table tilted more than ~20° (registration often fails, see "Tilted table" in Part 2).

## Presentation day results (2 December)

The professor's 5 scenes (`Trabalho1/cenas_dia_apresentacao`, no ground truth), run with `./run_presentation.py` (3 ICP passes, `MIN_TABLE_FILL = 75 %`), **2 scenes at a time, 7 min 9 s for all 5**; results in `gw/results_presentation/` (commit `43a2b47`, tag `apresentacao`). Without ground truth there is no IoU: the verdicts come from the logs and the fitted boxes (dimensions in mm, length × width × height; z = height of the base above the table).

| Scene | What it tests | Time | Boxes found | Verdict |
|---|---|---:|---|---|
| `cena_1` | registration, handheld cameras (not a ring, different heights and spacing, not all the way round), 7 images | 196 s | 179×259×140, 299×120×100, **798×1209×179** | ❌ registration failed: the scene came out doubled (table 2.18 × 1.34 m, 14 objects); the third "box" is a misplaced copy of the table and boxes |
| `cena_2` | a different table (size, height, **tilted ~5°**), a small box near the edge | 170 s | 200×202×180, 240×162×120, **80×82×80** | ✅ table found from the data (1.04 × 0.73 m, 98 % covered); the 80 mm box near the edge kept |
| `cena_3` | other colour and sizes (a cube, a long low box), 10 images | 166 s | 222×160×140, **102×400×80**, **121×121×120** | ✅ |
| `cena_4` | Level 3: same colour, touching, two side by side with different heights, a third stacked and rotated | 115 s | 204×178×100, 301×205×200, 160×125×80 at **z = 200.1**, yaw 25° | ✅ one cluster split into 3; the stacked box rests on the 200 mm box |
| `cena_5` | Level 4: 4 colours touching, two flush of the same height (only colour separates them), a very low box, one stacked and rotated | 118 s | 279×206×150, 201×206×150, **249×150×40**, 139×106×100 at **z = 150.1**, yaw −20° | ✅ the flush pair meets at the same seam (x ≈ 6.6 mm); the 40 mm box survives the 8 mm table cut; the stacked box rests on its support |

![cena_1](docs/assets/presentation/cena_1.gif) ![cena_2](docs/assets/presentation/cena_2.gif) ![cena_3](docs/assets/presentation/cena_3.gif)
![cena_4](docs/assets/presentation/cena_4.gif) ![cena_5](docs/assets/presentation/cena_5.gif)

*The fit of each scene replayed from `optimization_trace.json` (green = our boxes over the aggregated cloud). Made with `./show_result.py --scene <scene> --gif <file> --no_window`.*

**`cena_1` (why it failed).** Our registration chains each camera to the previous one and assumes overlapping neighbours around a ring. Turning off the ring closure, the refinement passes, or both did not help (still ~2.15 × 1.30 m table, 13 objects), so the error is in the first neighbour matches: with 7 handheld views on an irregular path, consecutive views do not overlap enough for FPFH + RANSAC. The fix (not done): match each camera against all the others and keep the best-supported pairs (a pose graph), instead of only its neighbour. The professor's question for this scene — some box faces are never seen: the bounding box stops at the last points, so it is short on the unseen side; our fit's face-support term only penalises *visible* faces, so on the unseen side the size regularisation decides.

**Tilted tables, 15° and 20°, with ground truth** (our scenes, made with the professor's new simulator: `level_4` layout tilted about x, configs `gw/configs/tilt_15.json` and `tilt_20.json`; results in `gw/results_extra/tilt_15/` and `tilt_20/`). Both run end to end with `main.py`, scored with `./evaluate.py`:

| Tilt | Registration (mean) | Table found | 3D IoU, least squares | 3D IoU, bounding box | Time |
|---:|---:|---|---:|---:|---:|
| 15° | 1.7 mm | 1.23 × 0.85 m, 98 % covered | **0.985** | 0.937 | 2.5 min |
| 20° | 2.0 mm | 1.25 × 0.85 m, 95 % covered | **0.983** | 0.930 | 1.8 min |

Per box, ours vs the truth (centre and length × width × height in mm, in the table's frame):

| Tilt | Box | Ours | True | IoU | Errors |
|---:|---|---|---|---:|---|
| 15° | 1 | (−149.5, −3.4) · 301 × 222 × 150 | (−150, 0) · 300 × 220 × 150 | | size ≤ 2 mm |
| 15° | 2 | (90.8, −6.7) · 180 × 222 × 150 | (90, 0) · 180 × 220 × 150 | | size ≤ 2 mm |
| 15° | 3 | (−26.9, 185.8) · 200 × 160 × 150 | (−30, 190) · 200 × 160 × 150 | | size 0 mm |
| 20° | 1 | (−154.1, 0.9) · 300 × 221 × 150 | (−150, 0) · 300 × 220 × 150 | 0.983 | position 1.7 mm, length +0.2, width +0.9, height +0.1 mm |
| 20° | 2 | (−34.8, 191.2) · 198 × 160 × 150 | (−30, 190) · 200 × 160 × 150 | 0.986 | position 0.9 mm, length −1.9 mm |
| 20° | 3 | (85.1, 0.7) · 178 × 221 × 150 | (90, 0) · 180 × 220 × 150 | 0.978 | position 1.2 mm, length −2.3, width +1.0 mm |

(For 20° the position errors are from `evaluate.py`, which compares in the true table frame; the centres listed come from our own table frame, whose origin and axes differ by a few mm and < 1°, which is why they look further apart than the errors.)

![The 15° tilted table, 3D view of show_result.py](docs/assets/presentation/tilt_15_room.jpg)

*15°: the room in the 3D view of `./show_result.py` — the table tilted, the three boxes (blue, green, red) on it.*

| 15°, from above | 15°, from the side |
|---|---|
| ![15° from above](docs/assets/presentation/tilt_15_front.png) | ![15° from the side](docs/assets/presentation/tilt_15_side.png) |
| **20°, from above** | **20°, from the side** |
| ![20° from above](docs/assets/presentation/tilt_20_front.png) | ![20° from the side](docs/assets/presentation/tilt_20_side.png) |

*Our boxes in green, the true boxes in red (almost entirely hidden under the green ones: they coincide). The side views look along the tilt axis, so the slope of the table is visible; the boxes sit flush on it. Rendered with `./render_scene.py --scene <scene> --result <result.json> --view front|side --output <png>`.*

![15° tilted table, the fit](docs/assets/presentation/tilt_15.gif)

*The 15° fit replayed (green = fit, red = true). Everything is measured in the table's own frame (z = the measured normal of the tilted table), so the tilt does not show in the boxes: all at z = 0, sizes within 2.3 mm. The configs of the tilted scenes are in `gw/configs/` (`tilt_15.json`, `tilt_20.json`, `tilt_x30.json`, `tilt_y30.json`).*

## Getting the professor's updates

`SAVI_26-27/` is a git submodule pointing to our fork `gabriel-t-ribeiro/SAVI_26-27` (remote `origin`), whose `upstream` is the professor's repository. The fork has our commits on top of his: two new sensor effects in the simulator (depth scale error and depth quantization, extra, see above). Our pipeline code never goes there (it lives in `gw/`).

1. Bring the professor's commits into the fork (his changes are merged with ours; if he edits the same lines of `savi_box_simulator.py`, git stops and the conflict is resolved by hand):

```bash
cd SAVI_26-27
git fetch upstream
git merge upstream/main
git push origin main
cd ..
```

   (or, on GitHub, **Sync fork** on `gabriel-t-ribeiro/SAVI_26-27`, then `git -C SAVI_26-27 pull`.)

2. Record the new submodule commit in this repo:

```bash
git add SAVI_26-27
git commit -m "Update professor's material"
git push
```

Always push the fork (step 1) before this repo (step 2): this repo stores only the commit id of the submodule, and a clone can fetch it only if that commit is on GitHub.

## AI use declaration

While developing this project, the authors used Claude (Anthropic, Claude Opus 5.5) and Gemini 4 (Google) to help
write, review and debug the code, to explain the methods and their parameters, to run and compare experiments, to
generate figures, and to draft and edit the documentation, this README and the GitHub Pages site. After using these
tools, the authors reviewed, tested and edited the content as needed and take full responsibility for the code, the
results and the integrity of this work.
