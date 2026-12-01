#!/usr/bin/env python3
"""Part 2: where do the points of each true box that the segmentation misses go? (figure in README.md)

Usage (from inside gw/):
    ./segmentation_recall_plot.py ../docs/assets/segmentation_recall.png scenes/level_1 scenes/level_4

The clouds are aggregated with the true poses (as evaluate.py --eval_segmentation). For every true box, its
points (5 mm margin, as the recall metric) are split into: kept in a segmented set, cut because they are
<= MIN_HEIGHT above the table, left out by the colour split (no clear colour), or other. Histogram over the
height above the table per scene, and the last scene seen from above.
"""
import contextlib, io, sys, time
import numpy as np, open3d as o3d
import matplotlib.pyplot as plt
import evaluation, registration, segmentation

OUT = sys.argv[1]
SCENES = sys.argv[2:]
fig, axes = plt.subplots(1, len(SCENES) + 1, figsize=(6.0 * (len(SCENES) + 1), 5.2), squeeze=False)
for col, scene in enumerate(SCENES):
    t0 = time.time()
    o3d.utility.random.seed(0)
    gt = evaluation.load_ground_truth(scene)
    names, clouds = registration.load_scene_clouds(scene)
    known = {c["image"] for c in gt["cameras"]}
    names, clouds = zip(*[(n, c) for n, c in zip(names, clouds) if n in known])
    T = evaluation.true_camera_transforms(gt, names)
    agg = registration.aggregate(clouds, T).voxel_down_sample(0.002)
    with contextlib.redirect_stdout(io.StringIO()):
        seg = segmentation.segment_objects(agg, verbose=False)
    P = np.asarray(agg.points)
    q = segmentation.to_frame(P, seg.T_camera0_table)          # table frame: z = height above table
    in_set = np.zeros(len(P), bool)
    for idx in seg.object_indices:
        in_set[idx] = True
    no_col = np.zeros(len(P), bool); no_col[seg.no_colour_indices] = True
    print(f"\n{scene}  ({time.time() - t0:.0f} s)")
    ax = axes[0, col]
    bins = np.arange(-6, 170, 2)
    for k, b in enumerate(gt["boxes"]):
        Tb = np.array(b["T_camera0_box"])
        box = evaluation.points_inside_box(P, Tb, b["length"], b["width"], b["height"])         # 5 mm margin (as the metric)
        strict = evaluation.points_inside_box(P, Tb, b["length"], b["width"], b["height"], margin=0.0)
        miss = box & ~in_set
        low = miss & (q[:, 2] <= segmentation.MIN_HEIGHT)
        nc = miss & no_col & ~low
        other = miss & ~low & ~nc
        n = box.sum()
        wall_density = ((box & (q[:, 2] > 0.02) & (q[:, 2] < 0.10)).sum()) / 80.0     # points per mm of height
        wall_low = min(low.sum(), wall_density * segmentation.MIN_HEIGHT * 1000)
        print(f"    wall bottom 8 mm ~{wall_low:.0f} ({100 * wall_low / n:.1f} %), table surface in the 5 mm ring ~{low.sum() - wall_low:.0f} ({100 * (low.sum() - wall_low) / n:.1f} %)")
        print(f"  box {k}: {n} pts, missed {miss.sum()} ({100 * miss.sum() / n:.1f} %): "
              f"<= {segmentation.MIN_HEIGHT * 1000:.0f} mm above table {low.sum()} "
              f"(of which in the 5 mm margin, outside the true box: {(low & ~strict).sum()}), "
              f"no colour {nc.sum()}, other {other.sum()} (outside true box: {(other & ~strict).sum()})")
        z = q[:, 2] * 1000
        ax.hist(z[box & in_set], bins=bins, color="0.75", label="kept in a set" if k == 0 else None)
        ax.hist(z[low], bins=bins, color="tab:red", label=f"cut: ≤ {segmentation.MIN_HEIGHT*1000:.0f} mm above the table" if k == 0 else None)
        ax.hist(z[nc], bins=bins, color="tab:purple", label="no clear colour (seam)" if k == 0 else None)
        ax.hist(z[other], bins=bins, color="tab:orange", label="other (DBSCAN noise / edge)" if k == 0 else None)
    ax.axvline(segmentation.MIN_HEIGHT * 1000, color="tab:red", ls="--", lw=1)
    ax.set(title=scene.split("/")[-1], xlabel="height above the table (mm)", ylabel="points (2 mm bins)", yscale="log")
    ax.legend(fontsize=8, loc="center right")
    if col == len(SCENES) - 1:
        top = axes[0, -1]
        anyb = np.zeros(len(P), bool)
        for b in gt["boxes"]:
            anyb |= evaluation.points_inside_box(P, np.array(b["T_camera0_box"]), b["length"], b["width"], b["height"])
        keep = anyb & in_set
        top.scatter(q[keep, 0], q[keep, 1], s=0.2, c=np.asarray(agg.colors)[keep], rasterized=True)
        m = anyb & ~in_set & (q[:, 2] <= segmentation.MIN_HEIGHT)
        top.scatter(q[m, 0], q[m, 1], s=0.4, c="tab:red", rasterized=True)
        m = anyb & ~in_set & no_col
        top.scatter(q[m, 0], q[m, 1], s=1.5, c="tab:purple", rasterized=True)
        top.set(title=f"{scene.split('/')[-1]} from above: red = cut at the table, purple = no clear colour",
                xlabel="x, table frame (m)", ylabel="y (m)", aspect="equal")
        top.title.set_fontsize(9)
fig.tight_layout()
fig.savefig(OUT, dpi=110)
print("saved", OUT)
