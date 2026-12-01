#!/usr/bin/env python3
"""Part 1 analysis: the experiments behind the answers in README.md (registration questions).

Usage (from inside gw/):
    ./registration_study.py background --scene scenes/level_1 --runs 2
        ICP with the whole clouds vs. only the table and the boxes (background removed), from scratch.
    ./registration_study.py chain --scene scenes/level_1
        error of every camera after the chain alone (REFINEMENT_PASSES = 0) and after the refinement passes.
    ./registration_study.py overlay --scene scenes/level_1 --result a/result.json b/result.json \\
            --label "good" "3 cameras lost" --output ../docs/assets/registration/level_1_overlay.png
        the aggregated cloud with the estimated poses (orange) over the one with the true poses (blue).

ground_truth.json is only used to measure the errors (and, for `background`, nothing else: the region of the
table is found with OUR registration and segmentation of the whole clouds).
"""

import argparse
import contextlib
import io
import json
import textwrap
import time

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

import evaluation
import registration
import segmentation

AGGREGATE_VOXEL = 0.002


def load(scene):
    """(names, clouds, true T_camera0_camera) for the clouds that have a true pose."""
    names, clouds = registration.load_scene_clouds(scene)
    gt = evaluation.load_ground_truth(scene)
    known = {c["image"] for c in gt["cameras"]}
    keep = [i for i, n in enumerate(names) if n in known]
    names, clouds = [names[i] for i in keep], [clouds[i] for i in keep]
    return names, clouds, evaluation.true_camera_transforms(gt, names)


def register(clouds, names):
    with contextlib.redirect_stdout(io.StringIO()):
        return registration.register_scene(clouds, names, verbose=False)


def errors(transforms, true):
    return np.array([evaluation.compute_registration_error(a, b) for a, b in zip(transforms, true)])


def print_errors(title, names, e, seconds):
    print(f"\n  {title} ({seconds:.0f} s)")
    print("  camera | translation (mm) | rotation (deg)")
    for n, (t, r) in zip(names, e):
        print(f"    {n} | {t:16.2f} | {r:14.3f}")
    print(f"   mean | {e[:, 0].mean():16.2f} | {e[:, 1].mean():14.3f}")


def table_only(clouds, transforms, margin=0.05, max_height=0.5):
    """Each cloud cropped (in its own frame) to the table top and what is on it.

    The table is found on the aggregated cloud of OUR registration (segmentation.segment_objects), then every
    point is kept if, in the table frame, it is over the table (+ margin) and between 5 cm under the top and
    max_height above it.
    """
    aggregated = registration.aggregate(clouds, transforms).voxel_down_sample(AGGREGATE_VOXEL)
    seg = segmentation.segment_objects(aggregated, verbose=False)
    half = np.asarray(seg.table_size) / 2 + margin
    T_table_camera0 = np.linalg.inv(seg.T_camera0_table)
    out = []
    for cloud, T in zip(clouds, transforms):
        p = np.asarray(cloud.points)
        q = (T_table_camera0 @ T @ np.c_[p, np.ones(len(p))].T).T[:, :3]
        keep = (np.abs(q[:, 0]) < half[0]) & (np.abs(q[:, 1]) < half[1]) & (q[:, 2] > -0.05) & (q[:, 2] < max_height)
        out.append(cloud.select_by_index(np.where(keep)[0]))
    return out


def background(args):
    names, clouds, true = load(args.scene)
    for run in range(args.runs):
        t = time.time()
        T_full = register(clouds, names)
        print_errors(f"run {run + 1}: whole clouds (table + boxes + background)", names, errors(T_full, true),
                     time.time() - t)
        cropped = table_only(clouds, T_full)
        kept = sum(len(c.points) for c in cropped) / sum(len(c.points) for c in clouds)
        t = time.time()
        T_crop = register(cropped, names)
        print_errors(f"run {run + 1}: only the table and the boxes ({100 * kept:.0f} % of the points)", names,
                     errors(T_crop, true), time.time() - t)


def chain(args):
    names, clouds, true = load(args.scene)
    saved = registration.REFINEMENT_PASSES
    for passes in (0, saved):
        registration.REFINEMENT_PASSES = passes
        t = time.time()
        T = register(clouds, names)
        e = errors(T, true)
        print_errors(f"REFINEMENT_PASSES = {passes}", names, e, time.time() - t)
        # does the last image align with the first? relative pose 007 -> 000 vs the true one
        last = evaluation.compute_registration_error(T[-1], true[-1])
        print(f"  last camera vs camera 000: {last[0]:.2f} mm, {last[1]:.3f} deg")
    registration.REFINEMENT_PASSES = saved


def overlay(args):
    names, clouds, true = load(args.scene)
    true_cloud = registration.aggregate(clouds, true).voxel_down_sample(0.005)
    seg = segmentation.segment_objects(registration.aggregate(clouds, true).voxel_down_sample(AGGREGATE_VOXEL),
                                       verbose=False)
    T_table_camera0 = np.linalg.inv(seg.T_camera0_table)

    def in_table(cloud):
        p = np.asarray(cloud.points)
        return (T_table_camera0 @ np.c_[p, np.ones(len(p))].T).T[:, :3]

    panels = []
    for path, label in zip(args.result, args.label):
        with open(path) as f:
            by_name = {c["image"]: np.array(c["T_camera0_camera"]) for c in json.load(f)["cameras"]}
        T = [by_name[n] for n in names]
        e = errors(T, true)
        est_cloud = registration.aggregate(clouds, T).voxel_down_sample(0.005)
        panels.append((label, e, in_table(est_cloud)))
    q_true = in_table(true_cloud)

    def region(q, height=0.45):
        half = np.asarray(seg.table_size) / 2 + 0.25
        return q[(np.abs(q[:, 0]) < half[0]) & (np.abs(q[:, 1]) < half[1]) & (q[:, 2] > -0.02) & (q[:, 2] < height)]

    fig, axes = plt.subplots(2, len(panels), figsize=(6.2 * len(panels), 8.0), squeeze=False,
                             gridspec_kw={"height_ratios": [3, 1]})
    t = region(q_true)
    for col, (label, e, q) in enumerate(panels):
        s = region(q)
        top, side = axes[0, col], axes[1, col]
        top.scatter(t[:, 0], t[:, 1], s=0.15, c="tab:blue", alpha=0.35, rasterized=True)
        top.scatter(s[:, 0], s[:, 1], s=0.15, c="tab:orange", alpha=0.35, rasterized=True)
        top.set(title=f"{label}\nmean error {e[:, 0].mean():.1f} mm / {e[:, 1].mean():.2f}°, "
                      f"worst camera {e[:, 0].max():.0f} mm", xlabel="x, table frame (m)", ylabel="y (m)",
                aspect="equal")
        band_t, band_s = t[np.abs(t[:, 1]) < 0.01], s[np.abs(s[:, 1]) < 0.01]      # 2 cm slice through y = 0
        side.scatter(band_t[:, 0], band_t[:, 2], s=1.0, c="tab:blue", alpha=0.5, rasterized=True)
        side.scatter(band_s[:, 0], band_s[:, 2], s=1.0, c="tab:orange", alpha=0.5, rasterized=True)
        side.set(title="side view: 2 cm slice through y = 0", xlabel="x (m)", ylabel="height above the table (m)",
                 aspect="equal")
    handles = [plt.Line2D([], [], marker="o", ls="", color="tab:blue", label="true poses"),
               plt.Line2D([], [], marker="o", ls="", color="tab:orange", label="estimated poses")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    title = (f"{args.scene.rstrip('/').split('/')[-1]}: aggregated cloud with the estimated poses over the one "
             f"with the true poses (top view of the table area, and a side slice)")
    fig.suptitle(textwrap.fill(title, 70 * len(panels)))
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    if args.output:
        fig.savefig(args.output, dpi=110)
        print(f"  saved {args.output}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("background")
    p.add_argument("--scene", required=True)
    p.add_argument("--runs", type=int, default=1)
    p = sub.add_parser("chain")
    p.add_argument("--scene", required=True)
    p = sub.add_parser("overlay")
    p.add_argument("--scene", required=True)
    p.add_argument("--result", nargs="+", required=True, help="result.json files (their camera poses)")
    p.add_argument("--label", nargs="+", required=True)
    p.add_argument("--output", default=None)
    args = parser.parse_args()
    o3d.utility.random.seed(0)
    {"background": background, "chain": chain, "overlay": overlay}[args.command](args)


if __name__ == "__main__":
    main()
