#!/usr/bin/env python3
"""Side view of a stack of boxes, fitted without and with the contact residual (used for the GitHub Pages figure).

Usage (from inside gw/):
    ./contact_plot.py                                                   # stress_test3, shows the window
    ./contact_plot.py --output ../docs/assets/optimization/stress_test3_contact.png

The clouds are aggregated with the ground-truth poses (as segmentation_plots.py --poses true), so registration
errors do not change the figure, then Part 2 and Part 3 run as in main.py (no --num_boxes), twice: with
optimization.CONTACT_WEIGHT = 0 and with its value. --stack names the true boxes of the stack (bottom first,
indices into ground_truth.json); every fitted box is matched to a true box by 3D IoU.

  top:    points in a thin slice through the stack (along the length of the bottom box), fitted boxes (green)
          and true boxes (red, dashed), with the gap between each box and the one below
  bottom: zoom on the seam under the top box
"""

import argparse
import contextlib
import io

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

import bounding_box
import evaluation
import optimization
import photometry
import registration
import segmentation

SLICE = 0.006          # thickness of the slice of points drawn (m)


def fit_scene(scene, contact_weight):
    """(points in the table frame, T_camera0_table, fitted boxes as (K, 7)) with the given CONTACT_WEIGHT."""
    names, clouds = registration.load_scene_clouds(scene)
    gt = evaluation.load_ground_truth(scene)
    known = {c["image"] for c in gt["cameras"]}
    keep = [i for i, n in enumerate(names) if n in known]
    names, clouds = [names[i] for i in keep], [clouds[i] for i in keep]
    transforms = evaluation.true_camera_transforms(gt, names)
    s, b = photometry.estimate_exposure(clouds, transforms)
    clouds = photometry.correct_colours(clouds, s, b)
    aggregated = registration.aggregate(clouds, transforms).voxel_down_sample(0.002)
    seg = segmentation.segment_objects(aggregated, verbose=False)
    seg.object_indices = seg.object_indices[:optimization.MAX_BOXES]
    obj = bounding_box.object_clouds(aggregated, seg)
    points = np.vstack([np.asarray(c.points) for c in obj] + [np.asarray(aggregated.points)[seg.no_colour_indices]])
    colours = np.vstack([np.asarray(c.colors) for c in obj] + [np.asarray(aggregated.colors)[seg.no_colour_indices]])
    offsets = np.cumsum([0] + [len(c.points) for c in obj])
    groups = [np.arange(offsets[k], offsets[k + 1]) for k in range(len(obj))]
    boxes = [bounding_box.bounding_box(c, seg.T_camera0_table) for c in obj]

    saved = optimization.CONTACT_WEIGHT
    optimization.CONTACT_WEIGHT = contact_weight
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fitted = optimization.optimize_boxes(points, boxes, seg.T_camera0_table, association="colour",
                                                 point_colours=colours, groups=groups)
    finally:
        optimization.CONTACT_WEIGHT = saved
    params = np.array([(f.x, f.y, f.z, f.yaw, f.length, f.width, f.height) for f in fitted]).reshape(-1, 7)
    return segmentation.to_frame(points, seg.T_camera0_table), seg.T_camera0_table, params


def plot_stack(points, trues, fits, titles, title=""):
    """trues: the true boxes of the stack (bottom first); fits: one list of matching fitted boxes per panel."""
    base = trues[0]
    c, s = np.cos(base[3]), np.sin(base[3])

    def along(x, y):                                  # coordinates in the frame of the bottom box
        return c * (x - base[0]) + s * (y - base[1]), -s * (x - base[0]) + c * (y - base[1])

    def u_extent(b):                                  # extent of a box's footprint along the bottom box
        cb, sb = np.cos(b[3]), np.sin(b[3])
        us = [along(b[0] + cb * i * b[4] / 2 - sb * j * b[5] / 2, b[1] + sb * i * b[4] / 2 + cb * j * b[5] / 2)[0]
              for i in (-1, 1) for j in (-1, 1)]
        return min(us), max(us)

    def draw(ax, boxes, **style):
        for b in boxes:
            lo, hi = u_extent(b)
            ax.add_patch(plt.Rectangle((lo * 1000, b[2] * 1000), (hi - lo) * 1000, b[6] * 1000, fill=False, **style))

    u, v = along(points[:, 0], points[:, 1])
    half = base[4] / 2 + 0.03
    in_slice = (np.abs(v) < SLICE) & (np.abs(u) < half) & (points[:, 2] > 0.005)
    seam = (trues[-2][2] + trues[-2][6]) * 1000            # under the top box
    fig, axes = plt.subplots(2, len(fits), figsize=(5.5 * len(fits), 8.2), gridspec_kw={"height_ratios": [1.25, 1]},
                             squeeze=False)
    for col, (est, name) in enumerate(zip(fits, titles)):
        ax, zoom = axes[0, col], axes[1, col]
        ax.scatter(u[in_slice] * 1000, points[in_slice, 2] * 1000, s=1.2, c="0.55", rasterized=True)
        draw(ax, trues, ec="tab:red", ls="--", lw=1.3)
        draw(ax, est, ec="tab:green", lw=1.8)
        top = max(b[2] + b[6] for b in trues) * 1000
        ax.set(title=name, xlabel="along the bottom box (mm)", ylabel="height above the table (mm)",
               xlim=(-half * 1000, half * 1000), ylim=(-5, top + 10), aspect="equal")
        for below, above in zip(est[:-1], est[1:]):
            gap = above[2] - (below[2] + below[6])
            ax.annotate(f"gap {gap * 1000:+.1f} mm", (base[4] * 200, (below[2] + below[6]) * 1000 + 10), fontsize=9,
                        va="center", fontweight="bold", color="tab:green" if abs(gap) < 5e-4 else "tab:red")
        lo, _ = u_extent(est[-1])
        window = in_slice & (np.abs(points[:, 2] * 1000 - seam) < 14)
        zoom.scatter(u[window] * 1000, points[window, 2] * 1000, s=4, c="0.55", rasterized=True)
        draw(zoom, trues, ec="tab:red", ls="--", lw=1.5)
        draw(zoom, est, ec="tab:green", lw=2.2)
        zoom.set(xlim=(lo * 1000 - 25, lo * 1000 + 35), ylim=(seam - 12, seam + 12), xlabel="along the bottom box (mm)",
                 ylabel="height (mm)",
                 title=f"zoom on the top box's seam\ntop box bottom {est[-1][2] * 1000 - seam:+.1f} mm from the true seam")
        zoom.grid(alpha=0.3)
    handles = [plt.Line2D([], [], color="tab:green", lw=2, label="fit"),
               plt.Line2D([], [], color="tab:red", ls="--", lw=1.5, label="ground truth"),
               plt.Line2D([], [], marker="o", ls="", color="0.55", label=f"points in a {SLICE * 1000:.0f} mm slice")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", default="scenes/stress_test3")
    parser.add_argument("--stack", type=int, nargs="+", default=[0, 1, 7],
                        help="true boxes of the stack, bottom first (indices into ground_truth.json)")
    parser.add_argument("--seed", type=int, default=0, help="Open3D random seed (RANSAC of the segmentation)")
    parser.add_argument("--output", default=None, help="save the PNG here (default: show the window)")
    args = parser.parse_args()

    gt = evaluation.load_ground_truth(args.scene)["boxes"]
    fits, T = [], None
    for weight in (0.0, optimization.CONTACT_WEIGHT):
        o3d.utility.random.seed(args.seed)
        points, T, params = fit_scene(args.scene, weight)
        trues = [np.array(evaluation.box_in_table_frame(b["T_camera0_box"], b["length"], b["width"], b["height"], T))
                 for b in gt]
        _, matches = evaluation.match_boxes_iou(params, trues)
        by_true = {k: params[j] for k, j, _ in matches if j is not None}
        fits.append([by_true[k] for k in args.stack])
    stack_true = [trues[k] for k in args.stack]
    fig = plot_stack(points, stack_true, fits,
                     ["without contact residual", f"with contact residual (CONTACT_WEIGHT = {optimization.CONTACT_WEIGHT:g})"],
                     "side view of the stack (true poses): a stacked box's bottom is never seen and the cost is almost flat "
                     "over a few mm,\nso without contact nothing puts it on the box below; the contact residual closes the gap")
    if args.output:
        fig.savefig(args.output, dpi=130)
        print(f"  saved {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
