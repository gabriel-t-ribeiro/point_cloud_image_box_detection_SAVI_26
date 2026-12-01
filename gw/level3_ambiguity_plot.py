#!/usr/bin/env python3
"""Level 3: which cases cannot be solved? Cost of the fit as the seam between two touching boxes moves.

Usage (from inside gw/):
    ./level3_ambiguity_plot.py --output ../docs/assets/optimization/level3_ambiguity.png

For each scene (2 touching boxes of the same colour), the clouds are aggregated with the TRUE poses and segmented
as in main.py. The two true boxes are taken as the start, then only the seam between them is moved: along the
length (side by side) or in z (stacked). Every other parameter stays at its true value. For each seam position the
cost is the one least_squares minimises (optimization._fit_boxes, same residuals, soft_l1), evaluated at that
start, without fitting.

  a clear minimum at the true seam  -> the data says where the seam is (the case can be solved)
  a flat line                       -> every seam explains the points equally well (no information: unsolvable)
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
import registration
import segmentation
from bounding_box import Box

SCENES = [("scenes/level_3_heights", "side by side, different heights"),
          ("scenes/level_3_aligned", "side by side, same size, flush"),
          ("scenes/level_3_stacked_same", "stacked, same footprint")]
MAX_POINTS = 60000
SHOW_OFFSET = 0.04      # the moved seam drawn in the side views (m)


def scene_points(scene):
    """Object points (table frame, true poses), T_camera0_table and the true boxes (table frame)."""
    gt = evaluation.load_ground_truth(scene)
    names, clouds = registration.load_scene_clouds(scene)
    known = {c["image"] for c in gt["cameras"]}
    names, clouds = zip(*[(n, c) for n, c in zip(names, clouds) if n in known])
    aggregated = registration.aggregate(clouds, evaluation.true_camera_transforms(gt, names))
    aggregated = aggregated.voxel_down_sample(0.002)
    with contextlib.redirect_stdout(io.StringIO()):
        seg = segmentation.segment_objects(aggregated, verbose=False)
    obj = bounding_box.object_clouds(aggregated, seg)
    points = np.vstack([np.asarray(c.points) for c in obj] + [np.asarray(aggregated.points)[seg.no_colour_indices]])
    points = segmentation.to_frame(points, seg.T_camera0_table)
    trues = [np.array(evaluation.box_in_table_frame(b["T_camera0_box"], b["length"], b["width"], b["height"],
                                                    seg.T_camera0_table)) for b in gt["boxes"]]
    return points, trues


def extents(b, c, s):
    """Extent of box b along the axes (c, s) (cos, sin of the reference yaw): (u0, u1, v0, v1)."""
    cb, sb = np.cos(b[3]), np.sin(b[3])
    corners = [(b[0] + cb * i * b[4] / 2 - sb * j * b[5] / 2, b[1] + sb * i * b[4] / 2 + cb * j * b[5] / 2)
               for i in (-1, 1) for j in (-1, 1)]
    u = [c * x + s * y for x, y in corners]
    v = [-s * x + c * y for x, y in corners]
    return min(u), max(u), min(v), max(v)


def box_from_extents(u0, u1, v0, v1, z0, z1, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    uc, vc = (u0 + u1) / 2, (v0 + v1) / 2
    return Box(c * uc - s * vc, s * uc + c * vc, z0, yaw, u1 - u0, v1 - v0, z1 - z0)


def seam_sweep(trues, offsets):
    """Two-box starts with the seam moved by each offset (m) from the true seam; (kind, list of [Box, Box])."""
    a, b = trues
    if abs((a[2] + a[6]) - b[2]) < 0.01 or abs((b[2] + b[6]) - a[2]) < 0.01:          # stacked
        low, high = (a, b) if a[2] < b[2] else (b, a)
        seam = low[2] + low[6]
        top = high[2] + high[6]
        starts = [[Box(low[0], low[1], low[2], low[3], low[4], low[5], seam + d - low[2]),
                   Box(high[0], high[1], seam + d, high[3], high[4], high[5], top - seam - d)] for d in offsets]
        return "stacked: seam height", starts
    c, s = np.cos(a[3]), np.sin(a[3])
    ea, eb = extents(a, c, s), extents(b, c, s)
    first, second = (ea, eb) if ea[0] < eb[0] else (eb, ea)
    za, zb = (a, b) if ea[0] < eb[0] else (b, a)
    seam = (first[1] + second[0]) / 2
    starts = [[box_from_extents(first[0], seam + d, first[2], first[3], 0.0, za[6], a[3]),
               box_from_extents(seam + d, second[1], second[2], second[3], 0.0, zb[6], a[3])] for d in offsets]
    return "side by side: seam position along the length", starts


def start_cost(points, boxes):
    """The cost least_squares reports at these boxes (no fitting: only the '(start)' entry is kept)."""
    costs = []
    optimization._fit_boxes(points, boxes, optimization.F_SCALE, optimization.SIZE_REG_XY,
                            optimization.OVERLAP_WEIGHT, max_nfev=1,
                            on_iteration=lambda p, cost, stage: costs.append(cost))
    return costs[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=None, help="save the PNG here (default: show the window)")
    args = parser.parse_args()

    offsets = np.linspace(-0.06, 0.06, 25)
    moved = int(np.argmin(np.abs(offsets - SHOW_OFFSET)))
    fig, axes = plt.subplots(2, len(SCENES), figsize=(5.2 * len(SCENES), 8.4), gridspec_kw={"height_ratios": [1, 1.1]})
    rng = np.random.default_rng(0)
    for col, (scene, title) in enumerate(SCENES):
        ax, view = axes[0, col], axes[1, col]
        o3d.utility.random.seed(0)
        points, trues = scene_points(scene)
        if len(points) > MAX_POINTS:
            points = points[rng.choice(len(points), MAX_POINTS, replace=False)]
        kind, starts = seam_sweep(trues, offsets)
        with contextlib.redirect_stdout(io.StringIO()):
            cost = np.array([start_cost(points, boxes) for boxes in starts])
        rel = 100 * (cost / cost[len(offsets) // 2] - 1)          # % above the cost at the true seam
        print(f"{scene}: {kind}; cost vs true seam, from {rel.min():+.2f} % to {rel.max():+.2f} %")
        ax.plot(offsets * 1000, rel, "o-", ms=3, color="tab:blue")
        ax.axvline(0, color="tab:red", ls="--", lw=1, label="true seam")
        ax.set(title=f"{scene.split('/')[-1]}\n({title})", xlabel=f"{kind.split(': ')[1]}\nmoved from the true seam (mm)")
        top = max(5.0, 1.1 * rel.max())               # a flat line stays flat on a +-5 % axis
        ax.set_ylim(-0.1 * top if top > 5.0 else -5.0, top)
        ax.set_ylabel("cost above the cost at the true seam (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.plot(offsets[moved] * 1000, rel[moved], "o", ms=8, mfc="none", color="tab:green")

        # side view: the points, the two true boxes and the same two boxes with the seam moved
        c, s = np.cos(trues[0][3]), np.sin(trues[0][3])
        u = c * points[:, 0] + s * points[:, 1]
        view.scatter(u * 1000, points[:, 2] * 1000, s=0.3, c="0.6", alpha=0.4, rasterized=True)
        for boxes, style in ((starts[moved], dict(ec="tab:green", lw=1.8)),
                             (starts[len(offsets) // 2], dict(ec="tab:red", ls="--", lw=1.6))):
            for b in boxes:
                u0, u1, _, _ = extents((b.x, b.y, b.z, b.yaw, b.length, b.width, b.height), c, s)
                view.add_patch(plt.Rectangle((u0 * 1000, b.z * 1000), (u1 - u0) * 1000, b.height * 1000, fill=False,
                                             **style))
        view.set(xlabel="along the boxes (mm)", ylabel="height above the table (mm)", ylim=(-10, 280),
                 title=f"side view: seam moved {offsets[moved] * 1000:+.0f} mm costs {rel[moved]:+.1f} %")
    handles = [plt.Line2D([], [], color="tab:red", ls="--", lw=1.6, label="true boxes (true seam)"),
               plt.Line2D([], [], color="tab:green", lw=1.8, label=f"same boxes, seam moved {SHOW_OFFSET * 1000:+.0f} mm "
                                                                    "(green circle above)"),
               plt.Line2D([], [], marker="o", ls="", color="0.6", label="points (true poses)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Level 3: cost of the fit when only the seam between the two boxes moves (true poses)")
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=2.5)
    if args.output:
        fig.savefig(args.output, dpi=120)
        print(f"  saved {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
