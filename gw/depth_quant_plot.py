#!/usr/bin/env python3
"""Extra (depth quantization): what a stereo camera's disparity steps do to the depth (figure in README.md).

Usage (from inside gw/):
    ./depth_quant_plot.py --plain scenes/level_1 --quantized <folder>/level_1_depth_quant_0.5 \\
        --output ../docs/assets/depth_scale/depth_quant_explained.png

A stereo camera measures the disparity d = f B / z (pixels) in steps of `step` pixels and converts it back,
z = f B / d. So depth can only take some values; the gap between two of them is dz ~ z^2 step / (f B).
f = 525 px (the simulator's camera), B = 5 cm.

  top left:     measured vs true depth, a staircase
  top right:    the size of the steps vs distance, for the steps simulated (and the depth scale shift, to compare)
  bottom:       camera 000's cloud of the same scene without / with quantization, a 4 cm strip through the table
                seen from the side in the table frame (true pose): the flat table becomes a set of terraces
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

F, B = 525.0, 0.05


def quantize(z, step):
    return F * B / (np.maximum(np.round(F * B / z / step), 1) * step)


def strip(scene, camera="000", half_width=0.02):
    """Camera's points in the table (world) frame, in a strip |y| < half_width over the table."""
    with open(os.path.join(scene, "ground_truth.json")) as f:
        gt = json.load(f)
    T = np.array(next(c["T_world_camera"] for c in gt["cameras"] if c["image"] == camera))
    p = np.asarray(o3d.io.read_point_cloud(os.path.join(scene, "point_clouds", f"{camera}.ply")).points)
    q = p @ T[:3, :3].T + T[:3, 3]
    keep = (np.abs(q[:, 1]) < half_width) & (np.abs(q[:, 0]) < 0.62) & (q[:, 2] > -0.03) & (q[:, 2] < 0.2)
    return q[keep], T[:3, 3]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plain", default="scenes/level_1")
    parser.add_argument("--quantized", required=True, help="the same scene generated with --depth_quant_px")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    with open(os.path.join(args.quantized, "config.json")) as f:
        step_q = json.load(f)["noise"]["depth_quant_px"]

    fig = plt.figure(figsize=(15, 9.2))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
    stair, size = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])

    z = np.linspace(1.0, 1.4, 2000)
    stair.plot(z, z, color="0.6", lw=1, label="true depth")
    for step, c in ((0.25, "tab:orange"), (0.5, "tab:red")):
        stair.plot(z, quantize(z, step), color=c, lw=1.6, label=f"measured, steps of {step:g} px")
    stair.set(title="measured vs true depth: a staircase", xlabel="true depth (m)", ylabel="measured depth (m)",
              aspect="equal")
    stair.grid(alpha=0.3)
    stair.legend(fontsize=8)

    d = np.linspace(0.3, 2.5, 200)
    for step, c in ((0.125, "tab:green"), (0.25, "tab:orange"), (0.5, "tab:red")):
        size.plot(d, d ** 2 * step / (F * B) * 1000, color=c, lw=2, label=f"quantization step, {step:g} px")
        size.plot(1.2, 1.44 * step / (F * B) * 1000, "o", color=c)
    for k, c in ((1.005, "tab:green"), (1.02, "tab:red")):
        size.plot(d, (k - 1) * d * 1000, color=c, lw=1.2, ls="--", label=f"depth scale shift, k = {k:g}")
    size.axvspan(0.9, 1.6, color="0.9", zorder=0)
    size.text(1.25, 2, "table and boxes", ha="center", fontsize=8, color="0.35")
    size.set(title=f"size of the steps: z² · step / (f · B), f = {F:g} px, B = {100 * B:g} cm\n"
                   "(dashed: the depth scale shift, (k − 1) · z, for comparison)",
             xlabel="distance from the camera (m)", ylabel="mm", xlim=(0.3, 2.5), ylim=(0, 60))
    size.grid(alpha=0.3)
    size.legend(fontsize=8, loc="upper left")

    for col, (scene, title) in enumerate(((args.plain, "default noise, no quantization"),
                                          (args.quantized, f"same scene, disparity in steps of {step_q:g} px"))):
        ax = fig.add_subplot(grid[1, col])
        q, cam = strip(scene)
        ax.scatter(q[:, 0], q[:, 2] * 1000, s=1.0, c="tab:blue", alpha=0.6, rasterized=True)
        ax.set(title=f"camera 000, a 4 cm strip through the table (side view)\n{title}",
               xlabel="x, table frame (m)", ylabel="height above the table (mm)", ylim=(-25, 175))
        ax.grid(alpha=0.3)
        ax.annotate(f"camera at x = {cam[0]:.2f} m", (0.02, 0.92), xycoords="axes fraction", fontsize=8)
    fig.suptitle("Depth quantization of a stereo camera: depth comes in steps that grow with distance²")
    fig.tight_layout()
    if args.output:
        fig.savefig(args.output, dpi=120)
        print(f"  saved {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
