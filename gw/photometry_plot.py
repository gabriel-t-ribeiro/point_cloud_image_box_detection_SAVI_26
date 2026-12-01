#!/usr/bin/env python3
"""Extra (photometric correction): the images of a scene with exposure changes, before and after our correction.

Usage (from inside gw/):
    ./photometry_plot.py --scene scenes/level_4_exposure --output ../docs/assets/photometry/level_4_exposure.png

Runs Part 1 (our registration, as main.py) and the photometric estimate (photometry.estimate_exposure: gain s_i0 and
bias b_i0 of every image relative to image 000, from the colours of the points seen by several cameras), then
applies the same correction main.py applies to the clouds, (c - b_i0) / s_i0, to the RGB images, to show it.

  row 1: the images as the cameras took them (each with its own exposure)
  row 2: the same images corrected to the exposure of image 000
  row 3: estimated vs true s_i0 and b_i0 (ground_truth.json, only to compare)
"""

import argparse
import contextlib
import io
import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

import evaluation
import photometry
import registration


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", default="scenes/level_4_exposure")
    parser.add_argument("--output", default=None, help="save the PNG here (default: show the window)")
    args = parser.parse_args()

    o3d.utility.random.seed(0)
    start = time.time()
    names, clouds = registration.load_scene_clouds(args.scene)
    with contextlib.redirect_stdout(io.StringIO()):
        transforms = registration.register_scene(clouds, names, verbose=False)
    s, b = photometry.estimate_exposure(clouds, transforms)
    print(f"  registration + photometry: {time.time() - start:.0f} s")
    gt = evaluation.load_ground_truth(args.scene)
    true = photometry.true_relative_exposure(gt, names) if gt else None

    n = len(names)
    fig = plt.figure(figsize=(2.3 * n, 8.6))
    grid = fig.add_gridspec(3, n, height_ratios=[1, 1, 1.5])
    for k, name in enumerate(names):
        image = cv2.cvtColor(cv2.imread(os.path.join(args.scene, "rgb", f"{name}.png")), cv2.COLOR_BGR2RGB) / 255.0
        corrected = np.clip((image - b[k]) / s[k], 0.0, 1.0)
        for row, (img, text) in enumerate(((image, f"{name}: as taken"),
                                           (corrected, f"{name}: corrected\ns = {s[k]:.3f}, b = {b[k]:+.3f}"))):
            ax = fig.add_subplot(grid[row, k])
            ax.imshow(img)
            ax.set_title(text, fontsize=9)
            ax.axis("off")
    if true is not None:
        for col, (est, tru, label) in enumerate(((s, true[0], "gain $s_{i0}$"), (b, true[1], "bias $b_{i0}$"))):
            ax = fig.add_subplot(grid[2, col * (n // 2):(col + 1) * (n // 2)])
            lo, hi = min(np.nanmin(tru), est.min()), max(np.nanmax(tru), est.max())
            pad = 0.1 * (hi - lo)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="0.6", lw=1, label="estimate = truth")
            ax.scatter(tru, est, color="tab:blue", zorder=3)
            for name, x, y in zip(names, tru, est):
                ax.annotate(name, (x, y), textcoords="offset points", xytext=(5, -10), fontsize=8)
            ax.set(xlabel=f"true {label} (ground_truth.json)", ylabel=f"estimated {label}", aspect="equal",
                   xlim=(lo - pad, hi + pad), ylim=(lo - pad, hi + pad))
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc="upper left")
            ax.locator_params(nbins=5)
    fig.suptitle(f"{args.scene.rstrip('/').split('/')[-1]}: every image has its own exposure (gain and bias); "
                 "corrected to image 000 with the estimated values")
    fig.tight_layout()
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        fig.savefig(args.output, dpi=110)
        print(f"  saved {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
