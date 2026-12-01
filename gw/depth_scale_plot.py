#!/usr/bin/env python3
"""Extra (depth scale error): what z_measured = k * z does to a camera's cloud (figure in README.md).

Usage (from inside gw/):
    ./depth_scale_plot.py --output ../docs/assets/depth_scale/depth_scale_explained.png

A pixel (u, v) with depth z gives the point p = z * K^-1 [u, v, 1]^T: its direction is fixed by the pixel, its
distance by z. With z_measured = k * z every point becomes k * p, so it slides along its own ray, away from the
camera if k > 1 (towards it if k < 1), by (k - 1) * |p|. Far points move more than near ones.

  left:   one camera seen from the side, rays to the table and a box: true points and measured points
          (k exaggerated so the shift is visible). Scaling about the camera maps a plane to a parallel plane:
          each camera's table is flat but at its own height, which is why the aggregated table comes in layers
  middle: how far a point moves, (k - 1) * distance, for real values of k
  right:  two cameras with different k see the same box from two sides: each one draws it in a different
          place (exaggerated), and no rigid motion of one cloud can make the two copies coincide
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

K_SHOW = 1.08          # exaggerated k for the drawings (the real ones are 1 +- 0.5-2 %)


def box_outline(cx, cy, length, width):
    x = cx + np.array([-1, 1, 1, -1, -1]) * length / 2
    y = cy + np.array([-1, -1, 1, 1, -1]) * width / 2
    return x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=None, help="save the PNG here (default: show the window)")
    args = parser.parse_args()

    fig, (side, curve, top) = plt.subplots(1, 3, figsize=(17.5, 5.6), gridspec_kw={"width_ratios": [1.25, 1, 1.15]})

    # ---- left: one camera, side view (forward along x, height along y)
    cam = np.array([0.0, 0.7])                       # camera 0.7 m above the table top
    table = np.stack([np.linspace(0.45, 1.7, 14), np.zeros(14)], axis=1)
    box_front = np.stack([np.full(5, 0.95), np.linspace(0.0, 0.15, 5)], axis=1)
    box_top = np.stack([np.linspace(0.95, 1.25, 5), np.full(5, 0.15)], axis=1)
    visible = np.vstack([table[(table[:, 0] < 0.95) | (table[:, 0] > 1.45)], box_front, box_top])
    measured = cam + K_SHOW * (visible - cam)
    side.add_patch(plt.Rectangle((0.95, 0.0), 0.3, 0.15, color="tab:brown", alpha=0.25, lw=0))
    side.plot([0.3, 1.8], [0, 0], color="0.5", lw=3, solid_capstyle="butt")
    for p, q in zip(visible, measured):
        side.plot([cam[0], q[0]], [cam[1], q[1]], color="0.8", lw=0.6, zorder=0)
        side.annotate("", q, p, arrowprops=dict(arrowstyle="->", color="tab:red", lw=0.8))
    side.scatter(*visible.T, s=18, color="tab:blue", zorder=3, label="true points")
    side.scatter(*measured.T, s=18, color="tab:orange", zorder=3, label=f"measured, k = {K_SHOW:g} (exaggerated)")
    side.scatter(*cam, marker="s", s=80, color="k", zorder=4)
    side.annotate("camera", cam, textcoords="offset points", xytext=(8, 6))
    side.set(title="one camera: every point slides along its own ray\n(all scaled by k around the camera: the table sinks but stays flat,\nthe box moves away and grows by k)",
             xlabel="forward (m)", ylabel="height (m)", aspect="equal", xlim=(-0.05, 1.95), ylim=(-0.2, 0.8))
    side.legend(fontsize=8, loc="upper right")

    # ---- middle: the shift for real k
    d = np.linspace(0, 2.5, 100)
    for k, c in ((1.005, "tab:green"), (1.01, "tab:orange"), (1.02, "tab:red")):
        curve.plot(d, (k - 1) * d * 1000, color=c, lw=2, label=f"k = {k:g} ({100 * (k - 1):g} %)")
    curve.plot([1.2, 1.2, 0], [0, 6, 6], color="0.3", ls=":", lw=1)
    curve.annotate("1.2 m, k = 1.005: 6 mm", (1.2, 6), textcoords="offset points", xytext=(8, -14), fontsize=9)
    curve.axvspan(0.9, 1.6, color="0.9", zorder=0)
    curve.text(1.25, 47, "table and boxes\nin our scenes", ha="center", fontsize=8, color="0.35")
    curve.set(title="how far a point moves: (k − 1) · distance", xlabel="distance from the camera (m)",
              ylabel="shift along the ray (mm)", xlim=(0, 2.5), ylim=(0, 52))
    curve.grid(alpha=0.3)
    curve.legend(fontsize=8, loc="upper left")

    # ---- right: two cameras, top view, the same box twice
    bx, by, bl, bw = 0.0, 0.0, 0.30, 0.20
    corners = np.stack(box_outline(bx, by, bl, bw), axis=1)
    top.fill(*corners.T, color="tab:blue", alpha=0.15, label="true box")
    for cam_xy, k, c, name in ((np.array([-1.1, -0.3]), 2 - K_SHOW, "tab:green", "A"),
                               (np.array([1.1, 0.35]), K_SHOW, "tab:orange", "B")):
        seen = cam_xy + k * (corners - cam_xy)
        top.plot(*seen.T, color=c, lw=2, label=f"camera {name}'s copy, k = {k:g}")
        top.scatter(*cam_xy, marker="s", s=70, color=c, zorder=4)
        top.annotate(f"camera {name}", cam_xy, textcoords="offset points", xytext=(-20, 10), fontsize=9)
        for corner in corners[:4]:
            top.plot(*np.stack([cam_xy, cam_xy + max(k, 1) * (corner - cam_xy)]).T, color=c, lw=0.4, alpha=0.5)
    top.set(title="two cameras, different k: two copies of the box\n"
                  "(different sizes: no rigid motion makes them coincide)",
            xlabel="x (m)", ylabel="y (m)", aspect="equal", xlim=(-1.3, 1.3), ylim=(-0.6, 0.65))
    top.legend(fontsize=8, loc="lower right")

    fig.suptitle("Per-camera depth scale error: z_measured = k · z moves every point along its camera ray "
                 "(drawings exaggerated; real k = 1 ± 0.5–2 %)")
    fig.tight_layout()
    if args.output:
        fig.savefig(args.output, dpi=120)
        print(f"  saved {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
