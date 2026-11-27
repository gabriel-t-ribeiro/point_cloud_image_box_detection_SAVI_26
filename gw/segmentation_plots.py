#!/usr/bin/env python3
"""Plots of how segmentation.choose_table() picks the table plane (used for the GitHub Pages figures).

Usage (from inside gw/):
    ./segmentation_plots.py --scene scenes/level_4                      # poses from <scene>/result.json
    ./segmentation_plots.py --scene scenes/level_4 --poses true --seed 0 --output_dir ../docs/assets/segmentation

  <name>_candidates.png  every candidate plane checked, in the frame of the chosen table: top view and
                         side view, with the reason it was rejected (or "chosen")
  <name>_coverage.png    the COVERAGE_CELL grid of the chosen table, without / with binary_fill_holes

--poses true aggregates the clouds with the ground-truth poses (as evaluation.py does for the segmentation
error), so registration errors do not change the figure. --seed fixes Open3D's RANSAC.
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

import evaluation
import registration
import segmentation

# One colour per kind of decision; every rectangle also gets a text label, so colour is not the only cue.
DECISION_COLORS = {"chosen": "tab:green", "box tops": "tab:red", "same surface": "tab:orange",
                   "too small": "tab:gray", "not a table top": "tab:purple"}
MAX_PLOT_POINTS = 60000


def decision_kind(why):
    if why == "chosen":
        return "chosen"
    for kind in ("box tops", "same surface", "too small", "not a table top"):
        if kind in why:
            return kind
    return "not a table top"


def corners_in(plane, T_camera0_frame):
    """The 4 corners of a plane's rectangle (in its own frame: +-L/2, +-W/2, 0) written in another frame."""
    half = plane["size"] / 2
    c = np.array([[sx * half[0], sy * half[1], 0.0, 1.0] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return (np.linalg.inv(T_camera0_frame) @ plane["T"] @ c.T).T[:, :3]


def plot_candidates(points, decisions, title=""):
    """Top view and side view of every candidate plane, in the frame of the chosen table (z up)."""
    chosen = next((p for p in decisions if p["why"] == "chosen"), decisions[-1])
    p = segmentation.to_frame(points, chosen["T"])
    reach = chosen["size"] / 2 + 0.3
    near = (np.abs(p[:, 0]) < reach[0]) & (np.abs(p[:, 1]) < reach[1]) & (p[:, 2] > -0.15) & (p[:, 2] < 0.45)
    p = p[near]
    if len(p) > MAX_PLOT_POINTS:
        p = p[np.random.default_rng(0).choice(len(p), MAX_PLOT_POINTS, replace=False)]

    fig, (ax_top, ax_side) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    sc = ax_top.scatter(p[:, 0], p[:, 1], c=p[:, 2], s=0.4, cmap="Greys", vmin=-0.15, vmax=0.3, rasterized=True)
    fig.colorbar(sc, ax=ax_top, fraction=0.04, pad=0.02, label="height above the chosen table (m)")
    ax_side.scatter(p[:, 0], p[:, 2], s=0.3, c="0.6", rasterized=True)

    for k, plane in enumerate(decisions, start=1):
        color = DECISION_COLORS[decision_kind(plane["why"])]
        c = corners_in(plane, chosen["T"])
        ring = np.vstack([c, c[:1]])
        ax_top.plot(ring[:, 0], ring[:, 1], color=color, lw=2)
        label = dict(color=color, fontsize=11, fontweight="bold", textcoords="offset points", va="center")
        ax_top.annotate(str(k), c[2, :2], xytext=(4 + 11 * (k - 1), 6), **label)     # staggered: planes can coincide
        order = np.argsort(c[:, 0])                     # side view: the rectangle seen edge-on (a slanted line if tilted)
        ax_side.plot(c[order, 0], c[order, 2], color=color, lw=2.5,
                     label=f"{k}: {plane['size'][0]:.2f} x {plane['size'][1]:.2f} m, "
                           f"{100 * plane['coverage']:.0f}% covered - {plane['why']}")
        ax_side.annotate(str(k), c[order[-1], [0, 2]], xytext=(4 + 11 * (k - 1), 0), **label)

    ax_top.set(title="Top view", xlabel="x (m)", ylabel="y (m)", aspect="equal")
    ax_side.set(title="Side view (planes seen edge-on)", xlabel="x (m)", ylabel="z (m)")
    ax_side.grid(alpha=0.3)
    fig.legend(loc="lower center", ncol=1, fontsize=8.5, frameon=False,
               title="candidates, closest to camera 0 first", title_fontsize=9)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.06 + 0.035 * len(decisions), 1, 1))
    return fig


def plot_coverage(points, plane, title=""):
    """The table's coverage grid: covered cells (grey) and, on the right, the cells binary_fill_holes adds (blue)."""
    from matplotlib.colors import ListedColormap
    half = plane["size"] / 2
    extent = (-half[0], half[0], -half[1], half[1])
    raw = segmentation.coverage_mask(points, plane["T"], plane["size"], fill_holes=False)
    filled = segmentation.coverage_mask(points, plane["T"], plane["size"], fill_holes=True)
    cmap = ListedColormap(["white", "0.55", "tab:blue"])          # empty, covered, added by the filling
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, mask, image, name in ((axes[0], raw, raw.astype(int), "without"),
                                  (axes[1], filled, raw.astype(int) + 2 * (filled & ~raw), "with")):
        coverage = mask.sum() * segmentation.COVERAGE_CELL ** 2 / (plane["size"][0] * plane["size"][1])
        ax.imshow(image.T, origin="lower", extent=extent, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        verdict = "passes" if coverage >= segmentation.MIN_TABLE_FILL else "fails"
        ax.set_title(f"{name} binary_fill_holes: {100 * coverage:.0f}% covered\n"
                     f"({verdict} MIN_TABLE_FILL = {100 * segmentation.MIN_TABLE_FILL:.0f}%)", fontsize=9.5)
        ax.set(xlabel="x (m)", ylabel="y (m)")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="0.5") for c in ("0.55", "tab:blue", "white")]
    fig.legend(handles, ["cell with points on the plane", "hole filled (enclosed by covered cells)", "empty"],
               loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def load_aggregated(scene, poses):
    names, clouds = registration.load_scene_clouds(scene)
    if poses == "true":
        transforms = evaluation.true_camera_transforms(evaluation.load_ground_truth(scene), names)
    else:
        with open(os.path.join(scene, "result.json")) as f:
            by_name = {c["image"]: np.array(c["T_camera0_camera"]) for c in json.load(f)["cameras"]}
        transforms = [by_name[n] for n in names]
    return registration.aggregate(clouds, transforms).voxel_down_sample(0.002)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--poses", choices=["result", "true"], default="result",
                        help="camera poses: result.json of main.py (default) or the ground truth")
    parser.add_argument("--seed", type=int, default=0, help="Open3D random seed (RANSAC)")
    parser.add_argument("--output_dir", default=None, help="save the PNGs here (default: show the windows)")
    parser.add_argument("--name", default=None, help="file name prefix (default: the scene folder name)")
    args = parser.parse_args()

    name = args.name or os.path.basename(os.path.normpath(args.scene))
    aggregated = load_aggregated(args.scene, args.poses)
    points = np.asarray(aggregated.points)
    o3d.utility.random.seed(args.seed)
    decisions = []
    segmentation.choose_table(points, segmentation.find_table_planes(aggregated), decisions=decisions)
    chosen = next((p for p in decisions if p["why"] == "chosen"), None)

    figs = {"candidates": plot_candidates(points, decisions, f"{name}: table plane candidates (seed {args.seed})")}
    if chosen is not None:
        figs["coverage"] = plot_coverage(points, chosen, f"{name}: coverage of the chosen table (2 cm cells)")
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        for kind, fig in figs.items():
            path = os.path.join(args.output_dir, f"{name}_{kind}.png")
            fig.savefig(path, dpi=130)
            print(f"  saved {path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
