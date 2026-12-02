#!/usr/bin/env python3
"""Part 2: why MIN_TABLE_FILL rejects the plane through the box tops of stress_test3 (figure in README.md / site).

Usage (from inside gw/):
    ./coverage_trap_plot.py --output ../docs/assets/segmentation/coverage_trap.png

stress_test3 (true poses): look for up to 20 RANSAC planes until one is the "trap" — a level plane through several
box tops of the same height (and anything else at that height) — and compare it with the real table:
  left:   the scene from above in the real table's frame: all object points (grey), the trap plane's points (orange)
          and its rectangle (cv2.minAreaRect of them, dashed), the table's rectangle (black)
  middle: the real table's coverage grid (2 cm cells, box footprints filled): a solid rectangle
  right:  the trap plane's coverage grid: islands in a mostly empty rectangle
The coverage is a shape test ("is this plane one solid rectangle?"), not a size test.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from matplotlib.colors import ListedColormap

import evaluation
import registration
import segmentation as sg


def planes_of(points, cloud, seed):
    o3d.utility.random.seed(seed)
    out = []
    for t, n, d in sg.find_table_planes(cloud, max_planes=20):
        T, size = sg.table_frame(points, n, d)
        coverage, area = sg.table_coverage(points, T, size)
        out.append(dict(t=t, T=T, size=size, coverage=coverage, area=area))
    return out


def corners(plane, T_view):
    h = plane["size"] / 2
    c = np.array([[sx * h[0], sy * h[1], 0, 1] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))])
    return (np.linalg.inv(T_view) @ plane["T"] @ c.T).T[:, :2]


def grid(ax, points, plane, title):
    mask = sg.coverage_mask(points, plane["T"], plane["size"], fill_holes=True)
    raw = sg.coverage_mask(points, plane["T"], plane["size"], fill_holes=False)
    half = plane["size"] / 2
    ax.imshow((raw.astype(int) + 2 * (mask & ~raw)).T, origin="lower", extent=(-half[0], half[0], -half[1], half[1]),
              cmap=ListedColormap(["white", "0.45", "tab:blue"]), vmin=0, vmax=2, interpolation="nearest")
    ax.add_patch(plt.Rectangle(-half, *(2 * half), fill=False, ec="k", lw=1.2))
    verdict = "passes" if plane["coverage"] >= sg.MIN_TABLE_FILL else "rejected"
    ax.set(title=f"{title}\n{plane['size'][0]:.2f} x {plane['size'][1]:.2f} m, {100 * plane['coverage']:.0f}% covered "
                 f"-> {verdict} at {100 * sg.MIN_TABLE_FILL:.0f}%", xlabel="m", ylabel="m", aspect="equal")
    ax.title.set_fontsize(9.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", default="scenes/stress_test3")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    gt = evaluation.load_ground_truth(args.scene)
    names, clouds = registration.load_scene_clouds(args.scene)
    cloud = registration.aggregate(clouds, evaluation.true_camera_transforms(gt, names)).voxel_down_sample(0.002)
    points = np.asarray(cloud.points)
    for seed in range(10):
        planes = planes_of(points, cloud, seed)
        table = [p for p in planes if abs(p["size"][0] - 1.24) < 0.06 and abs(p["size"][1] - 0.85) < 0.06]
        trap = [p for p in planes if p["area"] >= sg.MIN_TABLE_AREA and 0.5 < p["coverage"] < 0.75 and p["size"][0] < 1.1]
        if table and trap:
            table, trap = table[0], trap[0]
            break
    else:
        raise SystemExit("no seed gave the trap plane")
    print(f"  seed {seed}: table {table['coverage']:.2f}, trap {trap['size'].round(2)} {trap['coverage']:.2f}")

    fig, (top, a, b) = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    q = sg.to_frame(points, table["T"])
    above = (q[:, 2] > 0.01) & (q[:, 2] < 0.4) & (np.abs(q[:, 0]) < 0.75) & (np.abs(q[:, 1]) < 0.55)
    top.scatter(q[above, 0], q[above, 1], s=0.2, c="0.75", rasterized=True)
    p_trap = sg.to_frame(points, trap["T"])
    on = (np.abs(p_trap[:, 2]) < sg.PLANE_DISTANCE) & np.all(np.abs(p_trap[:, :2]) <= trap["size"] / 2, axis=1)
    top.scatter(q[on, 0], q[on, 1], s=0.4, c="tab:orange", rasterized=True)
    top.plot(*corners(table, table["T"]).T, color="k", lw=1.5, label="real table (rectangle of its points)")
    top.plot(*corners(trap, table["T"]).T, color="tab:orange", ls="--", lw=1.8, label="trap plane (rectangle of its points)")
    top.set(title="stress_test3 from above: a level plane through box tops of the same height\n"
                  "(orange) — its rectangle is mostly empty", xlabel="x, table frame (m)", ylabel="y (m)", aspect="equal")
    top.title.set_fontsize(9.5)
    top.legend(fontsize=8, loc="lower left")
    grid(a, points, table, "real table: one solid surface")
    grid(b, points, trap, "trap plane: islands of points")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="0.5") for c in ("0.45", "tab:blue", "white")]
    fig.legend(handles, ["2 cm cell with points on the plane", "hole enclosed by covered cells (under a box): counted",
                         "empty"], loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle("MIN_TABLE_FILL is a shape test: how much of the rectangle around a plane's points is filled")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    if args.output:
        fig.savefig(args.output, dpi=110)
        print(f"  saved {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
