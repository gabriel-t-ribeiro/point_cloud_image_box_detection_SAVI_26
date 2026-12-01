#!/usr/bin/env python3
"""Part 2: what the segmentation returns — each set of object points in its own colour over the grey cloud.

Usage (from inside gw/):
    ./segmentation_result_plot.py --output ../docs/assets/segmentation/segmentation_result.png
    ./segmentation_result_plot.py --scenes scenes/level_2 scenes/level_4

The clouds are aggregated with OUR camera poses (registration.register_scene, as main.py, ~1.5 min per scene),
then segmented as in main.py. Two views per scene: the room around the table from above (everything that is
removed is grey) and a close view of the table. The table points are drawn darker.
"""

import argparse
import contextlib
import io

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

import registration
import segmentation

SCENES = ["scenes/level_2", "scenes/level_3_heights", "scenes/level_4"]
SET_COLOURS = ["tab:orange", "tab:blue", "tab:green", "tab:red", "tab:purple", "tab:brown", "tab:pink", "tab:olive"]


def segment(scene):
    names, clouds = registration.load_scene_clouds(scene)
    with contextlib.redirect_stdout(io.StringIO()):
        transforms = registration.register_scene(clouds, names, verbose=False)
    aggregated = registration.aggregate(clouds, transforms).voxel_down_sample(0.004)
    with contextlib.redirect_stdout(io.StringIO()):
        seg = segmentation.segment_objects(aggregated, verbose=False)
    q = segmentation.to_frame(np.asarray(aggregated.points), seg.T_camera0_table)
    return q, seg


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", nargs="+", default=SCENES)
    parser.add_argument("--output", default=None, help="save the PNG here (default: show the window)")
    args = parser.parse_args()

    fig, axes = plt.subplots(2, len(args.scenes), figsize=(5.4 * len(args.scenes), 9.6), squeeze=False,
                             gridspec_kw={"height_ratios": [1.15, 1]})
    rng = np.random.default_rng(0)
    for col, scene in enumerate(args.scenes):
        o3d.utility.random.seed(0)
        q, seg = segment(scene)
        is_obj = np.zeros(len(q), bool)
        for idx in seg.object_indices:
            is_obj[idx] = True
        is_table = np.zeros(len(q), bool)
        is_table[seg.table_indices] = True
        rest = ~is_obj & ~is_table
        half = np.asarray(seg.table_size) / 2
        for row, (ax, extent) in enumerate(((axes[0, col], 2.5), (axes[1, col], max(half) + 0.08))):
            def within(mask):
                m = mask & (np.abs(q[:, 0]) < extent) & (np.abs(q[:, 1]) < extent)
                idx = np.where(m)[0]
                return idx if len(idx) < 60000 else rng.choice(idx, 60000, replace=False)
            for mask, colour, size in ((rest, "0.8", 0.3), (is_table, "0.55", 0.3)):
                i = within(mask)
                i = i[np.argsort(q[i, 2])]                   # lower points first, so the top view shows the tops
                ax.scatter(q[i, 0], q[i, 1], s=size, c=colour, rasterized=True)
            for k, idx in enumerate(seg.object_indices):
                i = idx[np.argsort(q[idx, 2])]
                ax.scatter(q[i, 0], q[i, 1], s=1.0 if row else 0.4, c=SET_COLOURS[k % len(SET_COLOURS)],
                           rasterized=True, label=f"set {k + 1} ({len(idx)} points)" if row else None)
            ax.add_patch(plt.Rectangle(-half, *(2 * half), fill=False, ec="k", ls="--", lw=0.8))
            ax.set(xlim=(-extent, extent), ylim=(-extent, extent), aspect="equal", xlabel="x, table frame (m)",
                   ylabel="y (m)")
        axes[0, col].set_title(f"{scene.rstrip('/').split('/')[-1]}: the room from above\n"
                               f"grey = removed (light: background, dark: table)")
        axes[1, col].set_title(f"the table: {len(seg.object_indices)} set(s) of object points")
        axes[1, col].legend(fontsize=8, loc="lower left", markerscale=6)
    fig.suptitle("Part 2 output: points of each segmented object (colour) isolated from the aggregated cloud "
                 "(grey), our camera poses")
    fig.tight_layout()
    if args.output:
        fig.savefig(args.output, dpi=110)
        print(f"  saved {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
