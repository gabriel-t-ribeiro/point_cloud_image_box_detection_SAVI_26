#!/usr/bin/env python3
"""Extra (photometric correction): the aggregated point cloud before and after the exposure correction.

Usage (from inside gw/):
    ./photometry_cloud_plot.py --output ../docs/assets/photometry/level_4_exposure_cloud.png

Scene with --exposure_changes (each image has its own gain and bias). The clouds are aggregated with OUR camera
poses (the scene's result.json), once with the colours as the cameras recorded them and once corrected to image
000's exposure (photometry.estimate_exposure + correct_colours, as main.py does). Rendered off-screen with Open3D,
from above the table: before the correction the same surface is a patchwork of brighter and darker pieces (one per
camera), after it each surface has one colour.
"""

import argparse
import contextlib
import io
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

import evaluation
import photometry
import registration
import segmentation


def render(cloud, lookat, front, up, zoom, size=(1100, 800)):
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=size[0], height=size[1])
    vis.add_geometry(cloud)
    vis.get_render_option().point_size = 2.5
    view = vis.get_view_control()
    view.set_lookat(lookat), view.set_front(front), view.set_up(up), view.set_zoom(zoom)
    vis.poll_events()
    vis.update_renderer()
    image = np.asarray(vis.capture_screen_float_buffer(do_render=True))
    vis.destroy_window()
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", default="scenes/level_4_exposure")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    names, clouds = registration.load_scene_clouds(args.scene)
    with open(os.path.join(args.scene, "result.json")) as f:
        by = {c["image"]: np.array(c["T_camera0_camera"]) for c in json.load(f)["cameras"]}
    T = [by[n] for n in names]
    s, b = photometry.estimate_exposure(clouds, T)
    raw = registration.aggregate(clouds, T).voxel_down_sample(0.003)
    fixed = registration.aggregate(photometry.correct_colours(clouds, s, b), T).voxel_down_sample(0.003)

    o3d.utility.random.seed(0)
    with contextlib.redirect_stdout(io.StringIO()):
        seg = segmentation.segment_objects(raw.voxel_down_sample(0.006), verbose=False)
    centre, up = seg.T_camera0_table[:3, 3], seg.T_camera0_table[:3, 2]
    gt = evaluation.load_ground_truth(args.scene)
    if gt:
        up = np.array(gt["cameras"][0]["T_world_camera"])[:3, :3].T @ np.array([0, 0, 1.0])
    toward = -centre - (-centre @ up) * up
    front = toward / np.linalg.norm(toward) + 0.9 * up
    front /= np.linalg.norm(front)

    def crop(cloud):
        p = np.asarray(cloud.points) - centre
        h = p @ up
        keep = (np.linalg.norm(p - np.outer(h, up), axis=1) < 1.0) & (h > -0.05) & (h < 0.5)
        return cloud.select_by_index(np.where(keep)[0])

    images = [render(crop(c), centre, front, up, 0.42) for c in (raw, fixed)]
    fig, axes = plt.subplots(2, 2, figsize=(16, 11.5), gridspec_kw={"height_ratios": [1, 1]})
    h, w = images[0].shape[:2]
    zoom = (slice(int(0.25 * h), int(0.6 * h)), slice(int(0.27 * w), int(0.6 * w)))   # the boxes and the table around them
    for col, (image, title) in enumerate(zip(images, ("as the cameras recorded the colours (each image its own exposure)",
                                                       "after our correction to image 000's exposure"))):
        axes[0, col].imshow(image)
        axes[0, col].set_title(title, fontsize=12)
        axes[0, col].add_patch(plt.Rectangle((zoom[1].start, zoom[0].start), zoom[1].stop - zoom[1].start,
                                             zoom[0].stop - zoom[0].start, fill=False, ec="k", ls="--"))
        axes[1, col].imshow(image[zoom])
        axes[1, col].set_title("zoom (dashed rectangle above)", fontsize=10)
        for ax in axes[:, col]:
            ax.axis("off")
    gains = ", ".join(f"{n}: {si:.2f} / {bi:+.2f}" for n, si, bi in zip(names, s, b))
    fig.suptitle(f"{args.scene.rstrip('/').split('/')[-1]}: the aggregated cloud before and after the exposure correction\n"
                 f"estimated gain / bias of each image vs image 000 — {gains}", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if args.output:
        fig.savefig(args.output, dpi=110)
        print(f"  saved {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
