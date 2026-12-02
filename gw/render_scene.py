#!/usr/bin/env python3
"""Screenshots of a saved result: the whole room as a point cloud, our boxes (green) and, if the scene has a
ground_truth.json, the true boxes (red). Rendered off-screen with Open3D (no window), for README.md.

Usage (from inside gw/):
    ./render_scene.py --scene <scene> --result <result.json> --output view.png [--view front|side]

The cloud is aggregated with OUR camera poses from result.json. The camera looks at the centre of the table
(optimization_trace.json next to result.json gives the table frame):
  front: from above, on the side of camera 000
  side:  along the table's x axis, level with the table top, so a tilt about x shows as a slope
"""

import argparse
import json
import os

import numpy as np
import open3d as o3d

import evaluation
import registration


def box_edges(T_camera0_box, length, width, height, colour, radius=0.0035):
    """The 12 edges of a box as thin tubes (Open3D ignores the line width of LineSets on macOS)."""
    T = np.array(T_camera0_box, dtype=float)
    h = np.array([length, width, height]) / 2
    c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
    c = c @ T[:3, :3].T + T[:3, 3]
    mesh = o3d.geometry.TriangleMesh()
    for i in range(8):
        for j in range(i + 1, 8):
            if np.sum(np.abs(np.sign(c[i] - c[j]) if False else 0)) == 0 and \
                    bin(i ^ j).count("1") == 1:                       # corners that differ in one coordinate
                a, b = c[i], c[j]
                d = b - a
                cyl = o3d.geometry.TriangleMesh.create_cylinder(radius, np.linalg.norm(d), resolution=8)
                z = np.array([0, 0, 1.0])
                v = np.cross(z, d / np.linalg.norm(d))
                angle = np.arccos(np.clip(z @ d / np.linalg.norm(d), -1, 1))
                if np.linalg.norm(v) > 1e-9:
                    cyl.rotate(o3d.geometry.get_rotation_matrix_from_axis_angle(v / np.linalg.norm(v) * angle), center=(0, 0, 0))
                cyl.translate((a + b) / 2)
                mesh += cyl
    mesh.paint_uniform_color(colour)
    mesh.compute_vertex_normals()
    return mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--view", choices=["front", "side"], default="front")
    parser.add_argument("--size", type=int, nargs=2, default=[1600, 1000])
    parser.add_argument("--zoom", type=float, default=0.18)
    args = parser.parse_args()

    with open(args.result) as f:
        result = json.load(f)
    with open(os.path.join(os.path.dirname(args.result), "optimization_trace.json")) as f:
        trace = json.load(f)
    T_table = np.array(trace["T_camera0_table"])
    by = {c["image"]: np.array(c["T_camera0_camera"]) for c in result["cameras"]}
    names, clouds = registration.load_scene_clouds(args.scene)
    cloud = registration.aggregate(clouds, [by[n] for n in names]).voxel_down_sample(0.003)

    gt = evaluation.load_ground_truth(args.scene)
    if gt and "T_world_camera" in gt["cameras"][0]:                 # the room's vertical, in camera 0's frame
        up = np.array(gt["cameras"][0]["T_world_camera"])[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    else:
        up = T_table[:3, 2]
    centre = T_table[:3, 3]
    # keep the part of the room around the table: within 1.6 m of its centre, and not higher than 0.8 m above it
    p = np.asarray(cloud.points) - centre
    height = p @ up
    near = (np.linalg.norm(p - np.outer(height, up), axis=1) < 1.6) & (height < 0.8)
    cloud = cloud.select_by_index(np.where(near)[0])
    if args.view == "front":
        toward_cam = -centre - (-centre @ up) * up                    # horizontal direction to camera 0
        front = toward_cam / np.linalg.norm(toward_cam) + 0.6 * up      # from above, on camera 0's side
    else:
        x = T_table[:3, 0] - (T_table[:3, 0] @ up) * up
        front = x / np.linalg.norm(x) + 0.05 * up
    front /= np.linalg.norm(front)

    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=args.size[0], height=args.size[1])
    vis.add_geometry(cloud)
    for b in result["boxes"]:
        vis.add_geometry(box_edges(b["T_camera0_box"], b["length"], b["width"], b["height"], [0, 0.8, 0]))
    for b in (gt or {}).get("boxes", []):
        vis.add_geometry(box_edges(b["T_camera0_box"], b["length"], b["width"], b["height"], [1, 0, 0], radius=0.0025))
    vis.get_render_option().point_size = 2.0
    vis.get_render_option().line_width = 4.0
    view = vis.get_view_control()
    view.set_lookat(centre), view.set_front(front), view.set_up(up), view.set_zoom(args.zoom)
    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image(args.output, do_render=True)
    vis.destroy_window()
    print(f"  saved {args.output}")


if __name__ == "__main__":
    main()
