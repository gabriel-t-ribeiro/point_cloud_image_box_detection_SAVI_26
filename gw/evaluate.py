#!/usr/bin/env python3
"""Offline ground-truth evaluation for SAVIBoxes (Trabalho 1).

Usage (from inside gw/):
    ./evaluate.py --scene scenes/level_1
    ./evaluate.py --scene scenes/level_4 --eval_segmentation
    ./evaluate.py --scene scenes/level_3_widths --show
    ./evaluate.py --scene scenes/level_1 --result results/run1/result.json
    ./evaluate.py --scene scenes/stress_test3 --gif optimization.gif     # boxes during the fit, as a GIF

Compares estimated camera poses and boxes (from result.json and optional
optimization_trace.json) against ground_truth.json, prints registration,
photometry, and 3D IoU error tables, and saves optimization_iou.png when
optimization history is present.
"""

import argparse
import json
import os
import sys

import numpy as np

import evaluation

AGGREGATE_VOXEL = 0.002

BOX_COLORS = [
    "tab:blue", "tab:orange", "tab:green", "tab:red",
    "tab:purple", "tab:brown", "tab:pink", "tab:olive",
]

# Same initial viewpoint as main.py (camera 0 frame, y points down).
VIEW = {
    "front": [-0.38918421172498591, -0.27430820117149579, -0.87936946735377364],
    "lookat": [-0.21026629438816719, 0.58156416183949011, 1.0073384614691785],
    "up": [0.30026997198607369, -0.940268749125868, 0.16041391255361312],
    "zoom": 0.7,
}


def _fit_style(stage, idx, winners, search_max_points):
    pts_suffix = f" ({search_max_points} pts)" if search_max_points else ""
    if stage.startswith("final"):
        return "tab:blue", 2.0, "-", 4, "final fit"
    if idx in winners:
        return "tab:green", 1.8, "-", 3, f"chosen split candidate{pts_suffix}"
    if "candidate " in stage:
        return "0.72", 1.0, "-", 2, f"rejected split candidates{pts_suffix}"
    return "tab:purple", 1.4, "--", 2, f"initial search fit{pts_suffix}"


def plot_iou_history(history, trues_table, search_max_points=None, save_path=None, show=False):
    """Plot mean 3D IoU across all fits and per-box 3D IoU across the final fit."""
    import matplotlib.pyplot as plt
    import optimization_plots

    if not history or not trues_table:
        return None

    fits, winners = optimization_plots.group_history_fits(history)
    if not fits:
        return None

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(9.5, 6.5))

    # Top subplot: Mean 3D IoU across all optimization fits
    labelled = set()
    for idx, (stage, frames, _, boxes_list) in enumerate(fits):
        mean_ious = [float(np.mean(evaluation.match_boxes_iou(bs, trues_table)[0])) for bs in boxes_list]
        color, lw, ls, zorder, label = _fit_style(stage, idx, winners, search_max_points)
        ax_top.plot(frames, mean_ious, marker="o", ms=2.5, lw=lw, ls=ls, color=color, zorder=zorder,
                    label=None if label in labelled else label)
        labelled.add(label)
        ax_top.axvline(frames[0], color="0.88", lw=0.8, zorder=0)

    ax_top.set_ylim(-0.02, 1.05)
    ax_top.set_xlabel("iteration (all fits, in order)")
    ax_top.set_ylabel("mean 3D IoU")
    ax_top.set_title("Mean 3D IoU across optimization")
    ax_top.grid(True, alpha=0.3)
    ax_top.legend(loc="best")

    # Bottom subplot: Per-box 3D IoU across the final fit
    final_fits = [f for f in fits if f[0].startswith("final")]
    if not final_fits:
        final_fits = [fits[-1]]

    final_frames = []
    polish_frames = []
    per_box_ious = [[] for _ in trues_table]
    for stage, frames, _, boxes_list in final_fits:
        if "all points" in stage and frames:
            polish_frames.append(frames[0])
        final_frames.extend(frames)
        for bs in boxes_list:
            ious, _ = evaluation.match_boxes_iou(bs, trues_table)
            for k, val in enumerate(ious):
                per_box_ious[k].append(val)

    for k, curve in enumerate(per_box_ious):
        ax_bot.plot(final_frames, curve, marker="o", ms=2.5, lw=1.8,
                    color=BOX_COLORS[k % len(BOX_COLORS)], label=f"Box {k + 1}")

    for idx_p, p_frame in enumerate(polish_frames):
        ax_bot.axvline(p_frame, color="0.4", ls="--", lw=1.2, zorder=1,
                       label="polish (all points)" if idx_p == 0 else None)

    ax_bot.set_ylim(-0.02, 1.05)
    ax_bot.set_xlabel("iteration (final fit)")
    ax_bot.set_ylabel("3D IoU")
    ax_bot.set_title("Per-box 3D IoU (final fit)")
    ax_bot.grid(True, alpha=0.3)
    ax_bot.legend(loc="best")

    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"  saved {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def _box_lines(T_camera0_box, length, width, height, color):
    import open3d as o3d

    T = np.array(T_camera0_box, dtype=float)
    obb = o3d.geometry.OrientedBoundingBox(T[:3, 3], T[:3, :3], [length, width, height])
    lines = o3d.geometry.LineSet.create_from_oriented_bounding_box(obb)
    lines.paint_uniform_color(color)
    return lines


def show_boxes_overlay(scene_folder, result, ground_truth, names, transforms, trace=None, clouds=None):
    """Display Open3D window comparing estimated (green) vs ground-truth (red) boxes."""
    import open3d as o3d
    import photometry
    import registration

    geometries = []
    if names and transforms and os.path.isdir(os.path.join(scene_folder, "point_clouds")):
        if clouds is None:
            cloud_names, clouds = registration.load_scene_clouds(scene_folder)
        else:
            cloud_names = names
        by_name = dict(zip(names, transforms))
        ordered_transforms = [by_name[n] for n in cloud_names if n in by_name]
        if len(ordered_transforms) == len(clouds):
            if trace and trace.get("photometry") is not None:
                ph = trace["photometry"]
                if ph.get("names") == cloud_names:
                    clouds = photometry.correct_colours(clouds, ph["s"], ph["b"])
            aggregated = registration.aggregate(clouds, ordered_transforms).voxel_down_sample(AGGREGATE_VOXEL)
            geometries.append(aggregated)

    geometries += [_box_lines(b["T_camera0_box"], b["length"], b["width"], b["height"], [0, 0.8, 0])
                   for b in result.get("boxes", [])]
    geometries += [_box_lines(b["T_camera0_box"], b["length"], b["width"], b["height"], [1, 0, 0])
                   for b in ground_truth.get("boxes", [])]
    o3d.visualization.draw_geometries(geometries, window_name="Evaluation - estimated (green) vs true (red)", **VIEW)


def _trace_frames(history):
    """(boxes_params (K, 7), stage) for every iteration of the trace, with ALL the boxes found so far.

    The fits run cluster by cluster ("cluster 2: split candidate 1/6 ..."), and each one only reports the boxes of
    its own cluster: keep the latest boxes of every cluster and draw them together. "final fit" stages fit all
    the boxes at once and replace everything.
    """
    import re
    per_cluster, frames = {}, []
    for entry in history:
        boxes = np.asarray(entry["boxes"], dtype=float).reshape(-1, 7)
        match = re.match(r"cluster (\d+)", entry["stage"])
        if match:
            per_cluster[int(match.group(1))] = boxes
            current = np.vstack([per_cluster[k] for k in sorted(per_cluster)])
        else:
            per_cluster, current = {}, boxes
        frames.append((current, re.sub(r" \(\d+ points\)", "", entry["stage"])))
    return frames


def save_optimization_gif(scene_folder, result, ground_truth, names, transforms, trace, gif_path,
                          max_frames=150, frame_ms=70, hold_ms=2500, size=(800, 600)):
    """GIF of the boxes during the optimization (green), over the point cloud, with the true boxes (red).

    Replays the history of optimization_trace.json: every accepted least_squares iteration of every fit (split
    candidates included). Rendered off-screen with Open3D (Visualizer(visible=False) + capture_screen_float_buffer),
    the stage name written with PIL, frames saved with Pillow's GIF writer.
    """
    import open3d as o3d
    from PIL import Image, ImageDraw, ImageFont

    import bounding_box
    import photometry
    import registration

    T_camera0_table = np.array(trace["T_camera0_table"], dtype=float)
    frames = _trace_frames(trace["history"])
    keep = np.unique(np.linspace(0, len(frames) - 1, min(max_frames, len(frames))).round().astype(int))

    # Points: the aggregated cloud (estimated poses, corrected colours), only around the boxes, in camera 0 frame
    cloud_names, clouds = registration.load_scene_clouds(scene_folder)
    by_name = dict(zip(names, transforms))
    ph = trace.get("photometry")
    if ph is not None and ph.get("names") == cloud_names:
        clouds = photometry.correct_colours(clouds, ph["s"], ph["b"])
    aggregated = registration.aggregate(clouds, [by_name[n] for n in cloud_names]).voxel_down_sample(0.01)
    p = np.asarray(aggregated.points) @ np.linalg.inv(T_camera0_table)[:3, :3].T + np.linalg.inv(T_camera0_table)[:3, 3]
    final = frames[-1][0]
    reach = np.abs(final[:, :2]).max(axis=0) + final[:, 4:6].max() / 2 + 0.05
    near = (np.abs(p[:, 0]) < reach[0]) & (np.abs(p[:, 1]) < reach[1]) & (p[:, 2] > 0.005) & (p[:, 2] < 0.6)
    cloud = aggregated.select_by_index(np.where(near)[0])

    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=size[0], height=size[1])
    vis.add_geometry(cloud)
    for b in ground_truth.get("boxes", []):
        vis.add_geometry(_box_lines(b["T_camera0_box"], b["length"], b["width"], b["height"], [1, 0, 0]))
    vis.get_render_option().point_size = 1.0   # sparse, small points: the box edges show through
    view = vis.get_view_control()
    view.set_front(VIEW["front"]), view.set_up(VIEW["up"])
    view.set_lookat(np.asarray(cloud.points).mean(axis=0)), view.set_zoom(0.6)

    font, small = ImageFont.load_default(size=20), ImageFont.load_default(size=15)
    images, lines = [], []
    for i in keep:
        boxes_params, stage = frames[i]
        for ls in lines:
            vis.remove_geometry(ls, reset_bounding_box=False)
        lines = [_box_lines(b["T_camera0_box"], b["length"], b["width"], b["height"], [0, 0.75, 0])
                 for b in bounding_box.boxes_to_result([bounding_box.Box(*q) for q in boxes_params], T_camera0_table)]
        for ls in lines:
            vis.add_geometry(ls, reset_bounding_box=False)
        vis.poll_events()
        vis.update_renderer()
        image = Image.fromarray((np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8))
        draw = ImageDraw.Draw(image)
        draw.text((14, 10), stage, fill=(20, 20, 20), font=font)
        legend = "green = fit, red = true" if ground_truth.get("boxes") else "green = fit"     # no ground truth on test scenes
        draw.text((14, 34), f"iteration {i + 1}/{len(frames)}    {legend}", fill=(90, 90, 90), font=small)
        images.append(image.quantize(colors=128))
    vis.destroy_window()

    durations = [frame_ms] * (len(images) - 1) + [hold_ms]
    images[0].save(gif_path, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True)
    print(f"  saved {gif_path} ({len(images)} frames of {len(frames)} iterations)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True, help="scene folder (expects ground_truth.json)")
    parser.add_argument("--result", default=None, help="result.json path (default: <scene>/result.json)")
    parser.add_argument("--trace", default=None,
                        help="optimization_trace.json path (default: <dir_of_result>/optimization_trace.json)")
    parser.add_argument("--output_dir", default=None,
                        help="directory where optimization_iou.png is saved (default: <dir_of_result>)")
    parser.add_argument("--eval_segmentation", action="store_true",
                        help="run Part 2 true-pose segmentation precision/recall evaluation")
    parser.add_argument("--show", action="store_true",
                        help="show Matplotlib IoU plot and Open3D estimated (green) vs true (red) box overlay")
    parser.add_argument("--gif", default=None,
                        help="save a GIF of the boxes during the optimization (needs optimization_trace.json)")
    args = parser.parse_args()

    ground_truth = evaluation.load_ground_truth(args.scene)
    if ground_truth is None:
        print(f"No ground_truth.json in {args.scene} (evaluation scenes only provide inputs; skipping GT evaluation).")
        sys.exit(1)

    result_path = args.result or os.path.join(args.scene, "result.json")
    if not os.path.exists(result_path):
        k_hint = len(ground_truth["boxes"]) if "boxes" in ground_truth else "<K>"
        print(f"Result file not found: {result_path}. Run `./main.py --scene {args.scene} --num_boxes {k_hint}` first.")
        sys.exit(1)

    result_dir = os.path.dirname(os.path.abspath(result_path))
    trace_path = args.trace if args.trace is not None else os.path.join(result_dir, "optimization_trace.json")
    output_dir = args.output_dir or result_dir

    with open(result_path) as f:
        result = json.load(f)

    trace = None
    if os.path.exists(trace_path):
        with open(trace_path) as f:
            trace = json.load(f)

    cameras = result.get("cameras", [])
    names = [c["image"] for c in cameras]
    transforms = [np.array(c["T_camera0_camera"], dtype=float) for c in cameras]
    if names and ground_truth.get("cameras"):
        evaluation.print_registration_errors(names, transforms, ground_truth)

    if trace and trace.get("photometry") is not None:
        ph = trace["photometry"]
        evaluation.print_photometry(ph["names"], ph["s"], ph["b"], ground_truth)

    clouds = None
    if args.eval_segmentation:
        import open3d as o3d
        import registration
        import segmentation

        o3d.utility.random.seed(0)
        cloud_names, clouds = registration.load_scene_clouds(args.scene)
        known = {c["image"] for c in ground_truth["cameras"]}          # skip clouds with no true pose
        cloud_names, clouds = zip(*[(n, c) for n, c in zip(cloud_names, clouds) if n in known])
        true_transforms = evaluation.true_camera_transforms(ground_truth, cloud_names)
        true_aggregated = registration.aggregate(clouds, true_transforms).voxel_down_sample(AGGREGATE_VOXEL)
        print("\n  Part 2 segmentation on the TRUE poses (evaluation only):")
        true_seg = segmentation.segment_objects(true_aggregated)
        evaluation.print_segmentation_errors(np.asarray(true_aggregated.points), true_seg.object_indices,
                                             ground_truth)

    if trace and trace.get("T_camera0_table") is not None:
        T_camera0_table = np.array(trace["T_camera0_table"], dtype=float)
    else:
        T_camera0_table = evaluation.fallback_table_frame(ground_truth)

    if trace and trace.get("baseline_boxes") is not None:
        evaluation.print_box_errors(trace["baseline_boxes"], ground_truth, T_camera0_table,
                                    "Bounding Box Errors")

    evaluation.print_box_errors(result.get("boxes", []), ground_truth, T_camera0_table,
                                "Optimization Errors")

    if trace and trace.get("fixed_boxes") is not None:
        evaluation.print_box_errors(trace["fixed_boxes"], ground_truth, T_camera0_table,
                                    "Separate by colour, then fit (fixed association)")
    if trace and trace.get("geo_boxes") is not None:
        evaluation.print_box_errors(trace["geo_boxes"], ground_truth, T_camera0_table,
                                    "Geometry only (no colour in the objective)")

    history = trace.get("history") if trace else None
    gt_boxes = ground_truth.get("boxes")
    if history and gt_boxes:
        trues_table = [
            evaluation.box_in_table_frame(b["T_camera0_box"], b["length"], b["width"], b["height"], T_camera0_table)
            for b in gt_boxes
        ]
        iou_path = os.path.join(output_dir, "optimization_iou.png")
        plot_iou_history(
            history,
            trues_table,
            search_max_points=trace.get("search_max_points"),
            save_path=iou_path,
            show=args.show,
        )

    if args.gif:
        if history and trace.get("T_camera0_table") is not None:
            save_optimization_gif(args.scene, result, ground_truth, names, transforms, trace, args.gif)
        else:
            print("  --gif needs optimization_trace.json with the optimization history: run main.py without --no_trace")

    if args.show:
        show_boxes_overlay(args.scene, result, ground_truth, names, transforms, trace=trace, clouds=clouds)


if __name__ == "__main__":
    main()
