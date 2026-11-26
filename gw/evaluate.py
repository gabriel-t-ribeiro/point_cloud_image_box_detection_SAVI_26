#!/usr/bin/env python3
"""Offline ground-truth evaluation for SAVIBoxes (Trabalho 1).

Usage (from inside gw/):
    ./evaluate.py --scene scenes/level_1
    ./evaluate.py --scene scenes/level_4 --eval_segmentation
    ./evaluate.py --scene scenes/level_3_widths --show
    ./evaluate.py --scene scenes/level_1 --result results/run1/result.json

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
    if ", candidate " in stage:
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

    if args.show:
        show_boxes_overlay(args.scene, result, ground_truth, names, transforms, trace=trace, clouds=clouds)


if __name__ == "__main__":
    main()
