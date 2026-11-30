#!/usr/bin/env python3
"""Noise sensitivity benchmark for Levels 1 & 2 (Issue #11).

Generates Level 1 and Level 2 scenes across varying sensor noise levels using
SAVI Box Simulator, runs each Part 3 method (open3d, open3d_minimal, planes,
optimization) on the same registered & segmented clouds, evaluates against
ground_truth.json, prints Markdown tables, and saves noise_sensitivity.png.
"""

import json
import os
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np

import bounding_box
import evaluation
import optimization
import registration
import segmentation

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM_DIR = os.path.join(REPO_ROOT, "SAVI_26-27", "Trabalho1", "simulator")
SIM_SCRIPT = os.path.join(SIM_DIR, "savi_box_simulator.py")
CONFIGS_DIR = os.path.join(SIM_DIR, "configs")
GW_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.join(GW_DIR, "scenes", "noise_study")

NOISE_LEVELS = [
    ("0.0x (no noise)", 0.0),
    ("0.5x", 0.5),
    ("1.0x (default)", 1.0),
    ("2.0x", 2.0),
    ("3.0x", 3.0),
]
METHODS = ["open3d", "open3d_minimal", "planes", "optimization"]
SCALING_KEYS = (
    "depth_std",
    "flying_pixels",
    "edge_dropouts",
    "color_std",
    "blur_px",
    "misalignment_px",
)


def _write_noise_config(level_name, label_slug, scale, base_noise):
    os.makedirs(STUDY_DIR, exist_ok=True)
    with open(os.path.join(CONFIGS_DIR, f"{level_name}.json")) as f:
        cfg = json.load(f)
    cfg["base"] = os.path.join(CONFIGS_DIR, "base.json")
    cfg["name"] = f"{level_name}_{label_slug}"
    if scale > 0:
        noise = dict(base_noise)
        for k in SCALING_KEYS:
            noise[k] = base_noise[k] * scale
        cfg["noise"] = noise
    cfg_path = os.path.join(STUDY_DIR, f"{cfg['name']}.json")
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    return cfg["name"], cfg_path


def _generate_scene(cfg_path, scene_dir, no_noise):
    if os.path.exists(os.path.join(scene_dir, "ground_truth.json")):
        return
    cmd = [sys.executable, SIM_SCRIPT, "--batch", cfg_path, "--output", STUDY_DIR]
    if no_noise:
        cmd.append("--no_noise")
    subprocess.run(cmd, check=True)


def _run_scene_methods(scene_dir, num_boxes):
    names, clouds = registration.load_scene_clouds(scene_dir)
    transforms = registration.register_scene(clouds, names)
    aggregated = registration.aggregate(clouds, transforms).voxel_down_sample(0.002)
    seg = segmentation.segment_objects(aggregated)
    if len(seg.object_indices) > num_boxes:
        seg.object_indices = seg.object_indices[:num_boxes]
    obj_clouds = bounding_box.object_clouds(aggregated, seg)

    planes_boxes = [bounding_box.bounding_box(c, seg.T_camera0_table) for c in obj_clouds]
    o3d_boxes = [bounding_box.open3d_bounding_box(c, seg.T_camera0_table, minimal=False) for c in obj_clouds]
    o3d_min_boxes = [bounding_box.open3d_bounding_box(c, seg.T_camera0_table, minimal=True) for c in obj_clouds]

    all_points = np.vstack([np.asarray(c.points) for c in obj_clouds])
    all_colours = np.vstack([np.asarray(c.colors) for c in obj_clouds])
    offsets = np.cumsum([0] + [len(c.points) for c in obj_clouds])
    groups = [np.arange(offsets[k], offsets[k + 1]) for k in range(len(obj_clouds))]
    opt_boxes = optimization.optimize_boxes(
        all_points,
        planes_boxes,
        seg.T_camera0_table,
        num_boxes=num_boxes,
        association="colour",
        point_colours=all_colours,
        groups=groups,
        verbose=False,
    )

    return {
        "open3d": bounding_box.boxes_to_result(o3d_boxes, seg.T_camera0_table),
        "open3d_minimal": bounding_box.boxes_to_result(o3d_min_boxes, seg.T_camera0_table),
        "planes": bounding_box.boxes_to_result(planes_boxes, seg.T_camera0_table),
        "optimization": bounding_box.boxes_to_result(opt_boxes, seg.T_camera0_table),
    }


def _evaluate(result_boxes, ground_truth):
    T_table = evaluation.fallback_table_frame(ground_truth)
    trues = [
        evaluation.box_in_table_frame(b["T_camera0_box"], b["length"], b["width"], b["height"], T_table)
        for b in ground_truth["boxes"]
    ]
    ests = [
        evaluation.box_in_table_frame(b["T_camera0_box"], b["length"], b["width"], b["height"], T_table)
        for b in result_boxes
    ]
    ious, matches = evaluation.match_boxes_iou(ests, trues)
    pos_errs, yaw_errs = [], []
    for k, j, _ in matches:
        if j is not None:
            e = evaluation.box_errors(ests[j], trues[k])
            pos_errs.append(e["position_mm"])
            yaw_errs.append(abs(e["yaw_deg"]))
    mean_iou = float(np.mean(ious)) if ious else 0.0
    mean_pos = float(np.mean(pos_errs)) if pos_errs else float("nan")
    mean_yaw = float(np.mean(yaw_errs)) if yaw_errs else float("nan")
    return mean_iou, mean_pos, mean_yaw


def main():
    with open(os.path.join(CONFIGS_DIR, "base.json")) as f:
        base_noise = json.load(f)["noise"]

    results = {}
    for level_name, num_boxes in [("level_1", 1), ("level_2", 3)]:
        results[level_name] = []
        details = []  # (title, method boxes, ground truth) for the per-box tables
        print(f"\n### {level_name.replace('_', ' ').title()} ({num_boxes} box{'es' if num_boxes > 1 else ''})\n")
        print("| Noise | Method | Mean IoU | Pos err (mm) | Yaw err (deg) |")
        print("|---|---|---:|---:|---:|")
        for label, scale in NOISE_LEVELS:
            slug = f"noise_{scale:.1f}".replace(".", "_")
            scene_name, cfg_path = _write_noise_config(level_name, slug, scale, base_noise)
            actual_name = f"{scene_name}_no_noise" if scale == 0.0 else scene_name
            scene_dir = os.path.join(STUDY_DIR, actual_name)
            _generate_scene(cfg_path, scene_dir, no_noise=(scale == 0.0))
            gt = evaluation.load_ground_truth(scene_dir)
            method_boxes = _run_scene_methods(scene_dir, num_boxes)
            row = {"label": label, "scale": scale}
            for method in METHODS:
                iou, pos, yaw = _evaluate(method_boxes[method], gt)
                row[method] = (iou, pos, yaw)
                print(f"| {label} | `{method}` | {iou:.3f} | {pos:.1f} | {yaw:.2f} |")
                details.append((f"{label} - {method}", method_boxes[method], gt))
            results[level_name].append(row)

        # Per-box errors (evaluation.print_box_errors), after the summary table
        print(f"\n#### {level_name.replace('_', ' ').title()}: per-box errors\n")
        print("```")
        for title, boxes, gt in details:
            T_table = evaluation.fallback_table_frame(gt)
            evaluation.print_box_errors(boxes, gt, T_table, title)
        print("```")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    styles = {
        "open3d": ("tab:gray", "--", "o"),
        "open3d_minimal": ("tab:orange", "-.", "s"),
        "planes": ("tab:green", "-", "^"),
        "optimization": ("tab:blue", "-", "D"),
    }
    for ax, (level_name, title) in zip(axes, [("level_1", "Level 1 (1 box)"), ("level_2", "Level 2 (3 boxes)")]):
        xs = [r["scale"] for r in results[level_name]]
        for method in METHODS:
            color, ls, marker = styles[method]
            ys = [r[method][0] for r in results[level_name]]
            ax.plot(xs, ys, color=color, linestyle=ls, marker=marker, lw=1.8, label=method)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(title)
        ax.set_xlabel("Noise multiplier (vs. base.json)")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.45)
    axes[0].set_ylabel("Mean 3D IoU")
    axes[1].legend(loc="lower left", frameon=True)
    fig.suptitle("Bounding Box vs. Optimization across Sensor Noise Levels")
    fig.tight_layout()
    plot_path = os.path.join(GW_DIR, "noise_sensitivity.png")
    fig.savefig(plot_path, dpi=150)
    print(f"\nSaved {plot_path}")


if __name__ == "__main__":
    main()
