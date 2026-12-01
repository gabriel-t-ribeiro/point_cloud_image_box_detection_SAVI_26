#!/usr/bin/env python3
"""Extra (new simulator effects): depth scale error vs depth quantization, on the same scenes (figure in README.md).

Usage (from inside gw/):
    ./sensor_effects_compare.py --scenes <folders generated with --depth_scale_std / --depth_quant_px> \\
        --baseline scenes/level_1 scenes/level_4 --output ../docs/assets/depth_scale/sensor_effects_compare.png

Every scene folder must already have the result.json of ./main.py (our registration, end to end). For each one:
  - registration error (mean over the cameras, mm) and end-to-end 3D IoU, from result.json;
  - 3D IoU of Part 2 + Part 3 alone: the clouds aggregated with the TRUE poses, then segmented and fitted
    (colour_weight_study.load + optimization.optimize_boxes, --num_boxes known);
  - the size of the effect at 1.2 m (where the table and the boxes are): (k - 1) * 1.2 m = std * 1.2 m for the
    depth scale, the step z^2 * step_px / (f B) for the quantization.
"""

import argparse
import contextlib
import io
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

import colour_weight_study
import evaluation
import optimization


def measure(scene):
    with open(os.path.join(scene, "config.json")) as f:
        config = json.load(f)
    noise, fx = config["noise"], config["intrinsics"]["fx"]
    scale, quant = noise.get("depth_scale_std", 0.0), noise.get("depth_quant_px", 0.0)
    effect = "depth scale" if scale else ("quantization" if quant else "none")
    size = 1.2 * scale * 1000 if scale else 1.44 * quant / (fx * noise.get("stereo_baseline", 0.05)) * 1000
    gt = evaluation.load_ground_truth(scene)
    with open(os.path.join(scene, "result.json")) as f:
        result = json.load(f)
    by = {c["image"]: np.array(c["T_camera0_camera"]) for c in result["cameras"]}
    names = [c["image"] for c in gt["cameras"]]
    reg = np.mean([evaluation.compute_registration_error(by[n], T)[0]
                   for n, T in zip(names, evaluation.true_camera_transforms(gt, names))])
    T_table = evaluation.fallback_table_frame(gt)
    trues = [np.array(evaluation.box_in_table_frame(b["T_camera0_box"], b["length"], b["width"], b["height"], T_table))
             for b in gt["boxes"]]
    ests = [np.array(evaluation.box_in_table_frame(b["T_camera0_box"], b["length"], b["width"], b["height"], T_table))
            for b in result["boxes"]]
    iou_e2e = np.mean(evaluation.match_boxes_iou(ests, trues)[0])
    o3d.utility.random.seed(0)
    points, colours, groups, boxes, T, trues_fit, _ = colour_weight_study.load(scene)
    with contextlib.redirect_stdout(io.StringIO()):
        fitted = optimization.optimize_boxes(points, boxes, T, num_boxes=len(trues_fit), association="colour",
                                             point_colours=colours, groups=groups, verbose=False)
    iou_true = np.mean(evaluation.match_boxes_iou(
        [np.array([f.x, f.y, f.z, f.yaw, f.length, f.width, f.height]) for f in fitted], trues_fit)[0])
    level = "level_1" if "level_1" in os.path.basename(scene.rstrip("/")) else "level_4"
    return dict(scene=os.path.basename(scene.rstrip("/")), level=level, effect=effect, size=size, reg=reg,
                iou_e2e=iou_e2e, iou_true=iou_true)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--baseline", nargs="*", default=[], help="the same scenes without the effects (size 0)")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    rows = [measure(s) for s in args.baseline + args.scenes]
    print("| scene | effect | size at 1.2 m (mm) | registration (mm) | IoU end to end | IoU with the true poses |")
    print("|---|---|---:|---:|---:|---:|")
    for r in rows:
        print(f"| `{r['scene']}` | {r['effect']} | {r['size']:.1f} | {r['reg']:.1f} | {r['iou_e2e']:.3f} | {r['iou_true']:.3f} |")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    styles = {"depth scale": ("tab:purple", "o"), "quantization": ("tab:orange", "s")}
    for effect, (colour, marker) in styles.items():
        for level, ls in (("level_1", "-"), ("level_4", "--")):
            pts = sorted([r for r in rows if r["level"] == level and r["effect"] in (effect, "none")], key=lambda r: r["size"])
            x = [r["size"] for r in pts]
            for ax, key in zip(axes, ("reg", "iou_e2e", "iou_true")):
                ax.plot(x, [r[key] for r in pts], ls=ls, marker=marker, color=colour, label=f"{effect}, {level}")
    axes[0].set(yscale="log", ylabel="registration error, mean (mm)", title="registration")
    axes[1].set(ylabel="3D IoU", ylim=(0, 1.02), title="end to end (our registration)")
    axes[2].set(ylabel="3D IoU", ylim=(0, 1.02), title="segmentation + fit only (true poses)")
    for ax in axes:
        ax.set_xlabel("size of the effect at 1.2 m (mm)\nscale: (k − 1)·1.2 m (std) · quantization: depth step")
        ax.grid(alpha=0.3)
    axes[2].legend(fontsize=8, loc="lower left")
    fig.suptitle("Two simulated sensor effects of similar size: a per-camera depth scale error vs depth quantization")
    fig.tight_layout()
    if args.output:
        fig.savefig(args.output, dpi=120)
        print(f"  saved {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
