#!/usr/bin/env python3
"""Level 4: how should the colour error be weighed against the geometric error? (answer in README.md)

Usage (from inside gw/):
    ./colour_weight_study.py                                # level_4, the table of the README
    ./colour_weight_study.py --sigmas 0.05 0.15 --fractions 0 0.2

The fit divides each error by its expected size (Parte 06, ex. 3): a point pays d / GEOMETRY_SIGMA for its
distance and c / COLOUR_SIGMA for its colour difference to the box. GEOMETRY_SIGMA (2 mm) comes from the sensor
(depth noise ~1.5 mm, 2 mm voxels). COLOUR_SIGMA is the one to choose: this script measures the 3D IoU of the
fit for several COLOUR_SIGMA, with a fraction of the points given the colour of ANOTHER box.

To measure only the weighting, everything else is clean: clouds aggregated with the true poses, segmentation
(and so the initial boxes, one per colour group) done BEFORE the colours are corrupted, --num_boxes known. The
corrupted points are drawn among the points of the true boxes (5 mm margin) and get the median colour of the
points of another true box. "geometry only" = no colour term at all (association "geometric").
"""

import argparse
import contextlib
import io
import time

import numpy as np
import open3d as o3d

import bounding_box
import evaluation
import optimization
import registration
import segmentation


def load(scene):
    """Points (camera0), colours, groups, initial boxes, T_camera0_table, true boxes (table frame), true label."""
    gt = evaluation.load_ground_truth(scene)
    names, clouds = registration.load_scene_clouds(scene)
    known = {c["image"] for c in gt["cameras"]}
    names, clouds = zip(*[(n, c) for n, c in zip(names, clouds) if n in known])
    aggregated = registration.aggregate(clouds, evaluation.true_camera_transforms(gt, names)).voxel_down_sample(0.002)
    with contextlib.redirect_stdout(io.StringIO()):
        seg = segmentation.segment_objects(aggregated, verbose=False)
    obj = bounding_box.object_clouds(aggregated, seg)
    points = np.vstack([np.asarray(c.points) for c in obj] + [np.asarray(aggregated.points)[seg.no_colour_indices]])
    colours = np.vstack([np.asarray(c.colors) for c in obj] + [np.asarray(aggregated.colors)[seg.no_colour_indices]])
    offsets = np.cumsum([0] + [len(c.points) for c in obj])
    groups = [np.arange(offsets[k], offsets[k + 1]) for k in range(len(obj))]
    boxes = [bounding_box.bounding_box(c, seg.T_camera0_table) for c in obj]
    T = seg.T_camera0_table
    trues = [np.array(evaluation.box_in_table_frame(b["T_camera0_box"], b["length"], b["width"], b["height"], T))
             for b in gt["boxes"]]
    label = np.full(len(points), -1)
    for k, b in enumerate(gt["boxes"]):
        inside = evaluation.points_inside_box(points, np.array(b["T_camera0_box"]), b["length"], b["width"], b["height"])
        label[inside & (label < 0)] = k
    return points, colours, groups, boxes, T, trues, label


def corrupt(colours, label, fraction, rng):
    """A copy of colours where `fraction` of the box points have the median colour of another box."""
    out = colours.copy()
    boxes = np.unique(label[label >= 0])
    median = {k: np.median(colours[label == k], axis=0) for k in boxes}
    candidates = np.where(label >= 0)[0]
    chosen = rng.choice(candidates, int(round(fraction * len(candidates))), replace=False)
    for i in chosen:
        out[i] = median[rng.choice([k for k in boxes if k != label[i]])]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", default="scenes/level_4")
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.01, 0.03, 0.05, 0.15, 0.5])
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3])
    args = parser.parse_args()

    o3d.utility.random.seed(0)
    points, colours, groups, boxes, T, trues, label = load(args.scene)
    print(f"  {args.scene}: {len(points)} points, {len(boxes)} initial boxes, {len(trues)} true boxes")
    saved = optimization.COLOUR_SIGMA
    rows = [(f"COLOUR_SIGMA = {s:g}", s) for s in args.sigmas] + [("geometry only", None)]
    table = {}
    start = time.time()
    for fraction in args.fractions:
        wrong = corrupt(colours, label, fraction, np.random.default_rng(0))
        for name, sigma in rows:
            t = time.time()
            optimization.COLOUR_SIGMA = sigma if sigma is not None else saved
            with contextlib.redirect_stdout(io.StringIO()):
                fitted = optimization.optimize_boxes(points, boxes, T, num_boxes=len(trues),
                                                     association="colour" if sigma is not None else "geometric",
                                                     point_colours=wrong, groups=groups, verbose=False)
            params = [np.array([f.x, f.y, f.z, f.yaw, f.length, f.width, f.height]) for f in fitted]
            ious, _ = evaluation.match_boxes_iou(params, trues)
            table[name, fraction] = (np.mean(ious), ious)
            print(f"  {100 * fraction:3.0f} % wrong colours | {name:22s} | mean IoU {np.mean(ious):.3f} "
                  f"({', '.join(f'{v:.3f}' for v in ious)}) | {time.time() - t:.1f} s")
    optimization.COLOUR_SIGMA = saved
    print(f"\n  ({time.time() - start:.0f} s)\n")
    print("| | " + " | ".join(f"{100 * f:.0f} % wrong colours" for f in args.fractions) + " |")
    print("|---|" + "---:|" * len(args.fractions))
    for name, _ in rows:
        print(f"| {name} | " + " | ".join(f"{table[name, f][0]:.3f}" for f in args.fractions) + " |")


if __name__ == "__main__":
    main()
