#!/usr/bin/env python3
"""Show a saved result without running the pipeline again (presentation day: scenes with no ground truth).

Usage (from inside gw/):
    ./show_result.py --scene <scene folder>                      # result in results_presentation/<scene name>/
    ./show_result.py --scene <scene folder> --result <path to result.json>
    ./show_result.py --scene <scene folder> --gif fit.gif        # also save the boxes during the optimization

Reads result.json (camera poses and boxes) and, if it is there, optimization_trace.json (table frame, colour
correction, the whole optimization). Prints the boxes, then opens an Open3D window with the aggregated cloud,
built with OUR camera poses and corrected colours, and our boxes in green. The scene folder is only needed for
its point clouds. If the scene has a ground_truth.json, the true boxes are drawn in red too.
Only loading and aggregating the clouds: ~10-20 s, no registration, no fit.
"""

import argparse
import json
import os

import numpy as np

import evaluate
import evaluation

GW = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True, help="scene folder (its point_clouds/ are used)")
    parser.add_argument("--result", default=None,
                        help="result.json (default: results_presentation/<scene name>/result.json)")
    parser.add_argument("--gif", default=None, help="also save a GIF of the boxes during the optimization")
    parser.add_argument("--no_window", action="store_true", help="do not open the 3D window (only print / GIF)")
    args = parser.parse_args()

    name = os.path.basename(args.scene.rstrip("/"))
    result_path = args.result or os.path.join(GW, "results_presentation", name, "result.json")
    with open(result_path) as f:
        result = json.load(f)
    trace_path = os.path.join(os.path.dirname(result_path), "optimization_trace.json")
    trace = None
    if os.path.exists(trace_path):
        with open(trace_path) as f:
            trace = json.load(f)
    ground_truth = evaluation.load_ground_truth(args.scene) or {"boxes": []}

    names = [c["image"] for c in result["cameras"]]
    transforms = [np.array(c["T_camera0_camera"]) for c in result["cameras"]]
    print(f"{name}: {len(result['boxes'])} boxes, {len(names)} cameras  ({result_path})")
    if trace and trace.get("T_camera0_table") is not None:
        T = np.array(trace["T_camera0_table"])
        T_table_camera0 = np.linalg.inv(T)
        print("  box |  x (mm) |  y (mm) |  z (mm) | yaw (deg) | length x width x height (mm)")
        for k, b in enumerate(result["boxes"], 1):
            p = T_table_camera0 @ np.array(b["T_camera0_box"])
            yaw = np.degrees(np.arctan2(p[1, 0], p[0, 0]))
            z = p[2, 3] - b["height"] / 2
            print(f"  {k:3d} | {1000 * p[0, 3]:7.1f} | {1000 * p[1, 3]:7.1f} | {1000 * z:7.1f} | {yaw:9.1f} | "
                  f"{1000 * b['length']:.0f} x {1000 * b['width']:.0f} x {1000 * b['height']:.0f}")
    else:
        for k, b in enumerate(result["boxes"], 1):
            print(f"  box {k}: {1000 * b['length']:.0f} x {1000 * b['width']:.0f} x {1000 * b['height']:.0f} mm")
    plots = [f for f in ("optimization_cost.png", "optimization_params.png")
             if os.path.exists(os.path.join(os.path.dirname(result_path), f))]
    if plots:
        print(f"  plots: {', '.join(os.path.join(os.path.dirname(result_path), p) for p in plots)}")

    if args.gif:
        if trace is None:
            print("  no optimization_trace.json next to result.json: no GIF")
        else:
            evaluate.save_optimization_gif(args.scene, result, ground_truth, names, transforms, trace, args.gif)
    if not args.no_window:
        evaluate.show_boxes_overlay(args.scene, result, ground_truth, names, transforms, trace)


if __name__ == "__main__":
    main()
