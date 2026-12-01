#!/usr/bin/env python3
"""SAVIBoxes - Trabalho 1.

Usage (from inside gw/):
    ./main.py --scene scenes/level_1 --num_boxes 1
    ./main.py --scene scenes/level_2 --num_boxes 3 --show            # open the 3D windows and plots
    ./main.py --scene scenes/level_4 --num_boxes 3 --show_optimization   # only the boxes moving in the fit + plots
    ./main.py --scene scenes/level_1 --num_boxes 1 --bbox open3d     # base method as in the assignment (Open3D OBB)
    ./main.py --scene scenes/level_4 --num_boxes 3 --no_compare      # skip the level 4 comparison fits (faster)
    ./main.py --scene scenes/level_3                                 # no --num_boxes: the number of boxes is decided by the data
    ./main.py --scene scenes/level_1 --num_boxes 1 --save_plots      # save cost and parameter plots headlessly
    ./main.py --scene scenes/level_1 --num_boxes 1 --no_trace        # skip writing optimization_trace.json

Steps:
    Part 1  registration.py   align all cameras with camera 000, aggregate the clouds
    Extra   photometry.py     gain and bias of every image vs image 000, colours corrected
    Part 2  segmentation.py   table plane, table frame, objects above the table (split by colour if needed)
    Part 3  bounding_box.py   base method: z-up bounding box per object
            optimization.py   main method: nonlinear least-squares box fitting (geometry + colour)
            evidence.py       faces (tops, walls) that the boxes do not explain: decides if there is another box
    evaluation.py compares with ground_truth.json when the scene has it.
Writes result.json (and optimization_trace.json unless --no_trace) inside the output folder.
Use ./evaluate.py --scene <scene> afterwards for ground-truth IoU and error analysis.
See the README.md at the top of the repository for the full tutorial.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import open3d as o3d
from alive_progress import alive_bar

import bounding_box
import optimization
import photometry
import registration
import segmentation
import evaluation

AGGREGATE_VOXEL = 0.002   # the aggregated cloud has ~2.4M points; 2 mm keeps the detail and is much faster


def main():
    # description=__doc__ makes --help also show the examples and steps above
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True, help="scene folder (point_clouds/, intrinsics.json, ...)")
    parser.add_argument("--num_boxes", type=int, default=None,
                        help="number of boxes in the scene (optional). If given it is trusted, and the program "
                             "warns when the data disagree with it. If not, the number is decided by the data: "
                             f"a cluster gets another box only where tops or walls are not explained, up to "
                             f"{optimization.MAX_BOXES} boxes")
    parser.add_argument("--no_photometric", action="store_true",
                        help="skip the photometric correction (gain and bias of each image vs image 000)")
    parser.add_argument("--output", default=None, help="result.json path (default: <scene>/result.json)")
    parser.add_argument("--bbox", choices=["planes", "open3d", "open3d_minimal"], default="planes",
                        help="base method shown in Part 3: planes = ours (default); open3d / open3d_minimal = "
                             "the assignment's get_oriented_bounding_box() / get_minimal_oriented_bounding_box(). "
                             "The optimization always starts from 'planes'.")
    parser.add_argument("--compare", action="store_true",
                        help="also run the two extra fits of the level 4 comparison (fixed association, geometry only) "
                             "when a cluster is split by colour; roughly doubles the time of Part 3")
    parser.add_argument("--no_trace", action="store_true",
                        help="skip writing optimization_trace.json alongside result.json")
    parser.add_argument("--save_plots", action="store_true",
                        help="save optimization_cost.png and optimization_params.png without opening GUI windows")
    parser.add_argument("--show", action="store_true", help="show the intermediate results in 3D windows")
    parser.add_argument("--show_optimization", action="store_true",
                        help="only show the boxes moving during the optimization (also on with --show)")
    args = parser.parse_args()

    o3d.utility.random.seed(0)
    output = args.output or os.path.join(args.scene, "result.json")
    out_dir = os.path.dirname(os.path.abspath(output))
    os.makedirs(out_dir, exist_ok=True)
    start = time.time()

    # -------------------------------------------------------------------------
    # Part 1 - Registration
    # -------------------------------------------------------------------------
    # Steps of the bar: load, one per camera in register_scene (chain + refinement passes),
    # photometric correction, aggregation.
    n_clouds = len(registration.scene_cloud_names(args.scene))
    steps = 1 + registration.registration_steps(n_clouds) + (0 if args.no_photometric else 1) + 1
    with part_bar("Part 1 - registration", steps) as bar:
        bar.text("loading point clouds")
        names, clouds = registration.load_scene_clouds(args.scene)
        bar()

        bar.text("RANSAC + ICP")
        transforms = registration.register_scene(clouds, names, progress=bar)

        # Extra - photometric correction: every image to the colours of image 000 (needs the poses, so
        # after the registration; before the aggregation, so Parts 2 and 3 use the corrected colours).
        # Harmless without exposure changes: it then estimates s ~ 1, b ~ 0.
        if not args.no_photometric:
            bar.text("photometric correction")
            exposure_s, exposure_b = photometry.estimate_exposure(clouds, transforms)
            clouds = photometry.correct_colours(clouds, exposure_s, exposure_b)
            bar()

        bar.text("aggregating the clouds")
        aggregated = registration.aggregate(clouds, transforms).voxel_down_sample(AGGREGATE_VOXEL)
        bar()

    if not args.no_photometric:
        print("\n  Photometric correction (each image vs image 000: c_i = s * c_000 + b)")
        print("  image |     s |      b")
        for name, s_val, b_val in zip(names, exposure_s, exposure_b):
            print(f"  {name:>5} | {s_val:5.3f} | {b_val:+6.3f}")
    print(f"  aggregated cloud: {len(aggregated.points)} points ({time.time() - start:.0f} s)")

    if args.show:
        show_registration(clouds, transforms)

    # -------------------------------------------------------------------------
    # Part 2 - Segmentation
    # -------------------------------------------------------------------------
    with part_bar("Part 2 - segmentation", 1) as bar:
        bar.text("table + objects")
        seg = segmentation.segment_objects(aggregated)
        bar()

    if not seg.object_indices:
        print(f"  WARNING: no objects found above the table (table found: {seg.table_size[0]:.2f} x "
              f"{seg.table_size[1]:.2f} m). The table plane/frame is probably wrong: run with --show to see it, "
              f"and compare with the segmentation on the true poses above.")
    elif len(seg.object_indices) > (args.num_boxes or optimization.MAX_BOXES):
        keep = args.num_boxes or optimization.MAX_BOXES
        print(f"  keeping the {keep} biggest of {len(seg.object_indices)} objects")
        seg.object_indices = seg.object_indices[:keep]
    elif args.num_boxes is not None and len(seg.object_indices) < args.num_boxes:
        print(f"  WARNING: found {len(seg.object_indices)} objects but there are {args.num_boxes} boxes "
              f"(boxes touching each other form one cluster: level 3)")

    if args.show:
        show_segmentation(aggregated, seg)

    # -------------------------------------------------------------------------
    # Part 3 - Boxes: base method (bounding box) + main method (nonlinear least squares)
    # -------------------------------------------------------------------------
    # boxes = our plane-based box: the initial estimate of the optimization, whatever --bbox is.
    # baseline = the bounding box shown as the base method (--bbox: ours, or Open3D's as in the assignment).
    # Main result: colour in the objective (level 4, approach 3). Each point goes to the box that best
    # explains its position AND its colour; with a single colour it is the same as the geometric fit.
    # The points with no clear colour (seams between boxes) are used too: geometry still places them.
    obj_clouds = bounding_box.object_clouds(aggregated, seg)
    obj_points = np.vstack([np.asarray(c.points) for c in obj_clouds]) if obj_clouds else np.empty((0, 3))
    obj_colours = np.vstack([np.asarray(c.colors) for c in obj_clouds]) if obj_clouds else np.empty((0, 3))
    all_points = np.vstack([obj_points, np.asarray(aggregated.points)[seg.no_colour_indices]])
    all_colours = np.vstack([obj_colours, np.asarray(aggregated.colors)[seg.no_colour_indices]])
    viewer = None
    if (args.show or args.show_optimization) and len(all_points) > 0:
        viewer = OptimizationViewer(all_points, all_colours, seg.T_camera0_table, plot_dir=out_dir)

    # No fixed total: the number of least_squares iterations is not known in advance, so the bar
    # counts them (one tick per accepted iteration of every fit, see make_tick).
    compare = args.compare and seg.colour_split
    fixed_boxes = geo_boxes = None
    trace_history = []
    with part_bar("Part 3 - boxes", unit=" it") as bar:
        bar.text("bounding box")
        boxes = [bounding_box.bounding_box(c, seg.T_camera0_table) for c in obj_clouds]
        if args.bbox == "planes":
            baseline = boxes
        else:
            baseline = [bounding_box.open3d_bounding_box(c, seg.T_camera0_table, minimal=args.bbox == "open3d_minimal")
                        for c in obj_clouds]
        bbox_result_boxes = bounding_box.boxes_to_result(baseline, seg.T_camera0_table)

        # groups: the points of each segmented cluster (obj_points is the clusters stacked in order, so
        # they are consecutive ranges). If fewer clusters than boxes, only the cluster that needs another
        # box is split, with its own points, instead of re-fitting every box against all the points.
        offsets = np.cumsum([0] + [len(c.points) for c in obj_clouds])
        groups = [np.arange(offsets[k], offsets[k + 1]) for k in range(len(obj_clouds))]
        opt_boxes = optimization.optimize_boxes(all_points, boxes, seg.T_camera0_table, num_boxes=args.num_boxes,
                                                association="colour", point_colours=all_colours,
                                                on_iteration=make_tick(bar, trace_history, viewer), groups=groups)
        result_boxes = bounding_box.boxes_to_result(opt_boxes, seg.T_camera0_table)

        # Level 4 comparison (only when --compare is passed and some cluster was split by colour):
        #   approach 1 = the bounding box above (one per colour group)
        #   approach 2 = separate by colour, then fit: each point stays with its colour group's box
        #   geometric  = same fit without colour (each point goes to the closest box)
        if compare:
            tick = make_tick(bar)
            bar.text("level 4 comparison")
            # the same number of boxes as the main result (found by the data if --num_boxes was not given)
            n_boxes = len(opt_boxes)
            if len(obj_clouds) == n_boxes:
                assignment = np.concatenate([np.full(len(c.points), j) for j, c in enumerate(obj_clouds)])
                fixed_boxes = optimization.optimize_boxes(obj_points, boxes, seg.T_camera0_table,
                                                          num_boxes=n_boxes, association="fixed",
                                                          assignment=assignment, on_iteration=tick)
            geo_boxes = optimization.optimize_boxes(all_points, boxes, seg.T_camera0_table,
                                                    num_boxes=n_boxes, on_iteration=tick, verbose=False)

    # The window of the viewer blocks until it is closed: after the bar, so the bar is finished.
    if viewer:
        viewer.close()
    if args.save_plots and viewer is None and trace_history:
        import matplotlib.pyplot as plt
        import optimization_plots

        fig_cost = optimization_plots.plot_cost_history(
            trace_history,
            len(all_points),
            optimization.SEARCH_MAX_POINTS,
            optimization.FINAL_MAX_POINTS,
            save_path=os.path.join(out_dir, "optimization_cost.png"),
            show=False,
        )
        fig_params = optimization_plots.plot_parameter_convergence(
            trace_history,
            save_path=os.path.join(out_dir, "optimization_params.png"),
            show=False,
        )
        if fig_cost is not None:
            plt.close(fig_cost)
        if fig_params is not None:
            plt.close(fig_params)

    # ground_truth.json is only used to PRINT errors, never to compute the result. On the presentation day it may be
    # missing, wrong or malformed: whatever happens here must not stop result.json from being written.
    try:
        gt = evaluation.load_ground_truth(args.scene)
    except Exception as error:
        print(f"\n  ground_truth.json could not be read ({error}): no errors printed")
        gt = None

    def print_errors(boxes, title):
        try:
            evaluation.print_box_errors(boxes, gt, seg.T_camera0_table, title)
        except Exception as error:
            print(f"  ground_truth.json could not be used ({type(error).__name__}: {error}): no errors printed")

    print(f"\nPart 3 - boxes (bounding box: {args.bbox})")
    for box in baseline:
        print(f"  {box}")
    if gt:
        print_errors(bbox_result_boxes, f"Bounding box errors ({args.bbox})")

    print("\nPart 3 - boxes (optimization, geometry + colour)")
    for box in opt_boxes:
        print(f"  {box}")
    if gt:
        print_errors(result_boxes, "Optimization errors (geometry + colour)")

    fixed_result_boxes = bounding_box.boxes_to_result(fixed_boxes, seg.T_camera0_table) if fixed_boxes is not None else None
    geo_result_boxes = bounding_box.boxes_to_result(geo_boxes, seg.T_camera0_table) if geo_boxes is not None else None
    if compare:
        print("\nPart 3 - level 4 comparison")
        if fixed_boxes is not None:
            print("  Separate by colour, then fit (fixed association):")
            for box in fixed_boxes:
                print(f"    {box}")
        print("  Geometry only (no colour in the objective):")
        for box in geo_boxes:
            print(f"    {box}")
    if args.show:
        show_boxes(aggregated, result_boxes)

    # -------------------------------------------------------------------------
    # result.json & optimization_trace.json
    # -------------------------------------------------------------------------
    result = {
        "cameras": [{"image": n, "T_camera0_camera": T.tolist()} for n, T in zip(names, transforms)],
        "boxes": result_boxes,
    }
    with open(output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nWrote {output} ({time.time() - start:.0f} s in total)")

    if not args.no_trace:
        trace_path = os.path.join(out_dir, "optimization_trace.json")
        trace = {
            "scene": args.scene,
            "num_boxes": args.num_boxes,
            "bbox_method": args.bbox,
            "n_points": len(all_points),
            "search_max_points": optimization.SEARCH_MAX_POINTS,
            "final_max_points": optimization.FINAL_MAX_POINTS,
            "T_camera0_table": seg.T_camera0_table.tolist(),
            "photometry": None if args.no_photometric else {
                "names": list(names),
                "s": [float(v) for v in exposure_s],
                "b": [float(v) for v in exposure_b],
            },
            "baseline_boxes": bbox_result_boxes,
            "fixed_boxes": fixed_result_boxes,
            "geo_boxes": geo_result_boxes,
            "history": trace_history,
        }
        with open(trace_path, "w") as f:
            json.dump(trace, f, indent=2)
        print(f"Wrote {trace_path}")


# -----------------------------------------------------------------------------
# Progress bars
# -----------------------------------------------------------------------------
def part_bar(title, total=None, unit=""):
    """The progress bar of one part: same look for all (spinner 'dots').

    total=None -> no known end (spinner + counter). print() output appears above the bar.
    Use as `with part_bar(...) as bar:`; bar() advances by one, bar.text("...") sets the message.
    """
    return alive_bar(total, title=title, title_length=24, spinner="dots_waves", unit=unit, enrich_print=False,
                     force_tty=sys.stdout.isatty())   # animated in a terminal; piped to a file (| tee log): no redraws, only the final line


def _history_entry(iteration, boxes_params, cost, stage):
    """Build one SHARED INTERFACE CONTRACT history entry dict."""
    is_start = stage.endswith(" (start)")
    clean_stage = stage[:-len(" (start)")] if is_start else stage
    return {
        "iteration": int(iteration),
        "stage": clean_stage,
        "is_start": bool(is_start),
        "cost": float(cost),
        "boxes": np.asarray(boxes_params, dtype=float).tolist(),
    }


def make_tick(bar, trace_history=None, viewer=None):
    """on_iteration callback of optimize_boxes: records trace, advances the bar and feeds the 3D viewer."""
    def tick(boxes_params, cost, stage):
        if trace_history is not None:
            trace_history.append(_history_entry(len(trace_history) + 1, boxes_params, cost, stage))
        bar.text(f"{stage} | cost {cost:.5f}")
        if not stage.endswith("(start)"):      # the "(start)" call is the state before the first iteration
            bar()
        if viewer is not None:
            viewer(boxes_params, cost, stage)
    return tick


# -----------------------------------------------------------------------------
# Visualization
# -----------------------------------------------------------------------------
CAMERA_COLORS = [[0.9, 0.3, 0.3], [0.3, 0.8, 0.3], [0.3, 0.4, 0.9], [0.9, 0.8, 0.2],
                 [0.8, 0.3, 0.8], [0.2, 0.8, 0.8], [0.9, 0.5, 0.1], [0.5, 0.5, 0.5]]

# Initial viewpoint of every 3D window (copied with Ctrl+C in an Open3D window, camera 0 frame).
# The camera frame has y pointing down, so "up" is ~ -y; otherwise the scene appears upside down.
VIEW = {
    "front": [-0.38918421172498591, -0.27430820117149579, -0.87936946735377364],
    "lookat": [-0.21026629438816719, 0.58156416183949011, 1.0073384614691785],
    "up": [0.30026997198607369, -0.940268749125868, 0.16041391255361312],
    "zoom": 0.7,
}


def show_registration(clouds, transforms):
    """Aggregated cloud with one colour per camera."""
    coloured = []
    for k, (cloud, T) in enumerate(zip(clouds, transforms)):
        c = registration.transformed(cloud.voxel_down_sample(0.01), T)
        c.paint_uniform_color(CAMERA_COLORS[k % len(CAMERA_COLORS)])
        coloured.append(c)
    o3d.visualization.draw_geometries(coloured, window_name="Part 1 - one colour per camera", **VIEW)


def show_segmentation(aggregated, seg):
    background = aggregated.voxel_down_sample(0.01)
    background.paint_uniform_color([0.7, 0.7, 0.7])
    objects = []
    for k, idx in enumerate(seg.object_indices):
        o = aggregated.select_by_index(idx)
        o.paint_uniform_color(CAMERA_COLORS[k % len(CAMERA_COLORS)])
        objects.append(o)
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
    frame.transform(seg.T_camera0_table)
    o3d.visualization.draw_geometries([background, frame] + objects,
                                      window_name="Part 2 - objects on the table (table frame shown)", **VIEW)


def box_lines(T_camera0_box, length, width, height, color):
    T = np.array(T_camera0_box)
    obb = o3d.geometry.OrientedBoundingBox(T[:3, 3], T[:3, :3], [length, width, height])
    lines = o3d.geometry.LineSet.create_from_oriented_bounding_box(obb)
    lines.paint_uniform_color(color)
    return lines


def show_boxes(aggregated, result_boxes):
    geometries = [aggregated]
    geometries += [box_lines(b["T_camera0_box"], b["length"], b["width"], b["height"], [0, 0.8, 0])
                   for b in result_boxes]
    o3d.visualization.draw_geometries(geometries, window_name="Part 3 - estimated boxes (green)", **VIEW)


class OptimizationViewer:
    """Part 3, item 6: the boxes moving during the optimization, over the point cloud.

    optimize_boxes() calls the viewer after every least_squares iteration (callback) with the
    boxes in the table frame. A non-blocking Open3D window (Visualizer + poll_events +
    update_renderer) is redrawn each time: green = current boxes.
    """

    def __init__(self, points, colours, T_camera0_table, pause=0.02, plot_dir=None):
        self.T_camera0_table = T_camera0_table
        self.n_points = len(points)
        self.pause = pause                     # seconds per frame, so the motion can be followed
        self.plot_dir = plot_dir               # folder where close() saves the cost and parameter plots (None = only show)
        self.history = []                      # history entry dicts for optimization_plots
        self.iterations = 0
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(window_name="Part 3 - optimization (green = current)")
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        cloud.colors = o3d.utility.Vector3dVector(colours)
        # Display only: sparser, smaller points, so the box edges (lines on the surface) show through
        self.vis.add_geometry(cloud.voxel_down_sample(0.005))
        self.vis.get_render_option().point_size = 1.0
        # Same viewing direction as the other windows (VIEW), but centred on the objects: VIEW's
        # lookat is the middle of the room, and the zoom is relative to what is in this window.
        view = self.vis.get_view_control()
        view.set_front(VIEW["front"]), view.set_up(VIEW["up"])
        view.set_lookat(np.asarray(points).mean(axis=0)), view.set_zoom(0.8)
        self.lines = []                        # one LineSet per current box

    def __call__(self, boxes_params, cost, stage):
        boxes = [bounding_box.Box(*p) for p in boxes_params]
        new = [box_lines(b["T_camera0_box"], b["length"], b["width"], b["height"], [0, 0.8, 0])
               for b in bounding_box.boxes_to_result(boxes, self.T_camera0_table)]
        if len(new) != len(self.lines):        # the split search adds boxes: replace all the LineSets
            for ls in self.lines:
                self.vis.remove_geometry(ls, reset_bounding_box=False)
            self.lines = new
            for ls in self.lines:
                self.vis.add_geometry(ls, reset_bounding_box=False)
        else:                                  # same boxes: move the existing LineSets
            for ls, n in zip(self.lines, new):
                ls.points = n.points
                self.vis.update_geometry(ls)
        self.vis.poll_events()
        self.vis.update_renderer()
        self.iterations += 1
        self.history.append(_history_entry(self.iterations, boxes_params, cost, stage))
        time.sleep(self.pause)

    def close(self):
        """Keeps the final boxes on screen until the window is closed, then plots cost and parameters."""
        print("\n  optimization finished: close the window to see the plots")
        self.vis.run()
        self.vis.destroy_window()
        import matplotlib.pyplot as plt
        import optimization_plots

        cost_path = os.path.join(self.plot_dir, "optimization_cost.png") if self.plot_dir else None
        params_path = os.path.join(self.plot_dir, "optimization_params.png") if self.plot_dir else None
        optimization_plots.plot_cost_history(
            self.history,
            self.n_points,
            optimization.SEARCH_MAX_POINTS,
            optimization.FINAL_MAX_POINTS,
            save_path=cost_path,
            show=False,
        )
        optimization_plots.plot_parameter_convergence(
            self.history,
            save_path=params_path,
            show=False,
        )
        if self.history:
            plt.show()


if __name__ == "__main__":
    main()