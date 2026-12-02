#!/usr/bin/env python3
"""Part 1: how many ICP passes, and with which tolerance (max correspondence distance)? (README.md)

Usage (from inside gw/):
    ./icp_study.py pair --scene scenes/level_1 --source 001 --target 000 --output ../docs/assets/registration/icp_passes_pair.png
        one pair of clouds, ONE RANSAC start, then each ICP schedule from that same start: fitness, rmse, error vs
        the true pose, time, and a picture per schedule (source in orange over target in blue), as in Parte 08 ex3
    ./icp_study.py scene --scene scenes/level_1 scenes/level_4
        the whole registration (registration.register_scene) once per schedule: error of every camera, time

A schedule is the list of tolerances of the passes, each pass starting where the previous one ended:
    1 ICP: 0.01 | 2 ICPs (ours): 0.04 then 0.01 | 3 ICPs: 0.04, 0.02, 0.01 | ... (--schedules "0.04,0.01" ...)
The coarse pass (big tolerance) can pull in a RANSAC start that is a few cm off (RANSAC works on 5 cm voxels); the
fine pass (small tolerance) ignores wrong correspondences and settles precisely.
"""

import argparse
import contextlib
import io
import time

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

import evaluation
import registration

SCHEDULES = ["0.01", "0.04,0.01", "0.04,0.02,0.01", "0.08,0.04,0.02,0.01", "0.02,0.01"]


def parse(schedule):
    return [float(t) for t in schedule.split(",")]


def label(schedule):
    t = parse(schedule)
    passes = f"{len(t)} ICP{'s' if len(t) > 1 else ''}"
    return f"{passes}: " + " → ".join(f"{100 * x:g} cm" for x in t)


def load(scene):
    gt = evaluation.load_ground_truth(scene)
    names, clouds = registration.load_scene_clouds(scene)
    known = {c["image"] for c in gt["cameras"]}
    keep = [i for i, n in enumerate(names) if n in known]
    names, clouds = [names[i] for i in keep], [clouds[i] for i in keep]
    return gt, names, clouds, evaluation.true_camera_transforms(gt, names)


def pair(args):
    gt, names, clouds, true = load(args.scene)
    i, j = names.index(args.source), names.index(args.target)
    T_true = np.linalg.inv(true[j]) @ true[i]                     # T_target_source
    feat = [registration.preprocess_for_features(clouds[k]) for k in (i, j)]
    fpfh = [registration.compute_fpfh(c) for c in feat]
    o3d.utility.random.seed(args.seed)
    T0 = registration.global_registration_open3d(feat[0], feat[1], fpfh[0], fpfh[1])
    src, tgt = registration.preprocess_for_icp(clouds[i]), registration.preprocess_for_icp(clouds[j])
    rows = [("RANSAC start (no ICP)", T0, 0.0)]
    saved = registration.ICP_THRESHOLDS
    for schedule in args.schedules:
        registration.ICP_THRESHOLDS = parse(schedule)
        t = time.time()
        T, _ = registration.refine_icp(src, tgt, T0)
        rows.append((label(schedule), T, time.time() - t))
    registration.ICP_THRESHOLDS = saved

    print(f"\n  {args.scene}: camera {args.source} onto {args.target}, one RANSAC start (seed {args.seed})")
    print("  | schedule | fitness at 1 cm | rmse (mm) | error vs true pose (mm / deg) | ICP time (s) |")
    print("  |---|---:|---:|---:|---:|")
    for name, T, seconds in rows:
        ev = o3d.pipelines.registration.evaluate_registration(src, tgt, 0.01, T)
        t_err, r_err = evaluation.compute_registration_error(T, T_true)
        print(f"  | {name} | {ev.fitness:.3f} | {1000 * ev.inlier_rmse:.1f} | {t_err:.1f} / {r_err:.2f} | {seconds:.2f} |")

    if args.output:
        # side view: both clouds in the world (table) frame of the ground truth, a 2 cm slice through the first box
        Tw = np.array(gt["cameras"][0]["T_world_camera"]) @ true[j]       # T_world_target
        box = np.array(gt["boxes"][0]["T_world_box"])
        p_t = np.asarray(tgt.points) @ Tw[:3, :3].T + Tw[:3, 3]
        def slice_(p):
            return p[(np.abs(p[:, 1] - box[1, 3]) < 0.01) & (np.abs(p[:, 0] - box[0, 3]) < 0.35) & (p[:, 2] > -0.05) & (p[:, 2] < 0.3)]
        t_sl = slice_(p_t)
        wall = t_sl[(t_sl[:, 2] > 0.03) & (t_sl[:, 2] < 0.12)]
        x_wall = np.median(wall[:, 0]) if len(wall) else box[0, 3]
        per_row = 3                                  # variants per row: each gets its slice (top) and wall zoom (below)
        n_rows = -(-len(rows) // per_row)
        fig, axes = plt.subplots(2 * n_rows, per_row, figsize=(5.6 * per_row, 6.6 * n_rows), squeeze=False,
                                 gridspec_kw={"height_ratios": [1, 1.7] * n_rows})
        for k, (name, T, _) in enumerate(rows):
            Ts = Tw @ T
            s_sl = slice_(np.asarray(src.points) @ Ts[:3, :3].T + Ts[:3, 3])
            t_err, r_err = evaluation.compute_registration_error(T, T_true)
            ax, zoom = axes[2 * (k // per_row), k % per_row], axes[2 * (k // per_row) + 1, k % per_row]
            for p, colour in ((t_sl, "tab:blue"), (s_sl, "tab:orange")):
                ax.scatter(p[:, 0], p[:, 2], s=3, c=colour, alpha=0.6, rasterized=True)
                zoom.scatter((p[:, 0] - x_wall) * 1000, p[:, 2] * 1000, s=9, c=colour, alpha=0.6, rasterized=True)
            ax.axvspan(x_wall - 0.02, x_wall + 0.02, color="0.85", zorder=0)
            ax.set(title=f"{name}\nerror {t_err:.1f} mm / {r_err:.2f}°", xlabel="x, table frame (m)", ylabel="height (m)",
                   aspect="equal")
            ax.title.set_fontsize(11)
            zoom.set(xlim=(-20, 20), ylim=(-10, 170), xlabel="mm, across the box wall (grey band above)",
                     ylabel="height (mm)", title="zoom on the wall")
            zoom.grid(alpha=0.3)
        for k in range(len(rows), n_rows * per_row):          # empty cells of the last row
            axes[2 * (k // per_row), k % per_row].axis("off")
            axes[2 * (k // per_row) + 1, k % per_row].axis("off")
        handles = [plt.Line2D([], [], marker="o", ls="", color="tab:blue", label=f"camera {args.target} (target)"),
                   plt.Line2D([], [], marker="o", ls="", color="tab:orange", label=f"camera {args.source}, aligned")]
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
        fig.suptitle(f"{args.scene.rstrip('/').split('/')[-1]}: camera {args.source} aligned onto {args.target} from the "
                     "same RANSAC start — 2 cm side slice through a box")
        fig.tight_layout(rect=(0, 0.03, 1, 0.98))
        fig.savefig(args.output, dpi=110)
        print(f"  saved {args.output}")


def scene(args):
    saved = registration.ICP_THRESHOLDS
    print("| scene | schedule | mean error (mm) | worst camera (mm) | time (s) |")
    print("|---|---|---:|---:|---:|")
    for path in args.scene:
        gt, names, clouds, true = load(path)
        for schedule in args.schedules:
            registration.ICP_THRESHOLDS = parse(schedule)
            o3d.utility.random.seed(args.seed)
            t = time.time()
            with contextlib.redirect_stdout(io.StringIO()):
                T = registration.register_scene(clouds, names, verbose=False)
            seconds = time.time() - t
            e = np.array([evaluation.compute_registration_error(a, b)[0] for a, b in zip(T, true)])
            print(f"| `{path.rstrip('/').split('/')[-1]}` | {label(schedule)} | {e.mean():.1f} | {e.max():.1f} | {seconds:.0f} |",
                  flush=True)
    registration.ICP_THRESHOLDS = saved


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pair")
    p.add_argument("--scene", required=True)
    p.add_argument("--source", default="001")
    p.add_argument("--target", default="000")
    p.add_argument("--output", default=None)
    p = sub.add_parser("scene")
    p.add_argument("--scene", nargs="+", required=True)
    for p in sub.choices.values():
        p.add_argument("--schedules", nargs="+", default=SCHEDULES)
        p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    {"pair": pair, "scene": scene}[args.command](args)


if __name__ == "__main__":
    main()
