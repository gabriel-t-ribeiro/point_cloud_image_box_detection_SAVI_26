"""Plots for nonlinear least-squares box optimization (cost and 7-DOF convergence)."""

import os
import re

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

BOX_COLORS = (
    "tab:blue",
    "tab:orange",
    "tab:green",
    "tab:red",
    "tab:purple",
    "tab:brown",
    "tab:pink",
    "tab:olive",
)
COMPONENT_STYLES = ("-", "--", ":")


def group_history_fits(history):
    """Group consecutive history entries sharing the same stage into fits.

    Returns (fits, winners), where:
      - fits is [(stage, frames, costs, boxes_list), ...]
      - winners is the set of fit indices with the lowest final cost PER POINT in each round of split
        candidates ("... candidate c/C ..."; a round starts again at candidate 1).
    """
    fits = []
    for entry in history:
        stage = entry["stage"]
        if not fits or fits[-1][0] != stage:
            fits.append((stage, [], [], []))
        _, frames, costs, boxes_list = fits[-1]
        frames.append(entry["iteration"])
        costs.append(entry["cost"])
        boxes_list.append(entry["boxes"])

    winners = set()
    rounds = []
    for idx, (stage, _, costs, _) in enumerate(fits):
        match = re.search(r"candidate (\d+)/(\d+)", stage)
        if not match:
            continue
        if match.group(1) == "1" or not rounds:
            rounds.append([])
        rounds[-1].append((costs[-1] / max(_points_in_label(stage) or 1, 1), idx))
    for entries in rounds:
        winners.add(min(entries)[1])

    return fits, winners


def _points_in_label(stage):
    """Number of points written in the stage label ("... (12000 points)"), or None."""
    match = re.search(r"\((\d+) points\)", stage)
    return int(match.group(1)) if match else None


def _stage_points(stage, n_points, search_max_points, final_max_points):
    """Number of points the fit of this stage used: from its label; for old traces, from the stage name."""
    in_label = _points_in_label(stage)
    if in_label:
        return in_label
    if "all points" in stage:
        return max(n_points, 1)
    if stage.startswith("final") and final_max_points:
        return max(min(n_points, final_max_points), 1)
    if search_max_points:                                 # search / split candidates of old traces
        return max(min(n_points, search_max_points), 1)
    return max(n_points, 1)


def _fit_style(stage, idx, winners, search_max_points=None):
    if stage.startswith("final"):
        return "tab:blue", 2.0, "-", 4, "final fit (chosen boxes, more points)"
    if idx in winners:
        return "tab:green", 1.8, "-", 3, "chosen split candidate (lowest cost)"
    if "candidate " in stage:
        return "0.72", 1.0, "-", 2, "rejected split candidates"
    return "tab:purple", 1.4, "--", 2, "fit before splitting"


def _finish_figure(fig, save_path, show):
    if save_path:
        parent = os.path.dirname(os.path.abspath(save_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"  saved {save_path}")
    if show:
        plt.show()
    return fig


def plot_cost_history(history, n_points, search_max_points, final_max_points, save_path=None, show=False):
    """Plot mean robust cost per point against iteration for every optimization fit."""
    if not history:
        return None

    fits, winners = group_history_fits(history)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labelled = set()

    previous = None                                   # (last iteration, last cost per point, points) of the previous fit
    for idx, (stage, frames, costs, _) in enumerate(fits):
        n_pts = _stage_points(stage, n_points, search_max_points, final_max_points)
        mean_costs = [c / n_pts for c in costs]
        color, lw, ls, zorder, label = _fit_style(stage, idx, winners, search_max_points)
        if "all points" in stage and previous is not None:
            # The polish continues the previous fit on all the points: join them with a dotted line, and mark the
            # switch (the small jump is real: the mean cost per point is now taken over a different set of points).
            ax.plot([previous[0], frames[0]], [previous[1], mean_costs[0]], ls=":", lw=1.5, color=color, zorder=zorder)
            switch = (previous[0] + frames[0]) / 2
            ax.axvline(switch, color="0.35", ls="--", lw=1.0, zorder=1,
                       label=f"polish: {previous[2]:,} points → all {n_pts:,}".replace(",", " "))
        previous = (frames[-1], mean_costs[-1], n_pts)
        ax.plot(
            frames,
            mean_costs,
            marker="o",
            ms=2.5,
            lw=lw,
            ls=ls,
            color=color,
            zorder=zorder,
            label=None if label in labelled else label,
        )
        labelled.add(label)
        ax.axvline(frames[0], color="0.88", lw=0.8, zorder=0)

    last_stage, last_frames, last_costs, _ = fits[-1]
    last_n_pts = _stage_points(last_stage, n_points, search_max_points, final_max_points)
    last_iter = last_frames[-1]
    last_cost = last_costs[-1] / last_n_pts

    ax.plot(
        [last_iter],
        [last_cost],
        marker="o",
        ms=8,
        color="tab:red",
        linestyle="None",
        zorder=6,
        label=f"Final: {last_cost:.2e} (Iter {last_iter})",
    )
    ax.annotate(
        f"Final Cost: {last_cost:.2e} (Iter {last_iter})\nStage: {last_stage}",
        xy=(last_iter, last_cost),
        xytext=(-18, 36),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f7f7f7", edgecolor="0.7"),
        arrowprops=dict(arrowstyle="->", color="0.25", lw=1.2),
        zorder=7,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_yscale("log")
    ax.set_xlabel("Iteration (all fits, in order)")
    ax.set_ylabel("Mean Cost per Point  (0.5 · Σ ρ(r²) / N)")
    ax.set_title("Box fitting by cost")
    ax.grid(True, which="major", linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    return _finish_figure(fig, save_path, show)


def _extract_final_trajectory(fits):
    """Flatten final-stage (frames, boxes) and polish boundary frames, or return None."""
    target_fits = [f for f in fits if f[0].startswith("final")]
    if not target_fits:
        target_fits = [fits[-1]] if fits else []
    if not target_fits:
        return None

    frames_seq = []
    boxes_seq = []
    polish_markers = []
    for stage, frames, _, boxes_list in target_fits:
        is_polish = "all points" in stage
        recorded = False
        for frame, boxes in zip(frames, boxes_list):
            if boxes is None or len(boxes) == 0:
                continue
            if is_polish and not recorded:
                polish_markers.append((len(frames_seq), frame))
                recorded = True
            frames_seq.append(frame)
            boxes_seq.append(boxes)

    if not boxes_seq:
        return None

    final_k = len(boxes_seq[-1])
    if final_k == 0:
        return None
    start_idx = len(boxes_seq)
    while start_idx > 0 and len(boxes_seq[start_idx - 1]) == final_k:
        start_idx -= 1

    frames_seq = frames_seq[start_idx:]
    boxes_seq = boxes_seq[start_idx:]
    if not boxes_seq or len(boxes_seq[0]) == 0:
        return None

    traj = np.asarray(boxes_seq, dtype=float)
    polish_frames = [frame for idx, frame in polish_markers if idx >= start_idx]
    return frames_seq, traj, polish_frames


def plot_parameter_convergence(history, save_path=None, show=False):
    """Plot ground-truth-free 7-DOF box trajectories across the final fit stage(s)."""
    if not history:
        return None

    fits, _ = group_history_fits(history)
    extracted = _extract_final_trajectory(fits)
    if extracted is None:
        return None
    frames_seq, traj, polish_frames = extracted
    num_boxes = traj.shape[1]

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 7.5), sharex=True)
    axes[0].axhline(0.0, color="0.8", lw=0.8, zorder=0)

    for b in range(num_boxes):
        color = BOX_COLORS[b % len(BOX_COLORS)]
        for ax, cols in ((axes[0], (0, 1, 2)), (axes[1], (4, 5, 6))):
            for col, ls in zip(cols, COMPONENT_STYLES):
                ax.plot(
                    frames_seq,
                    traj[:, b, col],
                    marker="o",
                    ms=2.0,
                    lw=1.4,
                    ls=ls,
                    color=color,
                )
        yaws_deg = np.degrees(np.unwrap(traj[:, b, 3]))
        axes[2].plot(frames_seq, yaws_deg, marker="o", ms=2.5, lw=1.6, color=color)

    for ax in axes:
        for pf in polish_frames:
            ax.axvline(pf, color="0.35", ls="--", lw=1.2, zorder=1)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("position (m)")
    axes[1].set_ylabel("size (m)")
    axes[2].set_ylabel("yaw (deg)")
    axes[2].set_xlabel("iteration (final fit)")

    box_handles = [
        Line2D([0], [0], color=BOX_COLORS[b % len(BOX_COLORS)], lw=2.0, label=f"Box {b + 1}")
        for b in range(num_boxes)
    ]
    if polish_frames:
        box_handles.append(
            Line2D([0], [0], color="0.35", lw=1.2, ls="--", label="polish (all points)")
        )
    style_handles = [
        Line2D([0], [0], color="0.25", lw=1.4, ls=ls, label=label)
        for ls, label in zip(COMPONENT_STYLES, ("x / L", "y / W", "z / H"))
    ]

    axes[0].legend(
        handles=box_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=True,
        fontsize="small",
        ncol=1 if len(box_handles) <= 9 else 2,
    )
    axes[1].legend(
        handles=style_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=True,
        fontsize="small",
    )

    fig.suptitle("Box parameter convergence (final fit)")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return _finish_figure(fig, save_path, show)
