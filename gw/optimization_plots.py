"""Plots for nonlinear least-squares box optimization (cost and 7-DOF convergence)."""

import os
import re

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


def _accepted_fits(history):
    """The fits that made the result, in order: [(stage, entries)].

    Every fit that is not a split candidate (the first fit of each cluster, the final fit) and, in each round
    of candidates, the one that was accepted: the candidate whose last boxes are where the next fit of the
    same cluster (or the final fit) starts (its "is_start" entry; within 1 mm, as _fit_boxes clips the start
    to its bounds; if several candidates ended on the same boxes, the cheapest, as _choose). A round with no
    such candidate was rejected. "current N box(es)" fits are left out: they refit the boxes just accepted.
    """
    fits = []
    for entry in history:
        if not fits or fits[-1][0] != entry["stage"] or entry.get("is_start"):
            fits.append((entry["stage"], []))
        fits[-1][1].append(entry)

    def rows(entry):
        return np.asarray(entry["boxes"], dtype=float).reshape(-1, 7)

    def gap(cand, start):                     # largest distance of a candidate box to the closest box of `start`
        cols = [0, 1, 2, 4, 5, 6]
        return max(np.min(np.max(np.abs(start[:, cols] - r[cols]), axis=1)) for r in cand)

    keep, i = [], 0
    while i < len(fits):
        if "candidate " not in fits[i][0]:
            if "current" not in fits[i][0]:
                keep.append(i)
            i += 1
            continue
        j = i
        while j < len(fits) and "candidate " in fits[j][0]:
            j += 1
        cluster = re.match(r"cluster \d+:", fits[i][0])
        prefix = cluster.group(0) if cluster else ""
        # the next fit that starts from this cluster's boxes: its next "current" fit, or the final fit (all boxes)
        nxt = next((k for k in range(j, len(fits)) if "candidate " not in fits[k][0]
                    and (fits[k][0].startswith(prefix) or not fits[k][0].startswith("cluster"))), None)
        if nxt is not None:
            start = fits[nxt][1][0]
            tolerance = 1e-3 if start.get("is_start") else 1e-2     # old traces: no start entries
            matches = [c for c in range(i, j) if gap(rows(fits[c][1][-1]), rows(start)) < tolerance]
            if matches:                       # several candidates can end on the same boxes: the cheapest, as _choose
                keep.append(min(matches, key=lambda c: fits[c][1][-1]["cost"]))
        i = j
    keep.sort()
    return [fits[k] for k in keep]


def _box_tracks(frames):
    """(T, K, 7) trajectory of the K final boxes over T frames of (n_t, 7) boxes (NaN where a box does not exist yet).

    Identities by continuity, backwards from the final boxes: each box of frame t takes the track of the closest
    box of frame t+1 (Hungarian assignment on the centres). Before a split the parent box continues one track.
    """
    from scipy.optimize import linear_sum_assignment
    final = frames[-1]
    traj = np.full((len(frames), len(final), 7), np.nan)
    traj[-1] = final
    track_next = np.arange(len(final))
    for t in range(len(frames) - 2, -1, -1):
        cur, nxt = frames[t], frames[t + 1]
        cost = np.linalg.norm(cur[:, None, :3] - nxt[None, :, :3], axis=2)
        track_cur = np.full(len(cur), -1)
        for a, b in zip(*linear_sum_assignment(cost)):
            track_cur[a] = track_next[b]
        for a in range(len(cur)):
            if track_cur[a] >= 0:
                traj[t, track_cur[a]] = cur[a]
        track_next = track_cur
    return traj


def _short_stage(stage):
    stage = re.sub(r" \(\d+ points\)", "", stage)
    stage = re.sub(r"^cluster (\d+)/\d+: fit .*", r"c\1 fit", stage)
    stage = re.sub(r"^cluster (\d+): split candidate (\d+)/(\d+)", r"c\1 split \2/\3", stage)
    return stage.replace("final fit (polish, all points)", "polish").replace("final fit", "final")


def plot_parameter_convergence(history, save_path=None, show=False):
    """How far every box is from its final value, over the fits that made the result.

    The final fit alone is flat (it starts from boxes the cluster search already fitted), so this follows
    the accepted fits (see _accepted_fits): each cluster's first fit, the chosen split candidates (where new
    boxes appear) and the final fit. The cluster fits only report their own boxes, so every frame keeps the
    latest boxes of each cluster. No ground truth: the distance is to the final result, on a log scale.
    """
    if not history:
        return None
    frames, marks, per_cluster = [], [], {}
    for stage, entries in _accepted_fits(history):
        marks.append((len(frames), _short_stage(stage)))
        match = re.match(r"cluster (\d+)", stage)
        for entry in entries:
            boxes = np.asarray(entry["boxes"], dtype=float).reshape(-1, 7)
            if match:
                per_cluster[int(match.group(1))] = boxes
                boxes = np.vstack([per_cluster[k] for k in sorted(per_cluster)])
            else:
                per_cluster = {}
            frames.append(boxes)
    if not frames or len(frames[-1]) == 0:
        return None
    traj = _box_tracks(frames)
    final = traj[-1]
    errors = (
        (np.linalg.norm(traj[:, :, :3] - final[None, :, :3], axis=2) * 1000, "|position - final| (mm)", 1.0),
        (np.max(np.abs(traj[:, :, 4:] - final[None, :, 4:]), axis=2) * 1000, "max |L, W, H - final| (mm)", 1.0),
        (np.degrees(np.abs((traj[:, :, 3] - final[None, :, 3] + np.pi / 2) % np.pi - np.pi / 2)),
         "|yaw - final| (deg)", 0.1),                                  # yaw is defined modulo 180 deg
    )

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for ax, (values, label, linthresh) in zip(axes, errors):
        for b in range(values.shape[1]):
            ax.plot(values[:, b], marker="o", ms=1.8, lw=1.4, color=BOX_COLORS[b % len(BOX_COLORS)],
                    label=f"Box {b + 1}")
        ax.set_yscale("symlog", linthresh=linthresh)     # linear below linthresh (0 is drawn), log above
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        for x, _ in marks:
            ax.axvline(x - 0.5, color="0.75", lw=0.8, zorder=0)
    for k, (x, name) in enumerate(marks):
        axes[0].text(x, 1.02 + 0.08 * (k % 3), name, transform=axes[0].get_xaxis_transform(), fontsize=7)
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize="small",
                   ncol=1 if traj.shape[1] <= 9 else 2)
    axes[-1].set_xlabel("iteration of the accepted fits (rejected split candidates left out)")
    fig.suptitle("Box parameters: distance to the final value (accepted fits)", y=0.995)
    fig.tight_layout()
    return _finish_figure(fig, save_path, show)
