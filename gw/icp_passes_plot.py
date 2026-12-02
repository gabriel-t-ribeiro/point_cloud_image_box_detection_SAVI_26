#!/usr/bin/env python3
"""Figure of the ICP passes study (README.md, Part 1): error per scene and time vs number of passes.

Usage (from inside gw/):
    ./icp_passes_plot.py --output ../docs/assets/registration/icp_passes_summary.png

The numbers are the ones measured with icp_study.py on 2 Dec 2026 (one run each), written here so the figure does
not need ~45 min of registrations again:
    ./icp_study.py scene --scene <11 scenes> --schedules "0.04,0.01" "0.04,0.02,0.01" "0.02,0.01"   (error per scene)
    ./icp_study.py scene --scene scenes/level_4 scenes/stress_test3 \\
        --schedules "0.04,0.01" "0.04,0.02,0.01" "0.08,0.04,0.02,0.01"                         (time, one at a time)
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

# mean camera error (mm) of the whole registration, per scene
SCENES = ["level_1", "level_2", "level_3_heights", "level_3_rotated", "level_3_widths", "level_3_stacked",
          "level_4", "level_4_exposure", "stress_test", "stress_test2", "stress_test3"]
ERROR = {
    "2 ICPs: 4 → 1 cm (ours)": [2.9, 3.0, 2.1, 2.4, 2.7, 3.9, 4.1, 4.5, 2.6, 2.8, 3.4],
    "3 ICPs: 4 → 2 → 1 cm": [2.4, 0.9, 3.3, 1.8, 1.9, 2.3, 3.0, 2.9, 2.3, 2.5, 1.7],
    "2 ICPs: 2 → 1 cm": [2.0, 1.1, 2.5, 2.6, 17.1, 2.2, 3.3, 3.2, 54.1, 2.5, 1.8],
    "4 ICPs: 8 → 4 → 2 → 1 cm (2 scenes)": [np.nan] * 6 + [2.9, np.nan, np.nan, np.nan, 1.6],
}
# one registration at a time: (passes, seconds, mean error mm) per scene
TIMING = {
    "level_4": [(2, 80, 4.2), (3, 103, 3.7), (4, 126, 2.9)],
    "stress_test3": [(2, 67, 3.1), (3, 90, 1.8), (4, 111, 1.6)],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    fig, (bars, timing) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [2.1, 1]})
    x = np.arange(len(SCENES))
    colours = ["tab:gray", "tab:green", "tab:orange", "tab:purple"]
    w = 0.21
    for k, ((name, err), colour) in enumerate(zip(ERROR.items(), colours)):
        mean = f"mean {np.mean(err):.1f} mm" if not np.isnan(err).any() else "only level_4, stress_test3"
        bars.bar(x + (k - 1.5) * w, err, w, color=colour, label=f"{name} ({mean})")
    bars.set(yscale="log", ylabel="mean camera error (mm, log scale)", xticks=x,
             title="whole registration, 11 scenes: 3 passes never failed; 2 → 1 cm failed twice; 4 passes tried on 2")
    bars.set_xticklabels(SCENES, rotation=35, ha="right")
    bars.axhline(10, color="tab:red", ls=":", lw=1)
    bars.text(len(SCENES) - 0.5, 11, "10 mm", color="tab:red", fontsize=8, ha="right")
    bars.grid(alpha=0.3, axis="y")
    bars.legend(fontsize=8, loc="upper left")

    err_ax = timing.twinx()
    for scene, marker in (("level_4", "o"), ("stress_test3", "s")):
        passes, seconds, error = zip(*TIMING[scene])
        timing.plot(passes, seconds, marker=marker, color="tab:blue", label=f"time, {scene}")
        err_ax.plot(passes, error, marker=marker, ls="--", color="tab:green", label=f"error, {scene}")
    timing.set(xlabel="number of ICP passes (4 → 1, 4 → 2 → 1, 8 → 4 → 2 → 1 cm)", ylabel="registration time (s)",
               xticks=[2, 3, 4], title="one registration at a time:\n+~23 s per pass, a bit more accurate", ylim=(0, 140))
    err_ax.set(ylabel="mean camera error (mm)", ylim=(0, 5))
    timing.grid(alpha=0.3)
    lines = timing.get_legend_handles_labels(), err_ax.get_legend_handles_labels()
    timing.legend(lines[0][0] + lines[1][0], lines[0][1] + lines[1][1], fontsize=8, loc="lower left")
    fig.suptitle("How many ICP passes? (Part 1, icp_study.py)")
    fig.tight_layout()
    if args.output:
        fig.savefig(args.output, dpi=120)
        print(f"  saved {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
