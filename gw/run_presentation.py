#!/usr/bin/env python3
"""Presentation day: run main.py on every scene of a folder, save the results, carry on if one fails.

Usage (from inside gw/):
    ./run_presentation.py <scenes folder> --boxes cena_1=3 cena_2=2 cena_3=4 cena_4=2 cena_5=3
    ./run_presentation.py <scenes folder> --boxes cena_1=3 ... -j 2 --timeout 480
    ./run_presentation.py <scenes folder> --boxes ... --skip_done      # run again only what has no result yet

<scenes folder>: the professor's Trabalho1/cenas_dia_apresentacao, OUTSIDE this repository (the scenes are
~200 MB and must not be committed; `git stash -u` would also hide them during the presentation).
--boxes: the number of boxes of each scene (from the professor's README); a scene not listed runs without
--num_boxes (the number is decided by the data).

For every scene <name>, results go to gw/results_presentation/<name>/: result.json, optimization_trace.json,
optimization_cost.png, optimization_params.png and log.txt (the whole output of main.py). A scene that fails or
takes longer than --timeout seconds is stopped and marked in the summary; the others go on. At the end,
gw/results_presentation/summary.md lists every scene (status, time, boxes found) and the commands to commit.
Show a result afterwards without running again: ./show_result.py --scene <scene folder> (see its --help).
"""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time

GW = os.path.dirname(os.path.abspath(__file__))


def run_scene(scene, num_boxes, out_root, timeout):
    name = os.path.basename(scene.rstrip("/"))
    out = os.path.join(out_root, name)
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, os.path.join(GW, "main.py"), "--scene", scene, "--output", os.path.join(out, "result.json"),
           "--save_plots"]
    if num_boxes is not None:
        cmd += ["--num_boxes", str(num_boxes)]
    start = time.time()
    print(f"  started  {name} ({'--num_boxes ' + str(num_boxes) if num_boxes is not None else 'number of boxes from the data'})",
          flush=True)
    with open(os.path.join(out, "log.txt"), "w") as log:
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        try:
            code = subprocess.run(cmd, cwd=GW, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
            status = "ok" if code == 0 else f"failed (exit {code})"
        except subprocess.TimeoutExpired:
            status = f"stopped after {timeout} s"
    seconds = time.time() - start
    result = os.path.join(out, "result.json")
    found = None
    if status == "ok" and os.path.exists(result):
        with open(result) as f:
            found = len(json.load(f)["boxes"])
    print(f"  finished {name}: {status}, {seconds:.0f} s" + (f", {found} boxes" if found is not None else ""), flush=True)
    return dict(name=name, num_boxes=num_boxes, status=status, seconds=seconds, found=found)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", help="folder with one sub-folder per scene (each with point_clouds/)")
    parser.add_argument("--boxes", nargs="*", default=[], metavar="SCENE=N", help="number of boxes of each scene")
    parser.add_argument("--out", default=os.path.join(GW, "results_presentation"))
    parser.add_argument("-j", "--jobs", type=int, default=2, help="scenes run at the same time (default 2)")
    parser.add_argument("--timeout", type=int, default=480, help="seconds before a scene is stopped (default 480)")
    parser.add_argument("--skip_done", action="store_true", help="skip the scenes that already have a result.json")
    args = parser.parse_args()

    boxes = {}
    for item in args.boxes:
        name, n = item.split("=")
        boxes[name] = int(n)
    scenes = sorted(os.path.join(args.scenes, d) for d in os.listdir(args.scenes)
                    if os.path.isdir(os.path.join(args.scenes, d, "point_clouds")))
    unknown = set(boxes) - {os.path.basename(s) for s in scenes}
    if unknown:
        sys.exit(f"--boxes names scenes that are not in {args.scenes}: {', '.join(sorted(unknown))}")
    if args.skip_done:
        scenes = [s for s in scenes if not os.path.exists(os.path.join(args.out, os.path.basename(s), "result.json"))]
    print(f"{len(scenes)} scene(s), {args.jobs} at a time, results in {args.out}", flush=True)

    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(lambda s: run_scene(s, boxes.get(os.path.basename(s)), args.out, args.timeout), scenes))
    total = time.time() - start

    lines = ["| scene | --num_boxes | status | time | boxes in result.json |", "|---|---:|---|---:|---:|"]
    lines += [f"| {r['name']} | {r['num_boxes'] if r['num_boxes'] is not None else '(data)'} | {r['status']} | "
              f"{r['seconds']:.0f} s | {r['found'] if r['found'] is not None else '-'} |" for r in rows]
    summary = "\n".join(lines) + f"\n\nTotal: {total:.0f} s\n"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.md"), "a") as f:
        f.write(f"\n## run of {time.strftime('%Y-%m-%d %H:%M')}\n\n" + summary)
    print("\n" + summary)
    rel = os.path.relpath(args.out, os.path.dirname(GW))
    print("Commit and push the results (not the scenes), and TAG that commit so it is easy to find at the presentation:")
    print(f"  cd {os.path.dirname(GW)}")
    print(f"  git add {rel} && git commit -m \"Presentation results\" && git push")
    print("  git tag -a apresentacao -m \"Last commit before the evaluation\" && git push origin apresentacao")
    print("  (both before the end of the half hour; at the presentation: git checkout apresentacao)")


if __name__ == "__main__":
    main()
