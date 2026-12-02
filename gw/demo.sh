#!/usr/bin/env bash
# One command to see our result on stress_test3 (8 boxes: touching, stacked, one floating).
#
#   ./demo.sh          show the saved result (no computation, ~15 s): boxes printed, 3D window with our boxes (green)
#                      and the true boxes (red) over the point cloud
#   ./demo.sh run      run the whole program on the scene first (~2 min), then show it and print the errors
#   ./demo.sh run <scene folder> <number of boxes>    the same on another scene
#
# Uses the virtual environment ../.venv if it exists (README: "Install the Python packages"), else python3.
set -e
cd "$(dirname "$0")"
PY=../.venv/bin/python
[ -x "$PY" ] || PY=python3

SCENE=${2:-scenes/stress_test3}
BOXES=${3:-8}
if [ "$1" = "run" ]; then
    OUT=/tmp/savi_demo_$(basename "$SCENE")/result.json
    "$PY" main.py --scene "$SCENE" --num_boxes "$BOXES" --output "$OUT"
    [ -f "$SCENE/ground_truth.json" ] && "$PY" evaluate.py --scene "$SCENE" --result "$OUT" | grep -A20 "Optimization Errors"
    "$PY" show_result.py --scene "$SCENE" --result "$OUT"
else
    "$PY" show_result.py --scene "$SCENE" --result "$SCENE/result.json"
fi
