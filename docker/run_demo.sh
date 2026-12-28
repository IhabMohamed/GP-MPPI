#!/bin/bash
# One MPPI and one GP-MPPI (sample mode) trial of the maze mission MU1, then the check.
set -e
OUT_DIR="${OUT_DIR:-$(mktemp -d)}"
export OUT_DIR
python3 /demo/run_trials.py --missions mu1 --methods mppi sm --trials 1
python3 /demo/evaluate.py "${OUT_DIR}" --demo
