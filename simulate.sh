#!/bin/bash
# The whole program with a simulated arm, table and cameras. No hardware is needed.   bash simulate.sh [SCENE NUMBER]
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] || { echo "First:  bash setup.sh"; exit 1; }
mkdir -p "simulated/${1:-5}"; exec env OMP_NUM_THREADS=1 .venv/bin/python -u -W ignore live/test_robot.py --home --plain --runs live --method full --seconds 150 --seed "${1:-5}" --out "simulated/${1:-5}"
