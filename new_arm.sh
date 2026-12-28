#!/bin/bash
# Another arm: finds its port, reads the calibration its motors carry, how it is folded, its camera. Nothing moves, nothing is written into the motors.   bash new_arm.sh NAME
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] || { echo "First:  bash setup.sh"; exit 1; }
exec .venv/bin/python -u -W ignore tool.py new "$@"
