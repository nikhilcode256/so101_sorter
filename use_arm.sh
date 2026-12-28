#!/bin/bash
# Which arm is in use.   bash use_arm.sh [NAME]
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] || { echo "First:  bash setup.sh"; exit 1; }
exec .venv/bin/python -u -W ignore tool.py use "$@"
