#!/bin/bash
# The USB camera on the hand.   bash camera.sh [NAME]
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] || { echo "First:  bash setup.sh"; exit 1; }
exec .venv/bin/python -u -W ignore tool.py camera "$@"
