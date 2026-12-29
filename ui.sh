#!/bin/bash
# REAL MOTION, from the page: opens http://127.0.0.1:8740 with the buttons Start, Stop and Restart all. Nothing moves before Start or Restart all is pressed there.   bash ui.sh
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] || { echo "First:  bash setup.sh"; exit 1; }
.venv/bin/python -u -W ignore tool.py ready || exit 1
exec .venv/bin/python -u -W ignore live/show.py --desk --open "$@"
