#!/bin/bash
# The page: what the quick eye and SAM see, where every cube and bowl is, what the arm does now and next. Follows a run while it goes on and replays recorded ones.   bash show.sh
# A run recorded before the page existed is made visible with:   .venv/bin/python live/rewatch.py arms/NAME/runs/TIME
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] || { echo "First:  bash setup.sh"; exit 1; }
exec .venv/bin/python -u -W ignore live/show.py --open "$@"
