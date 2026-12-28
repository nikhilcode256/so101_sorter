#!/bin/bash
# Looks only, nothing moves: motors, cameras, what is where, and what the first motion would be.
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] || { echo "First:  bash setup.sh"; exit 1; }
.venv/bin/python -u -W ignore tool.py chosen || exit 1
exec .venv/bin/python -u -W ignore tool.py check
