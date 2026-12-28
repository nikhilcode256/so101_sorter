#!/bin/bash
# The arm's USB port.   bash port.sh [NAME or auto]
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] || { echo "First:  bash setup.sh"; exit 1; }
exec .venv/bin/python -u -W ignore tool.py port "$@"
