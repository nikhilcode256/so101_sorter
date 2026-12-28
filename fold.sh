#!/bin/bash
# Folds the arm. Looks only: bash fold.sh     REAL MOTION: bash fold.sh go     after a lock of the guard, by a person: bash fold.sh person
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] || { echo "First:  bash setup.sh"; exit 1; }
exec .venv/bin/python -u -W ignore tool.py fold "$@"
