#!/bin/bash
# REAL MOTION, slow, about a minute, high above the table, nothing is gripped. The arm's positions in the phone's pictures give its angles.   bash calibrate.sh      bash calibrate.sh board   (also measures another camera on the hand, with a printed board)
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] || { echo "First:  bash setup.sh"; exit 1; }
.venv/bin/python -u -W ignore tool.py chosen || exit 1
cat <<'T'
Before this:
  - Cubes and bowls on the table, nothing higher than 10 cm. The phone sees the whole arm.
  - The arm is folded. Somebody is at the power plug.
T
MM=28.0; unset BOARD
if [ "$1" = board ]; then
  export BOARD=1; cat <<'T'
  - The board: docs/board.pdf printed at 100 %, flat on the table, the marked edge towards the arm, its middle 27 cm in front of the axis on which the arm turns, nothing on it.
T
  read -r -p "Side of one of its squares in mm, measured with a ruler (Enter = 28.0): " x; MM=${x:-28.0}
fi
export HANDCAM=1; .venv/bin/python -u -W ignore live/handcam.py </dev/null >"arms/handcam.txt" 2>&1 & K=$!; trap 'kill $K 2>/dev/null' EXIT
.venv/bin/python -u -W ignore live/recalibrate.py --live || exit 1
echo; echo "=== The arm's angles"; .venv/bin/python -u -W ignore live/angles.py || { echo; echo "The angles were not found, so nothing was changed."; exit 1; }
read -r -p "Use this? y / n: " a; [ "$a" = y ] || exit 1; .venv/bin/python -u -W ignore live/angles.py --use | tail -1
if [ -z "$BOARD" ]; then echo; echo "Is the camera on the hand another one, or in another holder, than on the original arm? Then also, once:  bash calibrate.sh board"; echo "Next:  bash check.sh   and then   bash sort.sh"; exit 0; fi
echo; echo "=== The camera on the hand and the table"; .venv/bin/python -u -W ignore live/board.py --mm "$MM" || { echo; echo "The camera on the hand was not measured, the old values stay."; exit 1; }
read -r -p "Use this? y / n: " a; [ "$a" = y ] && .venv/bin/python -u -W ignore live/board.py --mm "$MM" --use | tail -1
echo; echo "Next:  bash check.sh   and then   bash sort.sh"
