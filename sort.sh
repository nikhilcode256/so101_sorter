#!/bin/bash
# REAL MOTION: sorts, one scene after another. Each start needs a person: SPACE tests the stop key, MOVE starts the motion. Words after the name go to live/robot.py
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] || { echo "First:  bash setup.sh"; exit 1; }
.venv/bin/python -u -W ignore tool.py ready || exit 1
P=".venv/bin/python -u -W ignore"; A=arms/${SO101_ARM:-$(cat arms/current)}/runs; T=$A/trials.csv; mkdir -p "$A"
[ -f "$T" ] || echo "time,run,program_says,seconds,all_three_really_in,remark" > "$T"
S=; $P tool.py sam && S=--second
# The camera on the hand stays on from the first scene to the last: it can hang when it is started and stopped (live/handcam.py)
export HANDCAM=1; .venv/bin/python -u -W ignore live/handcam.py </dev/null >"arms/handcam.txt" 2>&1 & K=$!
# The page with what the arm sees and does next: http://127.0.0.1:8740   (PAGE=0 bash sort.sh: without it)
W=; [ "${PAGE:-1}" = 0 ] || { .venv/bin/python -u -W ignore live/show.py --open </dev/null >"arms/page.txt" 2>&1 & W=$!; }
trap 'kill $K $W 2>/dev/null' EXIT
n=1
while true; do
  clear; echo "SCENE $n.  Set up the cubes and bowls as you like, then follow the lines below."; echo "SPACE or ESC stops the arm at any time."; [ -n "$W" ] && echo "What it sees and does next:  http://127.0.0.1:8740"; echo
  $P live/robot.py --live --method full --seconds 150 $S "$@" 2>&1 | tee "$A/last.txt"
  R=$(ls -t "$A" | grep -E '^[0-9]{4}_[0-9]{6}$' | head -1); say=$(grep -oE "^(SORTED|NOT FINISHED[^{]*)" "$A/last.txt" | tail -1 | tr ',' ';'); s=$(grep -oE '"seconds": [0-9.]+' "$A/last.txt" | tail -1 | grep -oE '[0-9.]+')
  echo; read -r -p "Did all three cubes really end up in their bowls? y / n (Enter = the arm never started): " really
  if [ -n "$really" ]; then read -r -p "Anything special about this scene? (Enter = nothing): " remark; echo "$(date '+%Y-%m-%d %H:%M:%S'),$R,${say:-no result},${s:-},$really,$(echo "$remark" | tr ',' ';')" >> "$T"; cp "$A/last.txt" "$A/$R/window.txt"; n=$((n+1)); fi
  echo; tail -n +2 "$T" | awk -F, '{a++; if ($5=="y") g++} END {print "Real scenes with this arm so far: " g+0 " of " a+0 " sorted completely"}'
  read -r -p "Enter = next scene, q = stop: " q; [ "$q" = q ] && break
done
