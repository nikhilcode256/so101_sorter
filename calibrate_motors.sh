#!/bin/bash
# WRITES INTO THE MOTORS: LeRobot's own calibration, for an arm that was never calibrated or not from end to end. Other programs of this arm need the new file afterwards.
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] || { echo "First:  bash setup.sh"; exit 1; }
echo "This replaces the calibration in the motors. Recordings and policies made with the old one do not fit any more."
echo "In the first step hold the arm as in docs/middle.png (above all the turn of the hand), then move every joint from one end to the other, the gripper from quite closed to wide open."
read -r -p "Type CALIBRATE to go on: " a; [ "$a" = CALIBRATE ] || exit 1
open docs/middle.png; PORT=$(ls /dev/tty.usbmodem* /dev/tty.wchusbserial* 2>/dev/null); [ "$(echo "$PORT" | wc -l)" -eq 1 ] && [ -n "$PORT" ] || { echo "Connect exactly one arm. Seen: ${PORT:-none}"; exit 1; }
mkdir -p arms/.motors; exec .venv/bin/lerobot-calibrate --robot.type=so101_follower --robot.port="$PORT" --robot.id="calibrated_$(date +%m%d_%H%M%S)" --robot.calibration_dir="$PWD/arms/.motors"
