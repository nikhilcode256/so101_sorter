"""The camera on the hand: its rotation and place in the gripper's frame (columns of CAM_R: x right, y down, z forward) and its focal length in pixels at 640 x 480."""
import json
from pathlib import Path

import numpy as np

import armfile  # noqa: E402
CAM = armfile.camera()["view"]
CAM_R, CAM_T, CAM_F = np.array(CAM["R"]), np.array(CAM["t"]), CAM["f"]
