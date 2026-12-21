from pathlib import Path
import sys
import json
import hashlib

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent
ROOT = MODEL.parents[1]
sys.path.insert(0, str(MODEL))
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "plots/prediction/results/noise_prediction_evaluation"
SEED = 1026
SECTIONS = {"RL": "section1_rl_to_rl", "Controller": "section2_rl_to_controller"}
WALKING_MOTIONS = ("Forward", "Backward", "Lateral", "Rotation", "Mixed")
OFFSET = 118.0
FEATURES = (
    "foot_vx_pre",
    "foot_vy_pre",
    "foot_vz_pre",
    "foot_x",
    "foot_y",
    "foot_z",
    "cmd_vx",
    "cmd_vy",
    "cmd_wz",
    "body_vz_pre",
    "log_grf_impulse20",
    "is_second",
)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def motion(cmd):
    vx, vy, wz = cmd
    if max(abs(vx), abs(vy), abs(wz)) < 0.02:
        return "Stationary"
    if abs(wz) > 0.05 and np.hypot(vx, vy) > 0.05:
        return "Mixed"
    if abs(wz) >= 0.02:
        return "Rotation"
    if abs(vy) > abs(vx):
        return "Lateral"
    return "Forward" if vx >= 0 else "Backward"
