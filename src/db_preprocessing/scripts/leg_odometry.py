"""Body-frame planar velocity from two or more stationary stance feet."""
from itertools import combinations

import numpy as np

from .go2_kinematics import Go2Kinematics, LEGS


# LowState foot_force is a raw reading. Recorded unloaded feet on this Go2
# read roughly 8–16 units. Use the same loaded threshold across trials/models.
MIN_FORCE = 25
MAX_PAIR_DIFFERENCE_MPS = .30
MAX_FRAME_GAP_MS = 50


def estimate_leg_odometry(rows):
    """One estimate per recorded policy step. Keep rejected velocities as NaN."""
    tick = rows['ls_tick']
    t = rows['policy_t']
    loaded = np.isfinite(rows['ls_ff']) & (rows['ls_ff'] >= MIN_FORCE)
    tick_step = np.diff(tick) % (1 << 32)
    time_step = np.diff(t)
    consecutive = ((np.diff(rows['sequence']) == 1) & (tick[:-1] >= 0) & (tick[1:] >= 0)
                   & (tick_step > 0) & (tick_step <= MAX_FRAME_GAP_MS)
                   & (time_step > 0) & (time_step <= MAX_FRAME_GAP_MS / 1000))
    stance = np.zeros_like(loaded)
    stance[1:] = loaded[1:] & loaded[:-1] & consecutive[:, None]
    n_stance = stance.sum(axis=1)
    finite = (np.isfinite(rows['ls_q']).all(axis=1) & np.isfinite(rows['ls_dq']).all(axis=1)
              & np.isfinite(rows['ls_gyro']).all(axis=1))
    xy = np.full((len(rows), 2), np.nan)
    spread = np.full(len(rows), np.nan)
    model = Go2Kinematics()
    # Bound temporary Jacobian/rotation arrays even for long recordings.
    eligible = np.flatnonzero((n_stance >= 2) & finite)
    for start in range(0, len(eligible), 4096):
        idx = eligible[start:start + 4096]
        contact = stance[idx]
        velocities = np.zeros((len(idx), len(LEGS), 3))
        for i, leg in enumerate(LEGS):
            joints = slice(3 * i, 3 * i + 3)
            pos, jac = model.position_jacobian(leg, rows['ls_q'][idx, joints])
            relative = np.einsum('nij,nj->ni', jac, rows['ls_dq'][idx, joints])
            velocities[:, i] = -(relative + np.cross(rows['ls_gyro'][idx], pos))
        # Reject disagreement before averaging; opposite slip errors can cancel in the mean.
        max_diff = np.zeros(len(idx))
        for i, j in combinations(range(len(LEGS)), 2):
            diff = np.linalg.norm(velocities[:, i] - velocities[:, j], axis=1)
            max_diff = np.maximum(max_diff, np.where(contact[:, i] & contact[:, j], diff, 0.))
        spread[idx] = max_diff
        agree = max_diff <= MAX_PAIR_DIFFERENCE_MPS
        mean = np.sum(velocities[:, :, :2] * contact[:, :, None], axis=1) / n_stance[idx, None]
        xy[idx[agree]] = mean[agree]
    return dict(leg_odom_vx=xy[:, 0], leg_odom_vy=xy[:, 1], leg_odom_valid=np.isfinite(xy).all(axis=1),
                leg_odom_stance=stance, leg_odom_pair_difference_mps=spread)
