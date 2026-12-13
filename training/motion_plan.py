"""What the policy is told about the next PLAN_FRAMES of a recorded motion: where the trunk goes, and the legs.

Without it a policy sees only the target's joint angles of this moment. It can't know how fast the trunk should travel,
so it hedges: robots covered 65% of every speed in every direction, though they turned correctly, as the trunk's target
heading was visible (2026-12-13). Training (mjw_env) and the robot (lindy_deploy) both call plan(). numpy only.
"""
import numpy as np

PLAN_FRAMES = (5, 10, 20, 30)      # 0.1, 0.2, 0.4 and 0.6 s ahead
METRE_SCALE = 5.0                  # a 20 cm step counts as much as 1 rad
LEG_WORDS = ("Hip", "Knee", "Ankle", "hip", "knee", "ankle")
PLAN_SIZE = len(PLAN_FRAMES) * (2 + 1 + 12)


def plan(trunk_pos: np.ndarray, trunk_quat: np.ndarray, joint_pos: np.ndarray, joint_names: list[str]) -> np.ndarray:
    """(frames, PLAN_SIZE). trunk_quat is w x y z. Past the end, the last frame holds."""
    legs = [i for i, n in enumerate(joint_names) if any(w in n for w in LEG_WORDS)]
    if len(legs) != 12:
        raise ValueError("expected 12 leg joints, found %d" % len(legs))
    w, x, y, z = trunk_quat.T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    now, parts = np.arange(len(joint_pos)), []
    for ahead in PLAN_FRAMES:
        then = np.minimum(now + ahead, len(joint_pos) - 1)
        dx, dy = (trunk_pos[then, :2] - trunk_pos[now, :2]).T
        parts += [METRE_SCALE * np.stack([np.cos(yaw) * dx + np.sin(yaw) * dy, -np.sin(yaw) * dx + np.cos(yaw) * dy], 1),
                  np.sin(yaw[then] - yaw[now])[:, None], joint_pos[then][:, legs] - joint_pos[now][:, legs]]
    return np.concatenate(parts, axis=1).astype(np.float32)
