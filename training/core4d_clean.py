"""Cut a retargeted CORE4D motion down to what the real T1 can safely do. Used by `core4d.py data`.

  1. resample to 50 fps and plant the feet: on the floor and not sliding (plant_feet);
  2. keep the longest stretch where the trunk leans less than MAX_TILT, stays above MIN_TRUNK and no joint is faster
     than MAX_JOINT_SPEED (a faster one is a broken mocap frame), and both upper arms point within MAX_ARM_ERROR of
     the person's (GMR sometimes gets an arm stuck). lindy_deploy.py cuts the motors at a lean of
     TILT_LIMIT, so a motion that bends down to the floor can never run on the robot;
  3. blend from Booster's standing pose into the first frame, and out of the last one back to standing;
  4. remake the footwork: standing feet flat and still, stepping feet lifted (core4d_feet.py).
"""
import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

import core4d_feet
import lindy_deploy
import mj_motion
from mj_motion import FPS, T1

MAX_TILT = lindy_deploy.TILT_LIMIT - 0.15   # rad: room for the policy to lean past the motion before the robot stops
MIN_TRUNK = 0.5                             # m, as bvh_to_t1.py
MAX_JOINT_SPEED = 10.0                      # rad/s, as rokoko_to_t1.py
MAX_ARM_ERROR = np.radians(45.0)
MAX_FEET_OFF = 0.03                         # m, between where the steps should land and where the legs can put them
MAX_STEP_SPEED = 12.0                       # rad/s, after the steps are remade (core4d_feet.py)
MIN_SECONDS = 2.0
BLEND_SECONDS = 1.0
SMOOTH_FRAMES = 3         # evens out the trunk's path where the standing foot changes
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")


class Unusable(Exception):
    """Too little of the clip is left after cleaning."""


CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)


def foot_boxes(model: mujoco.MjModel) -> list[int]:
    """The collision box of the left and of the right foot."""
    feet = [g for b in FOOT_BODIES for g in range(model.ngeom)
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and model.body(model.geom_bodyid[g]).name == b]
    if len(feet) != 2:
        raise ValueError("expected one foot box per foot, found %d" % len(feet))
    return feet


def plant_feet(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    """The motion moved as a whole, frame by frame, so its lower foot is on the floor (z = 0) and its standing foot doesn't slide.

    The standing foot is the one that moves least: CORE4D's foot heights are off by a few cm, so the lower one often isn't.

    GMR scales the person's path by a fixed factor that doesn't match the T1's legs, so the feet float and skate. The
    robot can't skate: it walked short of such a motion (2026-12-12). Only for motions without jumps."""
    data = mujoco.MjData(model)
    feet = foot_boxes(model)
    xy, low = np.empty((len(qpos), 2, 2)), np.empty((len(qpos), 2))
    for f, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        for k, g in enumerate(feet):
            xy[f, k] = data.geom_xpos[g][:2]
            low[f, k] = (data.geom_xpos[g] + (CORNERS * model.geom_size[g]) @ data.geom_xmat[g].reshape(3, 3).T)[:, 2].min()
    steps = np.diff(xy, axis=0)
    speed = gaussian_filter1d(np.linalg.norm(steps, axis=2), SMOOTH_FRAMES, axis=0, mode="nearest")
    slide = steps[np.arange(len(steps)), speed.argmin(axis=1)]
    out = qpos.copy()
    out[1:, :2] -= np.cumsum(slide, axis=0)
    out[:, :2] = gaussian_filter1d(out[:, :2], SMOOTH_FRAMES, axis=0, mode="nearest")
    out[:, 2] -= low.min(axis=1)
    return out


def lean(qpos: np.ndarray) -> np.ndarray:
    """(frames,) angle between the trunk's up axis and vertical, rad."""
    return np.arccos(np.clip(1.0 - 2.0 * (qpos[:, 4] ** 2 + qpos[:, 5] ** 2), -1.0, 1.0))


def arm_error(model: mujoco.MjModel, qpos: np.ndarray, human: np.ndarray) -> np.ndarray:
    """(frames,) the larger angle between the robot's and the person's upper arm, rad. human: (frames, 2, 3)."""
    data = mujoco.MjData(model)
    human = human / np.linalg.norm(human, axis=2, keepdims=True)
    cos = np.empty((len(qpos), 2))
    for f, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        for a, side in enumerate(("left", "right")):
            arm = data.body(side + "_elbow_pitch_link").xpos - data.body(side + "_shoulder_roll_link").xpos
            cos[f, a] = human[f, a] @ arm / np.linalg.norm(arm)
    return np.arccos(np.clip(cos, -1.0, 1.0)).max(axis=1)


def safe_frames(qpos: np.ndarray, arms_off: np.ndarray) -> np.ndarray:
    speed = np.abs(np.gradient(qpos[:, 7:], 1.0 / FPS, axis=0)).max(axis=1)
    return (lean(qpos) < MAX_TILT) & (qpos[:, 2] > MIN_TRUNK) & (speed < MAX_JOINT_SPEED) & (arms_off < MAX_ARM_ERROR)


def longest_run(ok: np.ndarray) -> tuple[int, int]:
    """[start, end) of the longest run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    if len(edges) == 0:
        return 0, 0
    starts, ends = edges[::2], edges[1::2]
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k])


def standing_at(q: np.ndarray) -> np.ndarray:
    """Booster's standing pose at q's place and heading."""
    w, x, y, z = q[3:7]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.concatenate([q[:3], [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], T1.default_joint_pos])


def blend(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Frames from pose a to pose b over BLEND_SECONDS with no speed at either end (b itself left out)."""
    s = np.linspace(0.0, 1.0, int(BLEND_SECONDS * FPS), endpoint=False)
    s = (s * s * (3 - 2 * s))[:, None]
    qb = b.copy()
    qb[3:7] *= np.sign(a[3:7] @ b[3:7])   # shortest way round
    out = (1 - s) * a + s * qb
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return out


def clean(rows: np.ndarray, upper_arms: np.ndarray, fps: float) -> tuple[np.ndarray, dict]:
    """core4d_retarget.py's output -> (50 fps qpos the robot can do, what was kept). Raises if too little is left."""
    model = mj_motion.load_model()
    qpos = mj_motion.resample(mj_motion.csv_to_qpos(rows), fps)
    lo, hi = model.jnt_range[1:].T
    qpos[:, 7:] = np.clip(qpos[:, 7:], lo, hi)
    qpos = plant_feet(model, qpos)
    nearest = np.minimum(np.round(np.arange(len(qpos)) / FPS * fps).astype(int), len(rows) - 1)
    arms_off = arm_error(model, qpos, upper_arms[nearest])
    start, end = longest_run(safe_frames(qpos, arms_off))
    info = {"clip_seconds": len(qpos) / FPS, "kept_from": start / FPS, "kept_to": end / FPS,
            "clip_max_lean": float(lean(qpos).max()), "clip_max_arm_error": float(np.degrees(arms_off.max()))}
    if end - start < MIN_SECONDS * FPS:
        raise Unusable("only %.1f s of this clip's %.1f s is usable: the trunk leans up to %.2f rad (limit %.2f) and the "
                         "arms are up to %.0f deg off the person's (limit 45). Use another clip or person."
                         % ((end - start) / FPS, len(qpos) / FPS, info["clip_max_lean"], MAX_TILT,
                            info["clip_max_arm_error"]))
    kept = qpos[start:end]
    out = np.concatenate([blend(standing_at(kept[0]), kept[0]), kept,
                          blend(standing_at(kept[-1]), kept[-1])[::-1]])
    out, feet_off = core4d_feet.walkable(model, out)
    info["feet_off"] = feet_off
    fastest = float(np.abs(np.gradient(out[:, 7:], 1.0 / FPS, axis=0)).max())
    if feet_off.max() > MAX_FEET_OFF or fastest > MAX_STEP_SPEED:
        raise Unusable("the T1's legs can't do this footwork: feet up to %.0f cm off, joints up to %.0f rad/s"
                       % (100 * feet_off.max(), fastest))
    info["path_metres"] = float(np.linalg.norm(np.diff(out[:, :2], axis=0), axis=1).sum())
    return out, info
