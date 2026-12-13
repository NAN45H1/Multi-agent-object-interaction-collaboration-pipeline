"""Make a retargeted motion's footwork something the T1 can do: each standing foot flat and still on the floor, each
stepping foot lifted clear of it. The trunk, arms and the timing of the steps stay the person's.

GMR copies the direction of the person's feet, which bend and roll. The T1's are flat boxes: with the retargeted feet
(tilted 15 deg at the median, on CORE4D) policies stepped on the spot instead of walking (2026-12-12).
"""
import mujoco
import numpy as np
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter1d, minimum_filter1d

from mj_motion import FPS

FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
STILL = 0.2             # m/s: a foot slower than this is standing
MIN_PHASE = 5           # frames (0.1 s): shorter stands and steps are noise
LIFT = 0.07             # m: how high the sole goes in the middle of a step (LAFAN1's walking on the T1: 7 to 10 cm at the ankle)
FULL_LIFT = 15          # frames (0.3 s): shorter steps go less high, so the legs needn't be faster than the motors
SMOOTH = 3.0            # frames
HIP_BODIES = ("left_hip_yaw_link", "right_hip_yaw_link")
REACH = 0.98            # of the straight leg: the trunk is lowered where a foot would be further from its hip than this
IK_STEPS, IK_DAMPING, IK_TOLERANCE = 50, 1e-4, 1e-3


def foot_poses(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    """(frames, 2, 4): each ankle's x, y, z and the foot's heading."""
    data, bodies = mujoco.MjData(model), [model.body(b).id for b in FOOT_BODIES]
    out = np.empty((len(qpos), 2, 4))
    for f, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        for k, b in enumerate(bodies):
            m = data.xmat[b].reshape(3, 3)
            out[f, k] = (*data.xpos[b], np.arctan2(m[1, 0], m[0, 0]))
    out[:, :, 3] = np.unwrap(out[:, :, 3], axis=0)
    return out


def sole_depth(model: mujoco.MjModel) -> float:
    """How far the sole is under the ankle when the foot is flat."""
    body = model.body(FOOT_BODIES[0]).id
    box = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    if len(box) != 1:
        raise ValueError("expected one foot box, found %d" % len(box))
    return float(model.geom_size[box[0]][2] - model.geom_pos[box[0]][2])


def standing_feet(feet: np.ndarray) -> np.ndarray:
    """(frames, 2) True while a foot stands. There is always one: the slower one. Both stand at the start and the end."""
    speed = np.linalg.norm(np.gradient(feet[:, :, :2], axis=0), axis=2) * FPS
    speed = gaussian_filter1d(speed, SMOOTH, axis=0, mode="nearest")
    slower = speed.argmin(axis=1)
    speed[np.arange(len(speed)), 1 - slower] -= speed[np.arange(len(speed)), slower]   # relative to the standing foot
    speed[np.arange(len(speed)), slower] = 0.0
    stands = speed < STILL
    phase = np.ones(MIN_PHASE, bool)
    for k in (0, 1):
        padded = np.pad(stands[:, k], MIN_PHASE, constant_values=True)
        stands[:, k] = binary_opening(binary_closing(padded, phase), phase)[MIN_PHASE:-MIN_PHASE]
    none = ~stands.any(axis=1)
    stands[none, slower[none]] = True
    stands[:MIN_PHASE] = stands[-MIN_PHASE:] = True
    return stands


def root_path(qpos: np.ndarray, feet: np.ndarray, stands: np.ndarray, ankle: float) -> np.ndarray:
    """The motion moved as a whole so that the standing feet don't slide and their ankles are at the flat foot's height."""
    weight = stands / stands.sum(axis=1, keepdims=True)
    slide = (np.diff(feet[:, :, :2], axis=0) * weight[:-1, :, None]).sum(axis=1)
    shift = np.zeros((len(qpos), 3))
    shift[1:, :2] = -np.cumsum(slide, axis=0)
    shift[:, 2] = ankle - (feet[:, :, 2] * weight).sum(axis=1)
    out = qpos.copy()
    out[:, :3] = gaussian_filter1d(qpos[:, :3] + shift, SMOOTH, axis=0, mode="nearest")
    return out


def phases(flags: np.ndarray) -> list[tuple[int, int, bool]]:
    cuts = [0, *(np.flatnonzero(np.diff(flags)) + 1), len(flags)]
    return [(int(a), int(b), bool(flags[a])) for a, b in zip(cuts[:-1], cuts[1:])]


def foot_targets(feet: np.ndarray, stands: np.ndarray, ankle: float) -> np.ndarray:
    """(frames, 2, 4) ankle targets: fixed while a foot stands; in a step the person's path, bent to join the two stands."""
    out = feet.copy()
    out[:, :, 2] = ankle
    for k in (0, 1):
        parts = phases(stands[:, k])
        for a, b, standing in parts:
            if standing:
                out[a:b, k, [0, 1, 3]] = feet[a:b, k][:, [0, 1, 3]].mean(axis=0)
        for a, b, standing in parts:
            if not standing:   # a stand comes before and after every step
                s = np.linspace(0, 1, b - a + 2)[1:-1, None]
                ends = [(out[f, k] - feet[f, k])[[0, 1, 3]] for f in (a - 1, b)]
                out[a:b, k, 0:2] = feet[a:b, k, 0:2] + (1 - s) * ends[0][:2] + s * ends[1][:2]
                out[a:b, k, 3] = feet[a:b, k, 3] + ((1 - s) * ends[0][2] + s * ends[1][2])[:, 0]
                out[a:b, k, 2] = ankle + LIFT * min(1.0, (b - a) / FULL_LIFT) * np.sin(np.pi * s[:, 0]) ** 2
    return out


def within_reach(model: mujoco.MjModel, qpos: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The motion with the trunk lowered, smoothly, where a leg would be too short for its foot's target."""
    data = mujoco.MjData(model)
    hips, ankles = ([model.body(b).id for b in names] for names in (HIP_BODIES, FOOT_BODIES))
    mujoco.mj_kinematics(model, data)      # qpos0: straight legs
    reach = REACH * np.linalg.norm(data.xpos[ankles[0]] - data.xpos[hips[0]])
    lower = np.zeros(len(qpos))
    for f, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        away = targets[f, :, :3] - data.xpos[hips]
        flat2 = np.minimum((away[:, :2] ** 2).sum(axis=1), reach ** 2)
        lower[f] = min(0.0, (np.sqrt(reach ** 2 - flat2) + away[:, 2]).min())
    out = qpos.copy()
    width = int(4 * SMOOTH) + 1
    out[:, 2] += gaussian_filter1d(minimum_filter1d(lower, width, mode="nearest"), SMOOTH, mode="nearest")
    return out


def solve_legs(model: mujoco.MjModel, qpos: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leg joints that put both feet flat on their targets. -> (qpos, (frames,) the worse foot's position error in m)."""
    data, bodies = mujoco.MjData(model), [model.body(b).id for b in FOOT_BODIES]
    legs = [j for j in range(1, model.njnt) if any(w in model.joint(j).name for w in ("hip", "knee", "ankle"))]
    if len(legs) != 12:
        raise ValueError("expected 12 leg joints, found %d" % len(legs))
    q_at, v_at, (lo, hi) = model.jnt_qposadr[legs], model.jnt_dofadr[legs], model.jnt_range[legs].T
    out, off = qpos.copy(), np.empty(len(qpos))
    jac, err, turn = np.zeros((12, model.nv)), np.zeros(12), np.zeros(3)
    for f in range(len(qpos)):
        data.qpos[:] = qpos[f]
        if f:
            data.qpos[q_at] = out[f - 1, q_at]
        for _ in range(IK_STEPS):
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            for k, b in enumerate(bodies):
                x, y, z, yaw = targets[f, k]
                have, want = data.xquat[b], np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
                mujoco.mju_subQuat(turn, want, have)
                err[6 * k:6 * k + 3] = np.array([x, y, z]) - data.xpos[b]
                err[6 * k + 3:6 * k + 6] = data.xmat[b].reshape(3, 3) @ turn
                mujoco.mj_jacBody(model, data, jac[6 * k:6 * k + 3], jac[6 * k + 3:6 * k + 6], b)
            if np.abs(err).max() < IK_TOLERANCE:
                break
            j = jac[:, v_at]
            step = j.T @ np.linalg.solve(j @ j.T + IK_DAMPING * np.eye(12), err)
            data.qpos[q_at] = np.clip(data.qpos[q_at] + step * min(1.0, 0.2 / np.abs(step).max()), lo, hi)
        out[f] = data.qpos
        off[f] = max(np.linalg.norm(err[:3]), np.linalg.norm(err[6:9]))
    return out, off


def walkable(model: mujoco.MjModel, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The motion with feet the T1 can stand and step on, and (frames,) how far off the feet still are, m."""
    ankle = sole_depth(model)
    feet = foot_poses(model, qpos)
    stands = standing_feet(feet)
    moved = root_path(qpos, feet, stands, ankle)
    targets = foot_targets(foot_poses(model, moved), stands, ankle)
    return solve_legs(model, within_reach(model, moved, targets), targets)
