"""Two T1 motions + one box trajectory -> a two-robot clip folder for the Isaac Lab box task (collab_env.py).

    python training/collab/collab_motion.py A.csv B.csv box.csv --fps 30 --box-size 0.40 0.30 0.30 --out training/motions/collab/lift01

A.csv / B.csv: T1 motions (Booster's CSV: root xyz, root quaternion xyzw, 23 joints; or GMR booster_t1 .pkl), one
per robot, in one shared world frame (both retargeted from the same CORE4D take). box.csv: one row per frame,
box centre x y z and quaternion x y z w, same world frame and frame rate. All three must have the same frame count.

Writes into --out:
  a.npz, b.npz   each robot in booster_train's motion format (mj_motion.py), so booster_train's MotionLoader reads them
  object.npz     fps, pos_w, quat_w (w x y z), lin_vel_w, ang_vel_w, size (box edge lengths, m), and contact (frames, 4):
                 whether robot A's left/right ball and robot B's left/right ball should touch the box (= it is lifted)
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mj_motion  # noqa: E402
import t1_model  # noqa: E402

FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
LIFTED = 0.03   # m: the box's lowest corner above the floor -> it is being carried


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors v (..., 3) by quaternions q (..., 4, w x y z)."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)


def lowest_foot_z(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    """(frames,) the lowest point of the T1's foot collision boxes in each frame."""
    data = mujoco.MjData(model)
    feet = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
            and model.body(model.geom_bodyid[g]).name in FOOT_BODIES]
    if len(feet) != 2:
        raise ValueError("expected one foot box per foot in %s, found %d" % (t1_model.MJCF, len(feet)))
    low = np.empty(len(qpos))
    for f, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        low[f] = min((data.geom_xpos[g] + (CORNERS * model.geom_size[g]) @ data.geom_xmat[g].reshape(3, 3).T)[:, 2].min()
                     for g in feet)
    return low


def on_floor(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    """The motion moved up or down, frame by frame, so that its lower foot is on the floor. GMR scales each person's
    root height by a fixed factor, so the T1's feet float or sink without this. Box carrying has no flight phase."""
    out = qpos.copy()
    out[:, 2] -= lowest_foot_z(model, qpos)
    return out


def box_lowest_z(obj: dict) -> np.ndarray:
    """(frames,) height of the box's lowest corner."""
    half = CORNERS * obj["size"].astype(np.float64) / 2.0
    quat = np.repeat(obj["quat_w"].astype(np.float64)[:, None], 8, axis=1)
    return (obj["pos_w"][:, None, 2] + quat_apply(quat, np.broadcast_to(half, quat.shape[:2] + (3,)))[..., 2]).min(axis=1)


def object_motion(rows: np.ndarray, fps_in: float, size: np.ndarray) -> dict:
    """Box rows (frames, 7: x y z qx qy qz qw) -> object arrays at mj_motion.FPS."""
    if rows.ndim != 2 or rows.shape[1] != 7:
        raise ValueError("a box trajectory needs 7 columns (x y z qx qy qz qw), got %s" % (rows.shape,))
    qpos = mj_motion.csv_to_qpos(rows)   # same layout as a robot root: position, then quaternion reordered to w x y z
    qpos = mj_motion.resample(qpos, fps_in)
    dt = 1.0 / mj_motion.FPS
    return {
        "fps": np.array([mj_motion.FPS]),
        "pos_w": qpos[:, :3].astype(np.float32),
        "quat_w": qpos[:, 3:7].astype(np.float32),
        "lin_vel_w": np.gradient(qpos[:, :3], dt, axis=0).astype(np.float32),
        "ang_vel_w": mj_motion.quat_ang_vel(qpos[:, 3:7], dt).astype(np.float32),
        "size": size.astype(np.float32),
    }


def contacts(obj: dict) -> np.ndarray:
    """(frames, 4) bool, A left, A right, B left, B right ball on the box: all four while the box is off the floor.
    CORE4D's hands are poorly captured and the T1's arms are shorter, so the retargeted balls rarely reach the box;
    the carry itself (box lifted) says when both robots must hold it."""
    return np.repeat((box_lowest_z(obj) > LIFTED)[:, None], 4, axis=1)


BALL_R = 0.031      # m, the T1 hand ball (stock MJCF)
PRESS = 0.0         # m the fixed-up ball sits inside the box surface (0: just touching, no overlap at reset)
BLEND_S = 0.2       # s to blend the arm fix-up in and out at the edges of contact
REACH_BLEND_S = 0.4 # s to blend the whole-robot reach offset in and out at the edges of a contact segment
TRUNK_CLEAR = 0.12  # m the trunk keeps beyond the box's half-extent toward it
ANCHOR_SMOOTH_S = 0.2   # s moving-average window of the hand-anchored box centre
ANCHOR_BLEND_S = 0.3    # s to blend the hand-anchored box in and out of its lifted segments
MIN_EDGE = 0.15         # m the smallest box edge
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "elbow_pitch", "elbow_yaw")
BALL_OFFSET = {"left": np.array([0.0, 0.216, 0.0]), "right": np.array([0.0, -0.216, 0.0])}   # in elbow_yaw_link


def box_frame(obj: dict, f: int) -> tuple[np.ndarray, np.ndarray]:
    """(rotation matrix, centre) of the box in frame f."""
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, obj["quat_w"][f].astype(np.float64))
    return rot.reshape(3, 3), obj["pos_w"][f].astype(np.float64)


def surface_target(p: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Ball centre target in the box frame for a ball centre p (box frame): the closest point of the box surface,
    pushed out along the surface normal so that the ball presses PRESS into the box."""
    q = np.clip(p, -half, half)
    if np.linalg.norm(p - q) > 1e-9:   # outside: towards the ball
        n = (p - q) / np.linalg.norm(p - q)
    else:   # inside: out through the nearest face
        k = int(np.argmin(half - np.abs(p)))
        n = np.zeros(3)
        n[k] = 1.0 if p[k] >= 0 else -1.0
        q = p.copy()
        q[k] = n[k] * half[k]
    return q + n * (BALL_R - PRESS)


def surface_gap(p: np.ndarray, half: np.ndarray) -> float:
    """Ball surface to box surface (m, negative = inside) for a ball centre p in the box frame."""
    d = np.abs(p) - half
    return float(np.linalg.norm(np.maximum(d, 0.0)) + min(d.max(), 0.0)) - BALL_R


def ball_centre(model: mujoco.MjModel, data: mujoco.MjData, body: int, side: str) -> np.ndarray:
    return data.xpos[body] + data.xmat[body].reshape(3, 3) @ BALL_OFFSET[side]


def ball_centres(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    """(frames, 2, 3) world centres of the left and right ball."""
    data = mujoco.MjData(model)
    bodies = [model.body("%s_elbow_yaw_link" % side).id for side in ("left", "right")]
    out = np.empty((len(qpos), 2, 3))
    for f, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        out[f] = [ball_centre(model, data, b, side) for b, side in zip(bodies, ("left", "right"))]
    return out


def anchor_box(model: mujoco.MjModel, qa: np.ndarray, qb: np.ndarray, obj: dict,
               lifted: np.ndarray) -> tuple[dict, str]:
    """Move and resize the box to the robots' GMR hands instead of the hands to the box (CORE4D's box is too small and
    low for the T1's retargeted hands). In lifted frames the box centre follows the centroid of the 4 ball centres
    (smoothed over ANCHOR_SMOOTH_S); its edge along the squeeze axis spans the median ball separation minus the
    ball radii plus a PRESS on each side; the other edges keep the CORE4D size (at least MIN_EDGE). Orientation is
    kept, other frames keep their trajectory with an ANCHOR_BLEND_S blend, and the box stays on or above the floor.
    Returns the new object arrays (contact still to be recomputed) and a note on the squeeze axis chosen."""
    balls = np.concatenate([ball_centres(model, qa), ball_centres(model, qb)], axis=1)   # (frames, 4: AL AR BL BR, 3)
    on = np.flatnonzero(lifted)
    if not len(on):
        raise ValueError("no lifted frames: nothing to anchor the box to")
    local = np.stack([box_frame(obj, f)[0].T @ (balls[f] - box_frame(obj, f)[1]).T for f in on]).transpose(0, 2, 1)
    pair = np.abs(local[:, [0, 2]] - local[:, [1, 3]])                                 # each robot's left-right
    between = np.abs(local[:, :2].mean(axis=1) - local[:, 2:].mean(axis=1))[:, None]   # robot A's hands - B's
    best = None
    for mode, sep, a, b in (("pair", pair, local[:, [0, 2]], local[:, [1, 3]]),
                            ("between", between, local[:, :2].mean(axis=1, keepdims=True),
                             local[:, 2:].mean(axis=1, keepdims=True))):
        for k in range(3):
            straddle = float((np.sign(a[..., k]) != np.sign(b[..., k])).mean())
            score = (straddle, float(np.median(sep[..., k])))
            if best is None or score > best[0]:
                best = (score, mode, k, float(np.median(sep[..., k])))
    (straddle, _), mode, axis, separation = best
    size = np.maximum(obj["size"].astype(np.float64), MIN_EDGE)
    size[axis] = separation - 2 * BALL_R + 2 * PRESS
    if size[axis] < MIN_EDGE:
        raise ValueError("the hands are %.3f m apart along box axis %d (%s): too close for a box" % (separation, axis, mode))
    target = obj["pos_w"].astype(np.float64).copy()
    win = max(1, round(ANCHOR_SMOOTH_S * mj_motion.FPS))
    for start, end in segments(lifted):
        c = balls[start:end].mean(axis=1)
        pad = np.pad(c, ((win // 2, win - 1 - win // 2), (0, 0)), mode="edge")
        target[start:end] = np.stack([np.convolve(pad[:, i], np.ones(win) / win, mode="valid") for i in range(3)], 1)
    frames = np.arange(len(target))
    delta = target - obj["pos_w"]
    blend = max(1, round(ANCHOR_BLEND_S * mj_motion.FPS))
    near = on[np.abs(frames[:, None] - on[None, :]).argmin(axis=1)]
    weight = np.clip(1.0 - np.abs(frames - near) / blend, 0.0, 1.0)
    out = dict(obj)
    out["size"] = size.astype(np.float32)
    out["pos_w"] = (obj["pos_w"] + weight[:, None] * delta[near]).astype(np.float32)
    out["pos_w"][:, 2] -= np.minimum(0.0, box_lowest_z(out)).astype(np.float32)   # never into the floor
    dt = 1.0 / mj_motion.FPS
    out["lin_vel_w"] = np.gradient(out["pos_w"].astype(np.float64), dt, axis=0).astype(np.float32)
    return out, "squeeze %s axis %d straddle %.2f" % (mode, axis, straddle)


def arm_ik(model: mujoco.MjModel, data: mujoco.MjData, q: np.ndarray, side: str, target: np.ndarray,
           iters: int = 50, damping: float = 0.02, tol: float = 1e-3) -> np.ndarray:
    """Damped least squares on one arm's 4 joints so its ball centre reaches target (world). Returns the 4 joints."""
    joints = [model.joint("%s_%s_joint" % (side, j)) for j in ARM_JOINTS]
    adr = np.array([j.qposadr[0] for j in joints])
    dof = np.array([j.dofadr[0] for j in joints])
    lo, hi = np.array([j.range for j in joints]).T
    body = model.body("%s_elbow_yaw_link" % side).id
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    q = q.copy()
    for _ in range(iters):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        c = ball_centre(model, data, body, side)
        e = target - c
        if np.linalg.norm(e) < tol:
            break
        mujoco.mj_jac(model, data, jacp, jacr, c, body)
        jac = jacp[:, dof]
        q[adr] = np.clip(q[adr] + jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(3), e), lo, hi)
    return q[adr]


def ball_target(model: mujoco.MjModel, data: mujoco.MjData, q: np.ndarray, obj: dict, f: int, side: str) -> np.ndarray:
    """World target for one ball in frame f, from the pose q: onto the box surface nearest to the ball."""
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    rot, centre = box_frame(obj, f)
    half = obj["size"].astype(np.float64) / 2.0
    ball = ball_centre(model, data, model.body("%s_elbow_yaw_link" % side).id, side)
    return centre + rot @ surface_target(rot.T @ (ball - centre), half)


def segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of each run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return list(zip(edges[::2], edges[1::2]))


def edge_weight(frames: np.ndarray, start: int, end: int, blend: int) -> np.ndarray:
    """1 inside [start, end), falling linearly to 0 over `blend` frames outside it."""
    dist = np.maximum(start - frames, frames - (end - 1)).clip(min=0)
    return np.clip(1.0 - dist / blend, 0.0, 1.0)


def root_reach(model: mujoco.MjModel, qpos: np.ndarray, obj: dict, contact: np.ndarray) -> tuple[np.ndarray, list]:
    """Move the whole robot horizontally toward the box during each contact segment by the median reach shortfall of
    its arms (target distance left after arm IK), blended in and out over REACH_BLEND_S, keeping the trunk at least
    the box's half-extent along that direction + TRUNK_CLEAR from the box centre. Returns qpos and the offsets (m)."""
    data = mujoco.MjData(model)
    half = obj["size"].astype(np.float64) / 2.0
    frames = np.arange(len(qpos))
    blend = max(1, round(REACH_BLEND_S * mj_motion.FPS))
    offsets, weights = [], []
    for start, end in segments(contact.any(axis=1)):
        short, dirs = [], []
        for f in range(start, end):
            box_xy = obj["pos_w"][f, :2].astype(np.float64)
            d = box_xy - qpos[f, :2]
            dirs.append(d / max(np.linalg.norm(d), 1e-9))
            miss = []
            for s, side in enumerate(("left", "right")):
                if not contact[f, s]:
                    continue
                target = ball_target(model, data, qpos[f], obj, f, side)
                q = qpos[f].copy()
                adr = np.array([model.joint("%s_%s_joint" % (side, j)).qposadr[0] for j in ARM_JOINTS])
                q[adr] = arm_ik(model, data, qpos[f], side, target)
                data.qpos[:] = q
                mujoco.mj_kinematics(model, data)
                miss.append(np.linalg.norm(target - ball_centre(model, data, model.body("%s_elbow_yaw_link" % side).id, side)))
            short.append(np.mean(miss))
        u = np.median(np.array(dirs), axis=0)
        u /= max(np.linalg.norm(u), 1e-9)
        dist = float(np.median(short))
        for d in np.linspace(dist, 0.0, 51):   # the largest step that keeps the trunk clear of the box in every frame
            ok = True
            for f in range(start, end):
                rot, centre = box_frame(obj, f)
                extent = float(np.abs(rot.T @ np.array([u[0], u[1], 0.0])) @ half)
                if np.linalg.norm(centre[:2] - (qpos[f, :2] + d * u)) < extent + TRUNK_CLEAR:
                    ok = False
                    break
            if ok:
                break
        offsets.append(d * u)
        weights.append(edge_weight(frames, start, end, blend))
    out = qpos.copy()
    if offsets:   # each frame takes the offset of its strongest (nearest) segment
        w = np.stack(weights)
        k = w.argmax(axis=0)
        out[:, :2] += w[k, frames][:, None] * np.array(offsets)[k]
    return out, [float(np.linalg.norm(o)) for o in offsets]


def contact_fixup(model: mujoco.MjModel, qpos: np.ndarray, obj: dict, contact: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Move each ball onto the box in its reference-contact frames by IK on that arm's 4 joints (legs, torso and root
    stay), blended in and out over BLEND_S. qpos is at mj_motion.FPS in the box's frame of reference (after floor and
    recentre); contact (frames, 2) is left, right. Returns the new qpos and the gaps (frames, 2; nan off contact)."""
    data = mujoco.MjData(model)
    half = obj["size"].astype(np.float64) / 2.0
    frames = np.arange(len(qpos))
    blend = max(1, round(BLEND_S * mj_motion.FPS))
    out = qpos.copy()
    for s, side in enumerate(("left", "right")):
        on = np.flatnonzero(contact[:, s])
        if not len(on):
            continue
        adr = np.array([model.joint("%s_%s_joint" % (side, j)).qposadr[0] for j in ARM_JOINTS])
        body = model.body("%s_elbow_yaw_link" % side).id
        delta = np.zeros((len(qpos), len(adr)))
        prev = None
        for f in on:
            data.qpos[:] = qpos[f]
            mujoco.mj_kinematics(model, data)
            rot, centre = box_frame(obj, f)
            target = centre + rot @ surface_target(rot.T @ (ball_centre(model, data, body, side) - centre), half)
            start = qpos[f].copy()
            if prev is not None and prev[0] == f - 1:   # warm start from the previous frame's solution
                start[adr] = prev[1]
            sol = arm_ik(model, data, start, side, target)
            delta[f] = sol - qpos[f, adr]
            prev = (f, sol)
        i = np.clip(np.searchsorted(on, frames), 1, len(on) - 1) if len(on) > 1 else np.zeros(len(frames), dtype=int)
        before, after = on[np.maximum(i - 1, 0)], on[i]
        near = np.where(np.abs(frames - before) <= np.abs(after - frames), before, after)
        weight = np.clip(1.0 - np.abs(frames - near) / blend, 0.0, 1.0)
        out[:, adr] = qpos[:, adr] + weight[:, None] * delta[near]
    gaps = np.full((len(qpos), 2), np.nan)
    for f in frames[contact.any(axis=1)]:
        data.qpos[:] = out[f]
        mujoco.mj_kinematics(model, data)
        rot, centre = box_frame(obj, f)
        for s, side in enumerate(("left", "right")):
            if contact[f, s]:
                p = rot.T @ (ball_centre(model, data, model.body("%s_elbow_yaw_link" % side).id, side) - centre)
                gaps[f, s] = surface_gap(p, half)
    return out, gaps


def build(path_a: Path, path_b: Path, path_box: Path, fps: float,
          size: np.ndarray) -> tuple[dict, dict, dict, np.ndarray, tuple[list, list], str]:
    model = mujoco.MjModel.from_xml_path(str(t1_model.MJCF))   # stock T1: forearm + ball
    motions = []
    for p in (path_a, path_b):
        rows, fps_in = mj_motion.read_motion(p, fps)
        motions.append((rows, fps_in))
    box_rows = np.loadtxt(path_box, delimiter=",", dtype=np.float64, ndmin=2)
    counts = {len(motions[0][0]), len(motions[1][0]), len(box_rows)}
    if len(counts) != 1 or motions[0][1] != motions[1][1]:
        raise ValueError("A, B and the box need the same frame count and rate; got frames %s, fps %s / %s"
                         % (sorted(counts), motions[0][1], motions[1][1]))
    qa, qb = (on_floor(model, mj_motion.resample(mj_motion.csv_to_qpos(r), f)) for r, f in motions)
    obj = object_motion(box_rows, motions[0][1], size)
    obj["pos_w"][:, 2] -= min(0.0, float(box_lowest_z(obj).min()))   # a box resting slightly in the floor sits on it
    shift = np.array([*obj["pos_w"][0, :2], 0.0], dtype=np.float32)   # the box starts above the env origin
    obj["pos_w"] = obj["pos_w"] - shift
    for q in (qa, qb):
        q[:, :3] -= shift
    obj, squeeze = anchor_box(model, qa, qb, obj, contacts(obj)[:, 0])
    obj["contact"] = contacts(obj)
    qa, off_a = root_reach(model, qa, obj, obj["contact"][:, 0:2])
    qb, off_b = root_reach(model, qb, obj, obj["contact"][:, 2:4])
    qa, gaps_a = contact_fixup(model, qa, obj, obj["contact"][:, 0:2])
    qb, gaps_b = contact_fixup(model, qb, obj, obj["contact"][:, 2:4])
    a, b = mj_motion.motion_from_qpos(model, qa), mj_motion.motion_from_qpos(model, qb)
    return a, b, obj, np.concatenate([gaps_a, gaps_b], axis=1), (off_a, off_b), squeeze


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("box", type=Path)
    ap.add_argument("--fps", type=float, required=True, help="frame rate of the CSVs (a .pkl carries its own)")
    ap.add_argument("--box-size", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"), help="edge lengths, m")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    a, b, obj, gaps, (off_a, off_b), squeeze = build(args.a, args.b, args.box, args.fps, np.array(args.box_size))
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "a.npz", **a)
    np.savez(args.out / "b.npz", **b)
    np.savez(args.out / "object.npz", **obj)
    touch = obj["contact"].mean(axis=0)
    g = gaps[obj["contact"]]
    far = 100.0 * (np.abs(g) > 0.03).mean() if g.size else 0.0
    med = 100.0 * np.median(np.abs(g)) if g.size else 0.0
    print("%d frames at %d fps -> %s; reference contact share A-L %.2f A-R %.2f B-L %.2f B-R %.2f; "
          "fix-up |gap|>3cm %.1f%% median |gap| %.1f cm; root offsets A %s B %s m; max offset %.3f; box %s m, %s"
          % (len(obj["pos_w"]), mj_motion.FPS, args.out, *touch, far, med,
             " ".join("%.3f" % o for o in off_a), " ".join("%.3f" % o for o in off_b), max(off_a + off_b, default=0.0),
             " ".join("%.3f" % s for s in obj["size"]), squeeze))


if __name__ == "__main__":
    main()
