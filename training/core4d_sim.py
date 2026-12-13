"""The MuJoCo side of core4d.py: `clean` a retargeted motion, `check` (gate) a policy on its motion, and `exam` a
policy on a folder of motions. Runs in sim-venv.

The gate runs the policy exactly as lindy_deploy.py does on the robot (same policy wrapper, joint limits and stops) in
booster_deploy's MuJoCo: once as it is, then DISTURBED_RUNS times with delay, wrong gains, other friction, sensor noise
and shoves drawn from the ranges training uses (shoves at half strength). It passes if the plain run and at least
DISTURBED_PASS disturbed runs reach the end. The thresholds are our choice, not Booster's.
"""
import json
import math
import multiprocessing
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np

import lindy_sim2sim as sim

sys.path.insert(0, str(sim.DEPLOY))
import lindy_stock  # noqa: E402

lindy_stock.patch("stock")
import lindy_deploy  # noqa: E402
import mj_env  # noqa: E402
import mujoco  # noqa: E402
import torch  # noqa: E402
from booster_deploy.controllers.mujoco_controller import MujocoController  # noqa: E402

CORE4D_FPS = 15
MAX_JOINT_ERROR = sim.MAX_JOINT_ERROR
DISTURBED_RUNS, DISTURBED_PASS = 20, 18
SHOVE_EVERY = 3.0      # s
SHOVE_SCALE = 0.5      # of training's push speeds
VIDEO_SIZE = (720, 1280)
EXAM_DISTURBED = 4     # disturbed runs per clip in the exam
EXAM_WORKERS = 16
UNUSABLE = 3           # exit code of `clean` when too little of the clip is left


class DisturbedController(MujocoController):
    """booster_deploy's MuJoCo robot with the errors a real one has, fixed per seed."""

    def __init__(self, cfg, seed: int):
        super().__init__(cfg)
        self.rng = rng = np.random.default_rng(seed)
        steps = rng.uniform(*mj_env.DELAY_STEPS) * mj_env.PHYSICS_DT / cfg.mujoco.physics_dt
        self.kp = self.robot.joint_stiffness.numpy() * rng.uniform(*mj_env.GAIN_SCALE, 23)
        self.kd = self.robot.joint_damping.numpy() * rng.uniform(*mj_env.GAIN_SCALE, 23)
        self.effort = self.robot.effort_limit.numpy()
        self.mj_model.geom_friction[:, 0] = rng.uniform(*mj_env.FRICTION_RANGE)
        self.in_flight = deque([self.mj_data.qpos[7:].copy()] * (int(round(steps)) + 1))
        self.since_shove = 0.0

    def update_state(self) -> None:
        super().update_state()
        d, noise = self.robot.data, mj_env.OBS_NOISE
        d.joint_pos = d.joint_pos + self._noise(noise["joint_pos"], 23)
        d.joint_vel = d.joint_vel + self._noise(noise["joint_vel"], 23)
        d.root_ang_vel_b = d.root_ang_vel_b + self._noise(noise["ang_vel"], 3)

    def _noise(self, size: float, n: int) -> torch.Tensor:
        return torch.from_numpy(self.rng.uniform(-size, size, n).astype(np.float32))

    def ctrl_step(self, dof_targets: torch.Tensor) -> None:
        target, d = dof_targets.numpy(), self.mj_data
        self.since_shove += self.cfg.policy_dt
        if self.since_shove >= SHOVE_EVERY:
            self.since_shove = 0.0
            d.qvel[:6] += SHOVE_SCALE * self.rng.uniform(-mj_env.VELOCITY_RANGE, mj_env.VELOCITY_RANGE)
        for _ in range(self.decimation):
            self.in_flight.append(target)
            delayed = self.in_flight.popleft()
            d.ctrl = np.clip(self.kp * (delayed - d.qpos[7:]) - self.kd * d.qvel[6:], -self.effort, self.effort)
            mujoco.mj_step(self.mj_model, d)


class Video:
    """MuJoCo frames piped into ffmpeg; the see-through robot is the motion it should follow."""

    def __init__(self, path: Path, controller: MujocoController):
        self.c = controller
        controller.mj_model.vis.global_.offheight, controller.mj_model.vis.global_.offwidth = VIDEO_SIZE
        self.renderer = mujoco.Renderer(controller.mj_model, *VIDEO_SIZE)
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.elevation, self.cam.azimuth = 3.0, -15, 135
        self.ffmpeg = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
             "%dx%d" % VIDEO_SIZE[::-1], "-r", "50", "-i", "-", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)

    def frame(self) -> None:
        self.cam.lookat[:] = self.c.mj_data.qpos[:3]
        self.renderer.update_scene(self.c.mj_data, self.cam)
        scene, solid = self.renderer.scene, self.renderer.scene.ngeom
        mujoco.mjv_addGeoms(self.c.mj_model, self.c._ghost_mj_data, mujoco.MjvOption(), mujoco.MjvPerturb(),
                            int(mujoco.mjtCatBit.mjCAT_DYNAMIC), scene)
        for g in scene.geoms[solid:scene.ngeom]:
            g.rgba[:] = (0.2, 0.8, 0.4, 0.3)
        self.ffmpeg.stdin.write(self.renderer.render().tobytes())

    def close(self) -> None:
        self.ffmpeg.stdin.close()
        if self.ffmpeg.wait() != 0:
            raise RuntimeError("ffmpeg failed")
        self.renderer.close()


def trunk_rpy(quat: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = quat
    return (math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), math.asin(np.clip(2 * (w * y - z * x), -1, 1)), 0.0)


def travelled(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """(x, y) from pose start to pose end (position, then quaternion w x y z), seen from start's heading."""
    w, x, y, z = start[3:7]
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    dx, dy = end[:2] - start[:2]
    return np.array([math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy])


def rollout(controller: MujocoController, video: Video | None = None) -> dict:
    """Play the whole motion with the robot's own stops. `stopped` says why it ended early, or None."""
    c = controller
    c.update_state()
    c.start()
    to_sim = c.robot.data.real2sim_joint_indexes
    errors, max_lean, low, stopped = [], 0.0, math.inf, None
    start = c.mj_data.qpos[:7].copy()
    while c.is_running and stopped is None:
        c.update_state()
        targets = c.policy_step()
        errors.append(float((c.robot.data.joint_pos[to_sim] - c.policy.cmd_dof_pos).abs().mean()))
        c.ctrl_step(targets)
        if video:
            video.frame()
        rpy = trunk_rpy(c.mj_data.qpos[3:7])
        max_lean, low = max(max_lean, abs(rpy[0]), abs(rpy[1])), min(low, float(c.mj_data.qpos[2]))
        stopped = lindy_deploy.safety_problem(rpy, 0.0)
        if stopped is None and low < sim.MIN_TRUNK_HEIGHT:
            stopped = "fell"
    if stopped is None and c.policy.current_frame < c.policy.end_frame:
        stopped = "booster_deploy's stop: trunk over 60 deg off the motion"
    m, a = c.policy.motion, c.policy.anchor_index
    first, now = (torch.cat([m.body_pos_w[f, a], m.body_quat_w[f, a]]).numpy() for f in (0, min(c.policy.current_frame, len(m.body_pos_w) - 1)))
    moved, motion_moved = travelled(start, c.mj_data.qpos), travelled(first, now)
    seconds, error = len(errors) * c.cfg.policy_dt, float(np.mean(errors))
    return {"passed": stopped is None and error <= MAX_JOINT_ERROR, "seconds": seconds, "stopped": stopped,
            "mean_joint_error": error, "max_lean": max_lean, "lowest_trunk": low,
            "moved": float(np.linalg.norm(moved)), "motion_moved": float(np.linalg.norm(motion_moved)),
            "off_place": float(np.linalg.norm(moved - motion_moved))}


def check(folder: Path) -> bool:
    policy, motion = sim.find_policy(folder)
    plain = MujocoController(lindy_deploy.make_task(policy, motion, None, folder / "sim_log.csv"))
    video = Video(folder / "check.mp4", plain)
    result = rollout(plain, video)
    video.close()
    print("plain run : %s" % describe(result))
    runs = [rollout(DisturbedController(lindy_deploy.make_task(policy, motion, None), seed)) for seed in range(DISTURBED_RUNS)]
    for seed, r in enumerate(runs):
        if not r["passed"]:
            print("  disturbed run %d: %s" % (seed, describe(r)))
    good = sum(r["passed"] for r in runs)
    print("disturbed : %d of %d passed (needs %d)" % (good, DISTURBED_RUNS, DISTURBED_PASS))
    result = {"passed": result["passed"] and good >= DISTURBED_PASS, "plain": result, "disturbed": runs}
    sim.write_check_record(folder, policy, motion, result)
    print("Result    : %s" % ("PASS" if result["passed"] else "FAIL"))
    return result["passed"]


def exam_clip(job: tuple[Path, Path]) -> dict:
    policy, motion = job
    torch.set_num_threads(1)
    return {"clip": motion.stem, "plain": rollout(MujocoController(lindy_deploy.make_task(policy, motion, None))),
            "disturbed": [rollout(DisturbedController(lindy_deploy.make_task(policy, motion, None), seed))
                          for seed in range(EXAM_DISTURBED)]}


def exam(folder: Path, motions: Path) -> None:
    """The policy on every motion in a folder. Writes exam.json; it's a measurement, so it has no pass or fail."""
    files = sorted(motions.glob("*.npz"))
    if not files:
        raise SystemExit("no motions in %s" % motions)
    with multiprocessing.get_context("spawn").Pool(EXAM_WORKERS) as pool:
        results = pool.map(exam_clip, [(folder / "policy.pt", f) for f in files], chunksize=1)
    (folder / "exam.json").write_text(json.dumps(results, indent=1) + "\n")
    plain, disturbed = [r["plain"] for r in results], [d for r in results for d in r["disturbed"]]
    for r in results:
        if not r["plain"]["passed"]:
            print("  %s: %s" % (r["clip"], describe(r["plain"])))
    walks = [r["moved"] / r["motion_moved"] for r in plain if r["passed"] and r["motion_moved"] > 0.5]
    print("plain     : %d of %d clips passed" % (sum(r["passed"] for r in plain), len(plain)))
    print("disturbed : %d of %d runs passed" % (sum(r["passed"] for r in disturbed), len(disturbed)))
    print("joints off: %.3f rad on average over the clips" % np.mean([r["mean_joint_error"] for r in plain]))
    print("end place : %.2f m off on average" % np.mean([r["off_place"] for r in plain if r["passed"]]))
    print("distance  : median %.0f%% of the motion's, over %d clips that go further than 0.5 m" % (
        100 * np.median(walks), len(walks)))


def describe(r: dict) -> str:
    return "%s after %.1f s, joints off by %.3f rad on average, leaned up to %.2f rad, trunk never under %.2f m, moved %.1f of %.1f m and ended %.1f m from its place" % (
        r["stopped"] or ("reached the end" if r["passed"] else "did not follow the motion"), r["seconds"],
        r["mean_joint_error"], r["max_lean"], r["lowest_trunk"], r["moved"], r["motion_moved"], r["off_place"])


def clean(raw: Path, out: Path) -> None:
    import core4d_clean
    import mj_motion
    d = np.load(raw)
    try:
        qpos, info = core4d_clean.clean(d["rows"], d["upper_arms"], CORE4D_FPS)
    except core4d_clean.Unusable as e:
        print(e)
        sys.exit(UNUSABLE)
    np.savez(out, **mj_motion.motion_from_qpos(mj_motion.load_model(), qpos))
    print("kept %.1f to %.1f s of %.1f s (%.1f m of path), plus %.0f s from and back to standing -> %s" % (
        info["kept_from"], info["kept_to"], info["clip_seconds"], info["path_metres"], core4d_clean.BLEND_SECONDS, out))


if __name__ == "__main__":
    if sys.argv[1] == "clean":
        clean(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "check":
        sys.exit(0 if check(Path(sys.argv[2])) else 1)
    elif sys.argv[1] == "exam":
        exam(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
