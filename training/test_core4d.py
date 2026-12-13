"""core4d_clean.py and core4d_compare.py without CORE4D data. external/sim-venv's python -m unittest training/test_core4d.py"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core4d_sim  # noqa: E402  (stock-arm model, booster_deploy path)
import core4d_clean as clean  # noqa: E402
import core4d_compare as compare  # noqa: E402
import core4d_feet  # noqa: E402
import lindy_deploy  # noqa: E402
import mj_motion  # noqa: E402
import mujoco  # noqa: E402

FPS_IN = 15


def standing_clip(seconds):
    """Rows of a T1 standing still 0.3 m above the floor, and its upper-arm directions."""
    n = int(seconds * FPS_IN)
    rows = np.tile(np.concatenate([[1.0, 2.0, 0.95, 0, 0, 0, 1], mj_motion.T1.default_joint_pos]), (n, 1))
    model = mj_motion.load_model()
    data = mujoco.MjData(model)
    data.qpos[:] = mj_motion.csv_to_qpos(rows[:1])[0]
    mujoco.mj_kinematics(model, data)
    arms = [data.body(s + "_elbow_pitch_link").xpos - data.body(s + "_shoulder_roll_link").xpos for s in ("left", "right")]
    return rows, np.tile(np.array(arms), (n, 1, 1))


class CleanTests(unittest.TestCase):
    def test_cuts_out_the_bend_and_stands_on_the_floor(self):
        rows, arms = standing_clip(8)
        bend = np.sin(0.5)          # pitch 1 rad forward from 3 s to 4 s
        rows[45:60, 3:7] = [0, bend, 0, np.cos(0.5)]
        qpos, info = clean.clean(rows, arms, FPS_IN)
        self.assertGreater(info["kept_from"], 3.9)
        self.assertLess(clean.lean(qpos).max(), clean.MAX_TILT)
        self.assertAlmostEqual(qpos[0, 2], 0.65, delta=0.03)
        np.testing.assert_allclose(qpos[0, 7:], mj_motion.T1.default_joint_pos, atol=0.12)   # knees a touch more bent

    def test_drops_frames_with_a_stuck_arm(self):
        rows, arms = standing_clip(8)
        arms[:60, 0] *= -1          # the person's left arm points the other way for the first 4 s
        _, info = clean.clean(rows, arms, FPS_IN)
        self.assertGreater(info["kept_from"], 3.9)

    def test_refuses_a_clip_with_nothing_usable(self):
        rows, arms = standing_clip(4)
        with self.assertRaisesRegex(clean.Unusable, "usable"):
            clean.clean(rows, -arms, FPS_IN)


class PlantTests(unittest.TestCase):
    def test_a_sliding_stance_foot_stops(self):
        rows, _ = standing_clip(4)
        rows[:, 0] += np.linspace(0, 1.0, len(rows))    # slides 1 m without moving a joint
        out = clean.plant_feet(mj_motion.load_model(), mj_motion.csv_to_qpos(rows))
        np.testing.assert_allclose(out[:, :2], out[:1, :2].repeat(len(out), 0), atol=1e-6)


class FeetTests(unittest.TestCase):
    def test_sliding_tilted_feet_become_steps(self):
        model = mj_motion.load_model()
        rows, _ = standing_clip(4)
        ankle = [7 + i for i, n in enumerate(mj_motion.T1.joint_names) if n == "left_ankle_pitch_joint"]
        rows[:, ankle] += 0.3
        out, off = core4d_feet.walkable(model, mj_motion.csv_to_qpos(rows))
        self.assertLess(off.max(), 0.005)
        data = mujoco.MjData(model)
        for q in out[::20]:
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            for b in core4d_feet.FOOT_BODIES:
                self.assertGreater(data.body(b).xmat[8], 0.9999)   # flat
                self.assertAlmostEqual(data.body(b).xpos[2], core4d_feet.sole_depth(model), delta=0.005)

    def test_a_step_is_lifted_and_lands_on_the_floor(self):
        feet = np.zeros((100, 2, 4))
        feet[:, 1, 1] = -0.2
        feet[40:60, 0, 0] = np.linspace(0, 0.3, 20)
        feet[60:, 0, 0] = 0.3
        stands = core4d_feet.standing_feet(feet)
        targets = core4d_feet.foot_targets(feet, stands, 0.03)
        self.assertTrue(stands[:, 1].all())
        self.assertAlmostEqual(targets[:, 0, 2].max(), 0.03 + core4d_feet.LIFT, delta=0.005)
        self.assertAlmostEqual(targets[-1, 0, 0], 0.3, delta=0.02)
        self.assertEqual(targets[-1, 0, 2], 0.03)


class CompareTests(unittest.TestCase):
    def test_finds_the_delay(self):
        t = np.arange(400) * compare.DT
        target = np.sin(3 * t) + 0.5 * np.sin(7 * t)
        late = np.interp(t - 0.036, t, target)
        self.assertAlmostEqual(compare.delay_ms(target, late), 36, delta=2)
        self.assertTrue(np.isnan(compare.delay_ms(np.zeros(400), late)))


class LogTests(unittest.TestCase):
    def test_deploy_policy_logs_every_step(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d, "run.csv")
            controller = core4d_sim.MujocoController(lindy_deploy.make_task(None, None, 2.0, log))
            result = core4d_sim.rollout(controller)
            controller.policy.log_file.close()
            run = compare.load(str(log))
        self.assertEqual(len(run["time"]), controller.policy.end_frame)
        self.assertAlmostEqual(np.abs(run["pos"] - run["motion"]).mean(), result["mean_joint_error"], places=4)


if __name__ == "__main__":
    unittest.main()
