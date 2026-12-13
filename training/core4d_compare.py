"""A run on the real T1 against the simulated run of the same policy (both logs come from lindy_deploy.py's policy).

    python training/core4d_compare.py SIM_LOG.csv ROBOT_LOG.csv

Per joint: the delay from target to position (the shift that lines them up best), how far the position stays off the
target and off the motion, and the peak torque. Where the robot is worse than sim, widen that range in mj_env.py
(DELAY_STEPS, GAIN_SCALE, FRICTION_RANGE, OBS_NOISE) and train again.
"""
import sys

import numpy as np

import lindy_sim2sim as sim

sys.path.insert(0, str(sim.DEPLOY))
from booster_deploy.robots.t1 import T1_23DOF_CFG as T1  # noqa: E402

DT = 0.02
MAX_DELAY_STEPS = 10
UPSAMPLE = 10         # delay resolution: DT / UPSAMPLE = 2 ms
MIN_MOVEMENT = 0.02   # rad of target std: below this a joint barely moves and its delay means nothing


def load(path: str) -> dict[str, np.ndarray]:
    table = np.genfromtxt(path, delimiter=",", names=True)
    if len(table) < 50:
        raise SystemExit("%s has only %d steps; at least 1 s is needed" % (path, len(table)))
    joints = {k: np.stack([table["%s_%d" % (k, j)] for j in range(23)], axis=1) for k in ("target", "pos", "torque", "motion")}
    return {"time": table["time"], **joints}


def delay_ms(target: np.ndarray, pos: np.ndarray) -> float:
    """The shift of `target` that correlates best with `pos`, in ms; nan for a joint that barely moves."""
    if target.std() < MIN_MOVEMENT:
        return float("nan")
    t = np.arange(len(target))
    fine = np.arange(0, MAX_DELAY_STEPS + 1e-9, 1.0 / UPSAMPLE)
    keep = t >= MAX_DELAY_STEPS
    scores = [np.corrcoef(np.interp(t - s, t, target)[keep], pos[keep])[0, 1] for s in fine]
    return float(fine[int(np.argmax(scores))] * DT * 1000)


def rms(x: np.ndarray) -> np.ndarray:
    return np.sqrt((x ** 2).mean(axis=0))


def main(sim_log: str, robot_log: str) -> None:
    s, r = load(sim_log), load(robot_log)
    n = min(len(s["time"]), len(r["time"]))
    s, r = ({k: v[:n] for k, v in d.items()} for d in (s, r))
    step = np.diff(r["time"]) * 1000
    print("First %.1f s of both runs. Robot policy step: %.1f ms on average, %.1f ms at worst (should be %.0f)."
          % (n * DT, step.mean(), step.max(), DT * 1000))
    print("%-24s %15s %19s %19s %17s" % ("", "delay ms", "off target rad", "off motion rad", "peak torque Nm"))
    print("%-24s" % "joint" + "%8s%8s" % ("sim", "robot") + ("%10s%10s" % ("sim", "robot")) * 3)
    for j, name in enumerate(T1.joint_names):
        row = [f(d) for f in (lambda d: rms(d["pos"] - d["target"])[j], lambda d: rms(d["pos"] - d["motion"])[j],
                              lambda d: np.abs(d["torque"][:, j]).max()) for d in (s, r)]
        delays = [delay_ms(d["target"][:, j], d["pos"][:, j]) for d in (s, r)]
        print("%-24s" % name + "%8.0f%8.0f" % tuple(delays) + "%10.3f%10.3f%10.3f%10.3f%10.1f%10.1f" % tuple(row))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
