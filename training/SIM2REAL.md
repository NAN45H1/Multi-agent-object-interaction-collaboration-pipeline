# Sim2real pipeline: any CORE4D clip on the real T1

One T1 copies one person from a CORE4D clip. No box and no second robot yet. The T1 has its original forearms and hand balls.

One policy is trained on every usable CORE4D clip, so a new clip needs no training of its own. One command takes a clip
to a checked package for the robot, in about half a minute. It stops at the first stage that fails:

```
export CORE4D_HOME=~/core4d                          # the folder with venvs/gmr, data/CORE4D and data/smplx
python3 training/core4d.py prepare 20231018/039 1    # person 1 -> training/robot/core4d_20231018_039_p1.tar.gz
```

The same stages one by one, then the robot:

| Stage | Command | Where | Result |
|---|---|---|---|
| 1. Data | `python3 training/core4d.py data 20231018/039 1` | training PC | `training/motions/core4d_20231018_039_p1.npz` |
| 2. Check | `python3 training/core4d.py check core4d_20231018_039_p1` | training PC, about 10 s | PASS or FAIL, `check.mp4` |
| 3. Rehearse | `python3 training/core4d.py rehearse core4d_20231018_039_p1` | training PC, about 25 s | PASS or FAIL |
| 4. Pack | `python3 training/core4d.py pack core4d_20231018_039_p1` | training PC | `training/robot/core4d_20231018_039_p1.tar.gz` |
| 5. Deploy | `python3 training/core4d.py deploy core4d_20231018_039_p1 --seconds 3` | robot | a log in `training/runs/` |
| 6. Compare | `python3 training/core4d.py compare core4d_20231018_039_p1 training/runs/<run>.csv` | training PC | a sim-against-robot table |

To make that policy again, for example with wider randomization after the first robot runs:

| Stage | Command | Result |
|---|---|---|
| Library | `python3 training/core4d.py library` (7 min; delete `training/motions/core4d_all` and `core4d_heldout` first) | 1,390 motions to train on, 153 held out |
| Train | `python3 training/core4d.py train` (about 6 h) | the policy in `training/policies/core4d_all/`, replacing the one there |
| Exam | `python3 training/core4d.py exam` | how it does on the held-out motions |

If one clip still fails, train on it alone with `train core4d_<clip>`, then `check core4d_<clip> --policy core4d_<clip>`.

For another clip, change the sequence and the person (1 or 2). Run everything from the repo
root. On a shared PC, run `nvidia-smi` before training, and train inside your own tmux server (`tmux -L s2r`).

## What each stage does

**Data.** CORE4D person -> T1 joints with GMR -> 50 fps, with the steps remade (`core4d_feet.py`): standing feet flat and still, stepping feet lifted 7 cm -> the longest usable stretch of the clip, with
1 s of blending from and back to standing. Frames are unusable when:
- the trunk leans more than 0.45 rad (26 deg). The robot's safety stop cuts the motors at 0.6 rad;
- the trunk is under 0.5 m, or a joint moves faster than 10 rad/s;
- an upper arm points more than 45 deg away from the person's (the retargeting got stuck).

People bend 60 to 90 deg to lift a box off the floor, so **the lift itself is always cut out**. What stays is the walking
up, carrying and turning. The command says what it kept, and stops if less than 2 s is usable.

**Library.** The data stage for every clip and both people. Every 10th sequence is held out, so the exam uses motions the
policy has never seen. Clips with under 2 s usable are left out.

**Train.** Fine-tunes the general policy (it259000, in `training/policies/core4d_base/`) on the library with MuJoCo Warp.
The policy sees the next 0.6 s of the motion (`motion_plan.py`): where the trunk goes and what the legs do. Without it,
the robot walked only 64% of each motion's distance (median); with it, 93%. Randomized in every episode, as constants in `mj_env.py`:

| What | Range | Constant |
|---|---|---|
| Motor delay | 0 to 40 ms | `DELAY_STEPS` |
| Each joint's kp and kd | x0.9 to x1.1 | `GAIN_SCALE` |
| Friction | 0.3 to 1.6 | `FRICTION_RANGE` |
| Link masses, trunk centre of mass | x0.95 to x1.05, up to 5 cm | `MASS_SCALE`, `TRUNK_COM_RANGE` |
| Sensor noise (every step) | trunk direction 0.05, gyro 0.2 rad/s, joints 0.01 rad and 0.5 rad/s | `OBS_NOISE` |
| Shoves | up to 0.5 m/s, every 1 to 3 s | `VELOCITY_RANGE`, `PUSH_INTERVAL` |

**Check.** Runs the same policy code and safety stops as the robot, in booster_deploy's MuJoCo: one plain run, then 20
disturbed runs (random delay, gains, friction, noise, shoves at half strength). It passes when the plain run and at least
18 of the 20 reach the end with the joints within 0.2 rad of the motion on average. These limits are our choice. It also
prints how far the robot moved compared with the motion: the policy can't sense its position, so it may walk less far.
**Watch `check.mp4` as well** (the green robot is the motion). `deploy` refuses a policy that failed or changed since.

**Exam.** One plain and four disturbed runs on each held-out motion, saved in `exam.json`. A measurement, not a gate: every
motion still needs its own `check` before the robot.

**Rehearse.** Runs the deploy command itself against a MuJoCo T1 in real time: the remote's X and A, the robot's modes,
the separate policy process, the watchdog and the log. Only ROS 2 and the robot are stand-ins. It plays the motion once,
then again with the robot pushed over, which must end in Damping mode. It can't show problems in the robot's own ROS 2,
network or computer speed.

**Pack.** The scripts, this guide and the checked policy in one file.

**Deploy.** `lindy_deploy.py`, with a log of every 50 Hz step: joint targets, positions, speeds, torques, trunk
orientation and gyro. The log is written as it runs, so it survives a safety stop.

**Compare.** For each joint, sim against robot: delay, distance from the target and from the motion, peak torque.

## On the robot

Nothing here has run on the real robot yet. Run stage 5 only with the person holding the remote watching the robot.

**Once:** Booster firmware 1.7.2 or newer. Copy the package from stage 4 to the robot, unpack it with
`tar xzf <name>.tar.gz` in an empty folder, and run `python3 training/setup_env.py robot` there (needs internet).

**For each new policy:** unpack its package in the same folder. CORE4D motions don't belong in a public repo, so don't
send packages through GitHub.

**Every run:**
1. Robot in the gantry, feet on the ground, standing in Prepare mode. Remote in hand, nobody within reach.
2. Load ROS 2: `source /opt/booster/BoosterRos2Interface/install/setup.bash`
3. Start the deploy command and type `yes`.
4. Press **X** (or `x`): the robot moves to the standing pose.
5. Press **A** (or `r`): the policy starts. At the end Booster's Walking mode takes over. **Ctrl-C** ends it early.

**Order of runs.** Stop and look at the log after anything odd.
1. Booster's own dance, to prove the setup: `python3 training/lindy_deploy.py --seconds 5`
2. Our policy with `--seconds 3`, then `--seconds 5`, then the whole motion.
3. Free standing with a spotter, only after three clean whole runs in the gantry.

**It stops by itself** in two ways:
- Damping mode (motors limp, so the robot falls unless the gantry holds it): the trunk leans over 0.6 rad, the robot's
  state stops arriving for 0.5 s, or the robot doesn't report 23 joints.
- Walking mode takes over: the trunk is over 60 deg off the motion.

**Then bring back** the log from `training/runs/` and run `compare`. If a joint is slower or further off on the robot than
in sim, widen the matching range in `mj_env.py`, and train and check again.

## Files

`core4d.py` the commands, `core4d_retarget.py`, `core4d_clean.py` and `core4d_feet.py` the data stage, `core4d_sim.py` the check,
`core4d_rehearse.py` the rehearsal, `core4d_compare.py` the table, `motion_plan.py` the motion preview, `lindy_deploy.py` the robot side, `test_core4d.py` the tests.
