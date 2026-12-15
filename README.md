# Multi-agent object-interaction collaboration pipeline

From human motion capture to a real Booster T1 humanoid. People in the [CORE4D](https://github.com/leolyliu/CORE4D-Instructions)
dataset carry objects together; a T1 learns to copy one of them in simulation, and the policy is then checked for the real
robot. The longer goal is two T1s carrying a box together.

```
CORE4D clip -> retarget to the T1 -> clean -> train one policy on all clips -> check in MuJoCo
            -> rehearse the robot run -> package for the robot -> real T1 -> compare its log with simulation
```

## Status (13 December 2026)

| Step | Status | Where it stands |
|---|---|---|
| Retargeting and cleaning | Done | 1,543 usable one-person motions: 1,390 to train on, 153 held out as a test |
| Randomized training | Done | Random motor delay, gains, friction, masses, sensor noise and shoves |
| MuJoCo check | Done | One plain and 20 disturbed runs per motion, with the robot's own safety stops |
| Motion preview (the policy sees 0.6 s ahead) | Done | Fixed most of the short walking; see the results below |
| Long training with the preview | Done | 15 billion steps, 6.5 hours on an RTX 5090 |
| Deploy, logging and safety stop | Done in simulation | The deploy program runs start to finish against a simulated T1. It has **never run on a real robot** |
| One command from clip to robot package | Done | `core4d.py prepare`, about half a minute per clip |
| Real T1 hanging in the gantry | Not started | Needs the robot |
| Real T1 walking free | Not started | After three clean full runs in the gantry |
| Robot logs back into training | Not started | The comparison tool is ready; it needs the first robot log |
| Two T1s carrying a box | Paused | The robots don't carry the box on their own yet. Code in `training/collab/` |

### Results on the 153 held-out motions

Each motion is played once as it is and four times with delay, wrong gains, other friction, noise and shoves.

| Policy in `training/policies/` | Plain runs finished | Disturbed runs finished | Distance walked (median) | Joints off | Largest lean |
|---|---|---|---|---|---|
| Before CORE4D training (not included) | 150 of 153 | 605 of 612 | 26% | 0.115 rad | |
| `core4d_no_preview`: trained on CORE4D | 153 of 153 | 612 of 612 | 64% | 0.062 rad | 0.46 rad |
| With the preview, short test (not included) | 153 of 153 | 612 of 612 | 84% | 0.050 rad | 0.45 rad |
| `core4d_all`: with the preview, long training | 153 of 153 | 612 of 612 | **93%** | 0.049 rad | 0.47 rad |

The robot's safety stop is at 0.60 rad of lean. Distance is measured on the 47 motions that go further than 0.5 m.
All of these numbers are from simulation.

In a second test with 20 other disturbed runs per motion (3,060 runs per policy), both included policies finished every
run. The largest lean was 0.47 rad with `core4d_all` and 0.51 rad with `core4d_no_preview`.

The commands use `core4d_all`. It had 32 billion steps after the general policy: 15 without the preview, then 17 with it.
`train` does 15 with it from the start, which hasn't been run as one piece. Each folder's `exam.json` has the result of every run.

`two_robot_box/model_5000.pt` is the best checkpoint of the paused box task, for `collab_train.py --resume`. It doesn't
solve the task: a helper force still held up 40% of the box's weight when it was saved.

The policies learned from motions in [CORE4D](https://github.com/leolyliu/CORE4D-Instructions) (CC BY 4.0) and
[LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (CC BY-NC-ND 4.0, so not for commercial use).

### Known limits

- One robot, no box. The bend to pick a box off the floor (60 to 90 degrees) is past the safety stop, so it is cut out.
  What stays is walking up, carrying and turning.
- The policy can't sense its position, so it still stops a little short of where the person went.

## Use it

[HANDOUT.md](HANDOUT.md) is the plan for Problem 1, Sim2Real transfer with OmniRetarget. [training/SIM2REAL.md](training/SIM2REAL.md) is the full guide: every stage, the randomization, and the steps on the robot.

```
python3 training/setup_env.py sim                     # MuJoCo; `warp` for GPU training, `robot` on the T1
export CORE4D_HOME=~/core4d                           # the folder with venvs/gmr, data/CORE4D and data/smplx
python3 training/core4d.py prepare 20231018/039 1     # person 1 of one clip, up to a package for the robot
```

Not in this repo, and needed to run it:
- the CORE4D-Real dataset and the SMPL-X body models, from their owners;
- [GMR](https://github.com/YanjieZe/GMR) in its own Python environment, for the retargeting;
- for training only: the general policy that `train` starts from, in `training/policies/core4d_base/`.

## Files

| | |
|---|---|
| `training/core4d.py` | All the commands |
| `training/core4d_retarget.py`, `core4d_clean.py`, `core4d_feet.py` | CORE4D person to a motion the T1 can walk |
| `training/lindy_gpu_train.py`, `mjw_env.py`, `mj_env.py`, `motion_plan.py` | Training in MuJoCo Warp |
| `training/core4d_sim.py`, `core4d_rehearse.py` | The check, the exam and the rehearsal |
| `training/lindy_deploy.py`, `core4d_compare.py` | The robot run, and its log against simulation |
| `training/collab/`, `t1_model.py`, `t1_to_usd.py` | Two T1s and a box, in Isaac Lab (paused) |

"Lindy" in the file names is the T1 these scripts were written for.
