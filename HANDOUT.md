# Handout: humanoid collaboration research

*Status as of 15 December 2026.*

## Goal

**Problem 1, Sim2Real transfer (Duc Manh, Justus):** one Booster T1 handles an object, for example a box, on the real
robot with a policy trained in simulation, following OmniRetarget's single-agent object interaction.

- **a.** Test the weights OmniRetarget provides, to see how well they transfer from simulation to the real robot.
- **b.** Replicate OmniRetarget's single-agent object interaction, with a tracker on the box and one on the T1, so both
  poses are tracked.
- **c.** Test the whole object-interaction sim2real pipeline.

We build on two things that already exist (see "What's already done"): our single-T1 Sim2Real pipeline, which is
finished in simulation but has no object, and the paused two-T1 box carry. Two T1s carrying one box together, learned
from [CORE4D](https://github.com/leolyliu/CORE4D-Instructions), is the longer goal after Problem 1.

Our T1s have the stock forearm, which ends in a 3.1 cm ball instead of a hand. They can't grasp, so a box is
carried by squeezing it between the balls or supporting it from below.

## Problem 1: Sim2Real transfer (Duc Manh, Justus)

OmniRetarget's code is released as [holosoma](https://github.com/amazon-far/holosoma) (Amazon FAR). What it ships,
checked on 15 Dec 2026 (commit `73073bd`):

| Released | G1 | T1 |
|---|---|---|
| Whole-body tracking (WBT) weights | `wbt/fastsac_g1_29dof_dancing.onnx`, `ppo_g1_29dof_dancing.onnx` | none: "Booster T1 is not supported for WBT yet" |
| WBT with an object (box) | training config `g1_29dof_wbt_w_object`, no released weights | none |
| Locomotion (velocity) weights | `loco/g1_29dof/*.onnx` | `loco/t1_29dof/*.onnx`, for a 29-joint T1 (waist + wrists) |
| Retargeting with a box | yes | yes: `models/t1/t1_23dof_w_largebox.xml`, OMOMO/LAFAN/mocap joint maps |

Our T1 has 23 joints, so no released T1 weight runs on it as is, and no box-carrying weights are released for
either robot. The retargeted dataset is on Hugging Face (`omniretarget/OmniRetarget_Dataset`). Its page describes
G1 motions only, so T1 motions have to be retargeted ourselves.

Important for the trackers: in holosoma's box task the **policy sees only the robot's own sensors** (joint states, IMU)
and the reference motion. The box pose goes only to the critic during training. So the policy runs on the real robot
without any tracker, and the trackers are for **measuring** how far the real robot and box are from the reference.

### a. Test OmniRetarget's released weights (sim2real performance)

1. Install holosoma's inference setup (`scripts/setup_inference.sh`) and run the G1 dancing WBT policy sim-to-sim in
   MuJoCo (`docs/workflows/sim-to-sim-wbt.md`). That is our baseline for what "transfers" means in their pipeline.
2. If the lab's G1 is free: run the same policy on the real G1 in the gantry (`docs/workflows/real-robot-wbt.md`).
3. On the T1, only the 29-joint locomotion policy exists. Check whether our T1's firmware can expose 29 joints; if not,
   this step is skipped for the T1 and noted as a finding.
4. Record per run: finished or fell, joint tracking error, and the same metrics as our own `core4d.py compare`, so
   their policies and ours are judged the same way.

### b. Replicate OmniRetarget's single-agent object interaction on the T1

1. **Data.** Retarget OMOMO `largebox` clips (their demo, `robot_retarget.py --task-type object_interaction`) to the
   23-joint T1 with their `t1_23dof_w_largebox` model. Also retarget our CORE4D box clips the same way and compare the
   ball-to-box gap with GMR (`training/collab/ball_gap.py`). This is the contact fix the two-T1 task needs anyway.
2. **Train.** Single T1 + box, policy observing only its own sensors (like `g1_29dof_wbt_w_object`), box pose to the
   critic only.
   **Start from our general policy (it259000), not from scratch.** It already walks and balances on this T1 and
   passed all 3,060 disturbed sim runs after the CORE4D fine-tune, so fine-tuning it on box motions is likely faster and
   more robust than training a new policy. Train a from-scratch run alongside it to check.
3. **Trackers.**
   - i. A tracker (motion-capture marker set) on the box.
   - ii. A tracker on the T1's trunk (and, if there are enough markers, on each forearm near the ball).
   - iii. Log both poses at the robot's 50 Hz with the same clock as the robot's own log, and calibrate the
     tracker-to-trunk offset once by standing the robot still in its prepare pose.
   Open question: which tracking system the lab has (OptiTrack, Vicon, HTC Vive trackers...). That decides how
   the logging is wired.
4. **Measure:** box pose error and trunk pose error against the reference, box drops, and time with the balls on the box.

### c. Test the object-interaction sim2real pipeline

The same gates as our single-T1 pipeline, with a box: MuJoCo check with the box (plain + disturbed runs) -> rehearse
-> gantry with a light empty box -> free standing with a spotter -> compare the tracker log with simulation, and widen
the randomization (box mass, friction, size) where the real runs fall outside it.

## What's already done

### 1. Single-T1 Sim2Real pipeline

```
CORE4D person -> GMR retarget to the T1 -> clean (feet, lean, speed limits) -> one policy trained on all clips
   -> MuJoCo check -> rehearse the deploy program -> package -> real T1 (gantry, then free) -> compare log with sim
```

**One command per clip,** about half a minute: `python3 training/core4d.py prepare 20231018/039 1` (person 1 of
sequence 20231018/039). It stops at the first stage that fails. The stages one by one, the randomization ranges and
the robot procedure are in [training/SIM2REAL.md](training/SIM2REAL.md).

**Data.** 1,543 usable one-person motions: 1,390 to train on and 153 held out (every 10th sequence). Frames where the
trunk leans over 0.45 rad, drops under 0.5 m, or a joint moves faster than 10 rad/s are cut. People bend 60 to 90 deg
to lift a box off the floor, which is past the robot's 0.6 rad safety stop, so the lift is always cut out. What stays
is walking up, carrying and turning.

**Policy.** Fine-tuned from the general T1 policy (it259000) in MuJoCo Warp, with randomized motor delay, PD gains,
friction, masses, sensor noise and shoves. The policy sees the next 0.6 s of the motion (`motion_plan.py`), which fixed
most of the "walks too short" problem.

**Results on the 153 held-out motions** (simulation only; one plain and four disturbed runs each):

| Policy | Plain runs finished | Disturbed runs finished | Distance walked (median) | Joint error | Largest lean |
|---|---|---|---|---|---|
| General policy, before CORE4D | 150 / 153 | 605 / 612 | 26 % | 0.115 rad | |
| `core4d_no_preview` | 153 / 153 | 612 / 612 | 64 % | 0.062 rad | 0.46 rad |
| `core4d_all` (with preview, long run) | 153 / 153 | 612 / 612 | **93 %** | 0.049 rad | 0.47 rad |

Distance is measured on the 47 motions that move more than 0.5 m. In 3,060 extra disturbed runs per policy, both
finished every run.

**Not done yet:** nothing has run on the real robot. Next are gantry runs (Booster's dance first, then our policy for
3 s, 5 s and the whole clip), free standing only after three clean whole runs, and then `core4d.py compare` to feed the
robot logs back into the randomization ranges.

### 2. Two-T1 box carry (paused)

```
CORE4D (2 people + box) -> collab/core4d_to_t1.py (GMR, both people) -> collab_motion.py (MuJoCo FK, 50 fps)
   -> collab_library.py (clip library) -> collab_env.py + shared_policy.py + collab_train.py (Isaac Lab, shared PPO)
```

**Setup.** Isaac Lab 2.3.2 / Isaac Sim 5.1, extending Booster's `booster_train` T1 tracking task. One PPO network
drives both robots (`shared_policy.py` presents N scenes as 2N agents). Each robot sees its own state, its upcoming
reference, the box pose and its partner's trunk, balls and feet. Rewards: booster_train's tracking terms, plus box
position (1.0), box orientation (0.5), ball contact matching the reference (1.0), and a penalty on ball force over
60 N (-0.1). An episode ends when the box is more than 0.5 m from its reference. Box mass, box and robot friction
are randomized. `t1_model.py` adds the hand-ball collision spheres that Booster's URDF is missing.

**Helper force curriculum.** A PD pull toward the box reference plus gravity compensation holds the box at first. Every
20 PPO iterations it drops by 2 % if under 5 % of episodes ended on a drop and over 30 % reached the end, and rises
again if things get worse.

**Where it stands.** The best checkpoint, `training/policies/two_robot_box/model_5000.pt`, still needs the helper to
hold 40 % of the box's weight. Without help, box error stayed around 0.23 m and most episodes ended with the box
dropped. The likely cause: GMR retargets bodies, not contacts, so the reference balls often don't touch the box
(`collab/ball_gap.py` measures this gap per clip). A first fix anchors the box to the reference hands
(`collab_motion.py`), giving a 23-clip "hand-anchored" library.

**Known issues before restarting it:**
- `collab/core4d_to_t1.py` estimates "up" from head-over-pelvis, which can be about 16 deg off; CORE4D is y-up. The
  single-robot `core4d_retarget.py` already has the fix; port it.
- An uncapped quadratic squeeze penalty collapsed training; keep the force penalty capped.
- Clips that start with the box mid-air should start with the balls already pressing on the box.

## Order of work (to about 12 January 2027)

1. a: holosoma's released G1 policy sim-to-sim, then on the real G1 if it's free (first week).
2. In parallel: single-T1 policy (no box) on the real T1 in the gantry, with the tracker on the trunk. This tests the
   tracker logging before the box is involved.
3. b: T1 + box retargeting with OmniRetarget, then training fine-tuned from it259000.
4. c: the box policy through the gates and onto the real T1.
5. The two-T1 box carry and the InterMimicGen-style augmentation loop come after Problem 1.

## What is not in this repo

- The CORE4D-Real dataset and SMPL-X body models (from their owners), and [GMR](https://github.com/YanjieZe/GMR).
- Retargeted motions and robot packages, because they are derived from CORE4D (`training/motions/`, `training/robot/`).
- The general policy that `train` starts from (`training/policies/core4d_base/`).

## Files

| | |
|---|---|
| `training/core4d.py` | All Sim2Real commands (`prepare`, `data`, `check`, `rehearse`, `pack`, `deploy`, `compare`, `library`, `train`, `exam`) |
| `training/core4d_retarget.py`, `core4d_clean.py`, `core4d_feet.py` | CORE4D person to a motion the T1 can walk |
| `training/lindy_gpu_train.py`, `mjw_env.py`, `mj_env.py`, `motion_plan.py` | Training in MuJoCo Warp |
| `training/core4d_sim.py`, `core4d_rehearse.py`, `lindy_deploy.py`, `core4d_compare.py` | Check, rehearsal, robot run, sim-vs-robot table |
| `training/policies/core4d_all/`, `core4d_no_preview/` | Trained single-T1 policies with their `exam.json` |
| `training/collab/`, `t1_model.py`, `t1_to_usd.py` | Two T1s and a box in Isaac Lab |
| `training/policies/two_robot_box/model_5000.pt` | Best box-carry checkpoint, for `collab_train.py --resume` |

"Lindy" in file names is the T1 these scripts were first written for.
