# Handout: Sim2Real transfer with OmniRetarget (Problem 1)

*Status as of 15 December 2026.*

## Goal: Problem 1, Sim2Real transfer (Duc Manh, Justus)

- **a.** Try the weights provided in OmniRetarget to test their sim2real performance.
- **b.** Replicate OmniRetarget's single-agent object interaction: (i) a tracker on an object, for example a box, (ii) a
  tracker on the Booster T1, (iii) track the Booster and object poses.
- **c.** Test the object-interaction sim2real pipeline.

Our T1 has the stock forearm, which ends in a 3.1 cm ball instead of a
hand. It can't grasp, so a box is carried by squeezing it between the balls or supporting it from below.

## What OmniRetarget released

OmniRetarget's code is released as [holosoma](https://github.com/amazon-far/holosoma) (Amazon FAR). What it ships,
checked on 15 Dec 2026 (commit `73073bd`):

| Released | G1 | T1 |
|---|---|---|
| Whole-body tracking (WBT) weights | `wbt/fastsac_g1_29dof_dancing.onnx`, `ppo_g1_29dof_dancing.onnx` | none: "Booster T1 is not supported for WBT yet" |
| WBT with an object (box) | training config `g1_29dof_wbt_w_object`, no released weights | none |
| Locomotion (velocity) weights | `loco/g1_29dof/*.onnx` | `loco/t1_29dof/*.onnx`, for a 29-joint T1 (waist + wrists) |
| Retargeting with a box | yes | yes: `models/t1/t1_23dof_w_largebox.xml`, OMOMO/LAFAN/mocap joint maps |

Our T1 has 23 joints, so no released T1 weight runs on it as is, and no box-carrying weights are released for
either robot. The retargeted dataset is on Hugging Face (`omniretarget/OmniRetarget_Dataset`). Its page
describes G1 motions only, so T1 motions are retargeted by us.

Important for the trackers: in holosoma's box task the **policy sees only the robot's own sensors** (joint states, IMU)
and the reference motion. The box pose goes only to the critic during training. So the policy runs on the real robot
without any tracker, and the trackers are for **measuring** how far the real robot and box are from the reference.

### a. Test OmniRetarget's released weights (sim2real performance)

We have no G1, so the released G1 weights can only be tested in simulation, and no released weight runs on our real
T1. Task a therefore measures sim-to-sim transfer of their weights; the real-robot part of Problem 1 is tasks b and c.

1. Install holosoma's inference setup (`scripts/setup_inference.sh`) and run the G1 dancing WBT policy sim-to-sim in
   MuJoCo (`docs/workflows/sim-to-sim-wbt.md`), with and without extra disturbances (delay, gain and friction
   changes, shoves). That is our baseline for how robust their weights are.
2. Run their T1 locomotion policy (`loco/t1_29dof`) sim-to-sim the same way. It is for a 29-joint T1, so it can't run
   on our 23-joint robot; this only shows how their T1 training transfers between simulators.
3. Record per run: finished or fell, joint tracking error, largest lean, the same metrics as our own
   `core4d.py check`, so their policies and ours are judged the same way.

### b. Replicate OmniRetarget's single-agent object interaction on the T1

1. **Data.** Retarget OMOMO `largebox` clips (their demo, `robot_retarget.py --task-type object_interaction`) to the
   23-joint T1 with their `t1_23dof_w_largebox` model. Also retarget our CORE4D box clips the same way and compare the
   ball-to-box gap with GMR (`training/ball_gap.py`; it was written for the deleted two-robot clip library, so it needs a
   one-robot version that reads OmniRetarget's output).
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

## What we reuse from our own pipeline

- **The gates and the robot side.** `training/core4d.py` runs a motion through a MuJoCo check (one plain and 20
  disturbed runs, with the robot's own safety stops), a real-time rehearsal of the deploy program, packaging, the
  robot run with a 50 Hz log, and a sim-against-robot table (`compare`). Task c adds the box to these steps. Details
  and the gantry procedure: [training/SIM2REAL.md](training/SIM2REAL.md).
- **The starting policy for task b.** The general T1 policy it259000, fine-tuned on CORE4D (`training/policies/core4d_all/`),
  finished all 612 disturbed runs on 153 unseen motions in simulation and walks 93 % of the target distance. It has
  not run on the real robot yet.
- **Contact checks.** `training/ball_gap.py` measures how far the reference hand balls are from the box, and
  `training/t1_model.py` adds the ball collision spheres that Booster's URDF is missing.

## Order of work (to about 12 January 2027)

1. a: holosoma's released G1 and T1 weights sim-to-sim (first week).
2. In parallel: our single-T1 policy (no box) on the real T1 in the gantry, with the tracker on the trunk. This tests
   the tracker logging before the box is involved.
3. b: T1 + box retargeting with OmniRetarget, then training fine-tuned from it259000.
4. c: the box policy through the gates and onto the real T1.

## Open questions

- Which tracking system does the lab have (OptiTrack, Vicon, Vive...)?
