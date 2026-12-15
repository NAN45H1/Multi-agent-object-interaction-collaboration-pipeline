# Handout: T1 carries a box along a set path

*Status as of 15 December 2026. Problem 1, Sim2Real transfer (Duc Manh, Justus).*

## Goal

One real Booster T1 carries a box along a predefined path. Trackers on the box and on the T1 measure how closely
the robot and the box follow that path.

Our T1 has 23 joints and the stock forearm, which ends in a 3.1 cm ball instead of a hand. It can't grasp, so it
carries the box by squeezing it between the two balls.

## How

```
box-carry motion (OMOMO / CORE4D) -> OmniRetarget (holosoma) to the 23-joint T1 + box -> reference along the path
   -> train: T1 + box tracking policy, fine-tuned from our general policy it259000
   -> MuJoCo check with the box -> rehearse -> gantry -> free with a spotter -> tracker log vs reference
```

### 1. Reference motion along the path

- Retarget box-carrying clips with OmniRetarget's code, [holosoma](https://github.com/amazon-far/holosoma)
  (`robot_retarget.py --task-type object_interaction`, model `models/t1/t1_23dof_w_largebox.xml`). It keeps the
  hand-to-box contacts, which plain body retargeting (GMR) loses: in our earlier box work the reference hand balls
  often didn't touch the box.
- Build the path's reference by chaining the clip segments (walk carrying, turn, stop) and placing
  their root trajectory on the predefined path. Keep turns and speeds inside what the clips contain.
- Check every reference with `training/ball_gap.py` (ball-to-box gap; it needs a one-robot version that reads
  holosoma's output) and our own lean, height and joint-speed limits (`core4d_clean.py`). The lift from the floor
  needs a 60 to 90 deg bend, past the robot's 0.6 rad safety stop, so start with the box handed over at waist height.

### 2. Training

- One T1 and one box in simulation. The policy sees only the robot's own sensors and the reference, as in
  holosoma's box-tracking setup; the box pose goes only to the critic. So the policy needs no tracker to run.
- **Start from our general policy it259000** (already fine-tuned on CORE4D, `training/policies/core4d_all/`). It
  already walks and balances on this T1, so fine-tuning is likely faster and more robust than starting fresh. A
  from-scratch run alongside checks that.
- Randomize what the squeeze depends on: box mass, size and friction, plus our existing delay, gain, friction, mass,
  noise and shove ranges.
- **Staying on the path.** The policy can't sense its own position, so it drifts: without a box our policy walks
  93 % of the target distance. Two options, decided after the first runs: accept the drift and measure it, or feed
  the tracker's trunk position into the reference online so the robot steers back onto the path.

### 3. Real robot and trackers

- The lab has **OptiTrack**. Rigid-body marker sets on the box and on the T1's trunk, streamed live from Motive
  (NatNet) to the robot's ROS 2 network and logged at the robot's 50 Hz on the same clock as the robot's own log.
  The lab's Spot documentation already has an OptiTrack example (tracking Spot's gripper pose) to start from. Calibrate the tracker-to-trunk offset once with the robot standing still in its prepare pose.
- Order: our existing box-free policy in the gantry first, to test the tracker logging. Then the box policy through
  the same gates as our pipeline (MuJoCo check, rehearsal, gantry with a light empty box, free with a spotter).
- Measure: trunk and box distance from the path, box drops, and time with the balls on the box. Widen the
  randomization where the real runs fall outside it, and train again.

## What we reuse

- `training/core4d.py`: MuJoCo check, deploy rehearsal, packaging, the robot run with its log and safety stops, and
  the sim-against-robot table. Full guide: [training/SIM2REAL.md](training/SIM2REAL.md).
- `training/policies/core4d_all/`: the starting policy. In simulation it finished all 612 disturbed runs on 153
  unseen motions; it has not run on the real robot yet.
- `training/t1_model.py`: adds the hand-ball collision spheres that Booster's URDF is missing.

## Order of work (to about 12 January 2027)

1. Retarget box clips with holosoma and check the ball-to-box gaps.
2. In parallel: the box-free policy on the real T1 in the gantry, with the trunk tracker.
3. Build the path reference and train the box policy from it259000.
4. Box policy through the gates and onto the real T1 on the path.

## Open questions

- OptiTrack: how big is the capture area (it bounds the path), and which ROS 2 bridge does the lab's Spot example use?
- What is the path (length, turns), and the box (size, mass)?
