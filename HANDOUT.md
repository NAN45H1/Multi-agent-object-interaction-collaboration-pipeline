# Handout: Problem 1, Sim2Real transfer (Duc Manh, Justus)

*Status as of 15 December 2026.*

## Goal

- **a.** Try the weights provided in OmniRetarget to test their sim2real performance.
- **b.** Replicate OmniRetarget's single-agent object interaction:
  - i. Put a tracker on an object (for example a box).
  - ii. Put a tracker on the Booster T1.
  - iii. Track the Booster and object pose.
- **c.** Test the object-interaction sim2real pipeline: the T1 carries a box along a predefined path.

Robot: one Booster T1 with 23 joints and the stock forearm, which ends in a 3.1 cm ball instead of a hand. It can't
grasp, so it carries the box by squeezing it between the two balls. Tracking: the lab's OptiTrack.

OmniRetarget's code is released as [holosoma](https://github.com/amazon-far/holosoma) (Amazon FAR), checked on
15 Dec 2026 at commit `73073bd`.

## a. OmniRetarget's released weights

What holosoma releases for the T1:

- **Tracking weights (whole body, or with a box):** none. Holosoma says "Booster T1 is not supported for WBT yet".
- **Walking (velocity) weights:** `loco/t1_29dof/ppo_t1_29dof.onnx` and `fastsac_t1_29dof.onnx`, for a 29-joint T1
  (waist + wrists). Our T1 has 23 joints, so they can't run on it as is.

So their weights can only be tested in simulation:

1. Install holosoma's inference setup (`scripts/setup_inference.sh`) and run the T1 walking policy sim-to-sim in
   MuJoCo (`docs/workflows/sim-to-sim-locomotion.md`), plain and with extra disturbances (delay, gain and friction
   changes, shoves).
2. Score it with the same measures as our own `core4d.py check`: finished or fell, joint error, largest lean.
3. Report it as a finding: no released OmniRetarget weight runs on a 23-joint T1, so sim2real of their method is
   tested through b and c, with weights we train in their setup.

## b. Single-agent object interaction with trackers

**Motions.** Retarget box-carrying clips (OMOMO, CORE4D) to our T1 with holosoma
(`robot_retarget.py --task-type object_interaction`, model `models/t1/t1_23dof_w_largebox.xml`). It keeps the
hand-to-box contacts, which plain body retargeting (GMR) loses: in our earlier box work the reference hand balls
often didn't touch the box. Check each motion with `training/ball_gap.py` (ball-to-box gap; needs a one-robot
version that reads holosoma's output) and our lean, height and joint-speed limits (`core4d_clean.py`). Lifting from
the floor needs a 60 to 90 deg bend, past the robot's 0.6 rad safety stop, so the box is handed over at waist height.

**Training.** One T1 and one box in simulation, as in holosoma's box-tracking setup: the policy sees only the robot's
own sensors and the reference, and the box pose goes only to the critic.
- **Start from our general policy it259000** (already fine-tuned on CORE4D, `training/policies/core4d_all/`). It
  already walks and balances on this T1, so fine-tuning is likely faster and more robust than starting fresh. A
  from-scratch run alongside checks that.
- Randomize what the squeeze depends on (box mass, size, friction), plus our existing delay, gain, friction, mass,
  noise and shove ranges.

**Trackers (OptiTrack).**
- i. A rigid-body marker set on the box.
- ii. A rigid-body marker set on the T1's trunk.
- iii. Stream both poses live from Motive (NatNet) to the robot's ROS 2 network and log them at the robot's 50 Hz,
  on the same clock as the robot's own log. Calibrate the trunk marker offset once with the robot standing still in
  its prepare pose. The lab's Spot documentation has an OptiTrack example (Spot's gripper pose) to start from, and
  holosoma can already read a robot's position from motion capture over ROS 2.

Test the tracker logging first with our existing box-free policy on the real T1 in the gantry.

## c. Box carried along a predefined path

1. **Path reference.** Chain clip segments (walk carrying, turn, stop) and place their root trajectory on the path.
   Keep turns and speeds within what the clips contain. Suggested start: 3 m straight, then add one 90 deg turn.
   The whole path must fit inside the OptiTrack area.
2. **Staying on the path.** The policy can't sense its own position, so it drifts: without a box our policy walks
   93 % of the target distance. The OptiTrack trunk pose, streamed live, can shift the reference so the robot steers
   back onto the path.
3. **Gates**, the same as our existing pipeline (`training/core4d.py`, guide in
   [training/SIM2REAL.md](training/SIM2REAL.md)): MuJoCo check with the box (plain + disturbed runs) -> real-time
   rehearsal of the deploy program -> gantry with a light empty box -> free with a spotter.
4. **Measure:** trunk and box distance from the path, box drops, and time with the balls on the box. Compare with
   simulation, widen the randomization where the real runs fall outside it, and train again.

## Order of work (to about 12 January 2027)

1. a in simulation, and b's retargeting with the ball-to-box gap check (first week; no robot needed).
2. b's trackers: OptiTrack logging with the box-free policy on the real T1 in the gantry.
3. Train the box policy from it259000.
4. c: the path reference, the gates, then the real T1 on the path.

## Open questions

- How big is the OptiTrack area, and which ROS 2 bridge does the lab's Spot example use?
- What is the path (length, turns), and the box (size, mass)?
