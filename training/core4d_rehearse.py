"""Rehearse a robot run without the robot: lindy_deploy.py itself, with a MuJoCo T1 in place of the real one.

    external/sim-venv/bin/python training/core4d_rehearse.py training/policies/NAME [--shove]

Everything `deploy` does on the robot runs here unchanged and in real time: the typed yes, X and A on the remote, the
modes, the separate policy process, the watchdog and the log. Only ROS 2 and the robot behind it are replaced, by the
stand-ins below. The simulated robot hangs in the gantry until the policy starts, facing away from the motion's heading.

It passes if the whole motion plays, the policy keeps 50 Hz and the robot ends in Walking mode. With --shove the robot
is pushed over halfway, and it passes if the watchdog puts it in Damping mode.
"""
import argparse
import builtins
import csv
import json
import math
import multiprocessing as mp
import sys
import time
import types
from pathlib import Path

import numpy as np

import core4d_sim  # first: the stock-arm model and booster_deploy's path
import core4d_feet
import lindy_deploy
import mujoco
import torch

DAMPING, PREPARE, WALKING, CUSTOM = 0, 1, 2, 3       # robot modes; Booster's numbers, as in booster_robot_controller.py
CHANGE_MODE, GET_STATUS = 2000, 2018                 # its RPC calls
START_YAW = 1.0          # rad between the robot's heading and the motion's
SHOVE_AT = 3.0           # s after the policy starts
SHOVE = 150.0            # N sideways on the trunk, until the run ends
MAX_STEP_MS = 21.0       # the policy's mean step; 20 is perfect


class FakeRobot:
    """A T1 that takes joint commands and reports its state, in real time. tick() is one physics step."""

    def __init__(self, policy: Path, motion: Path, shove: bool):
        torch.set_num_threads(1)    # a thread pool started here would hang the policy process, which is a fork of this one
        c = core4d_sim.MujocoController(lindy_deploy.make_task(policy, motion, None))
        self.model, self.data, self.shove = c.mj_model, c.mj_data, shove
        self.effort = c.robot.effort_limit.numpy()
        self.command = mp.Array("d", 3 * 23)         # q, kp, kd: the policy process writes it too
        self.policy_commands = mp.Value("i", 0)
        self.main_process = mp.current_process().pid
        self.mode, self.released_at = PREPARE, None
        self.next_tick = time.perf_counter()
        self.data.qpos[:7] = [0, 0, 1, math.cos(START_YAW / 2), 0, 0, math.sin(START_YAW / 2)]
        self.data.qvel[:] = 0
        mujoco.mj_kinematics(self.model, self.data)
        sole = min(self.data.body(b).xpos[2] for b in core4d_feet.FOOT_BODIES) - core4d_feet.sole_depth(self.model)
        self.data.qpos[2] -= sole
        self.gantry = self.data.qpos[:7].copy()

    def publish(self, low_cmd) -> None:
        m = low_cmd.motor_cmd
        self.command[:] = [x.q for x in m] + [x.kp for x in m] + [x.kd for x in m]
        if mp.current_process().pid != self.main_process:
            self.policy_commands.value += 1

    def tick(self):
        d = self.data
        if self.mode == CUSTOM:
            q, kp, kd = np.array(self.command[:]).reshape(3, 23)
            d.ctrl = np.clip(kp * (q - d.qpos[7:]) - kd * d.qvel[6:], -self.effort, self.effort)
            mujoco.mj_step(self.model, d)
        if self.policy_commands.value == 0:
            d.qpos[:7], d.qvel[:6] = self.gantry, 0
        elif self.released_at is None:
            self.released_at = d.time
        elif self.shove and d.time - self.released_at > SHOVE_AT:
            d.body("trunk").xfrc_applied[1] = SHOVE
        self.next_tick += self.model.opt.timestep
        time.sleep(max(0.0, self.next_tick - time.perf_counter()))
        return self.low_state()

    def low_state(self):
        d, (w, x, y, z) = self.data, self.data.qpos[3:7]
        roll, pitch, _ = core4d_sim.trunk_rpy(d.qpos[3:7])
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        motors = [types.SimpleNamespace(q=q, dq=dq, tau_est=t) for q, dq, t in zip(d.qpos[7:], d.qvel[6:], d.ctrl)]
        return types.SimpleNamespace(imu_state=types.SimpleNamespace(rpy=(roll, pitch, yaw), gyro=tuple(d.qvel[3:6])),
                                     motor_state_serial=motors)

    def rpc(self, request):
        if request.msg.api_id == CHANGE_MODE:
            self.mode = json.loads(request.msg.body)["mode"]
        elif request.msg.api_id != GET_STATUS:
            raise ValueError("unexpected robot call %d" % request.msg.api_id)
        reply = types.SimpleNamespace(msg=types.SimpleNamespace(status=0, body=json.dumps({"current_mode": self.mode})))
        return types.SimpleNamespace(result=lambda: reply)


def install_ros(robot: FakeRobot) -> None:
    """Stand-ins for rclpy, booster_interface and evdev, with only what booster_deploy uses."""

    class Node:
        def __init__(self, name):
            self.topics = {}

        def create_subscription(self, msg_type, topic, callback, qos):
            self.topics[topic] = callback

        def create_publisher(self, msg_type, topic, qos):
            return types.SimpleNamespace(publish=robot.publish, get_subscription_count=lambda: 1)

        def create_client(self, srv_type, name):
            return types.SimpleNamespace(wait_for_service=lambda timeout_sec: True, call_async=robot.rpc)

        def destroy_node(self):
            pass

    class Executor:
        def add_node(self, node):
            self.topics = node.topics

        def spin_once(self, timeout_sec):
            for topic, callback in self.topics.items():
                if topic == "/low_state":
                    callback(robot.tick())
                elif topic == "/remote_controller_state":
                    time.sleep(timeout_sec)
                    stick = dict.fromkeys(("lx", "ly", "rx", "hat_l", "hat_r", "hat_u", "hat_d"), 0)
                    callback(types.SimpleNamespace(x=robot.mode == PREPARE, a=robot.mode == CUSTOM, **stick))
                else:
                    raise ValueError("unexpected topic " + topic)

        def shutdown(self):
            pass

    def module(name, **members):
        sys.modules[name] = types.ModuleType(name)
        vars(sys.modules[name]).update(members)

    def message(name, **fields):
        return type(name, (), {"__init__": lambda self: self.__dict__.update({k: v() for k, v in fields.items()})})

    running = [False]
    module("rclpy", ok=lambda: running[0], init=lambda: running.__setitem__(0, True), create_node=Node,
           shutdown=lambda: running.__setitem__(0, False), spin_until_future_complete=lambda node, future: None)
    module("rclpy.executors", SingleThreadedExecutor=Executor, ExternalShutdownException=type("Shutdown", (Exception,), {}))
    module("rclpy.qos", QoSProfile=lambda **k: None, ReliabilityPolicy=types.SimpleNamespace(BEST_EFFORT=0, RELIABLE=1),
           HistoryPolicy=types.SimpleNamespace(KEEP_LAST=0))
    low_cmd = message("LowCmd", motor_cmd=list)
    low_cmd.CMD_TYPE_SERIAL = 1
    request = message("BoosterApiReqMsg")
    module("booster_interface")
    module("booster_interface.msg", BoosterApiReqMsg=request, LowState=message("LowState"), LowCmd=low_cmd,
           MotorCmd=message("MotorCmd"), RemoteControllerState=message("RemoteControllerState"))
    module("booster_interface.srv", RpcService=types.SimpleNamespace(Request=message("Request", msg=request)))
    codes = ("BTN_X", "BTN_A", "ABS_X", "ABS_Y", "ABS_Z", "EV_ABS", "EV_KEY")
    module("evdev", ecodes=types.SimpleNamespace(**{k: i for i, k in enumerate(codes)}), list_devices=list)


def main(folder: Path, shove: bool) -> bool:
    policy, motion = lindy_deploy.approved_policy(folder)
    robot = FakeRobot(policy, motion, shove)
    install_ros(robot)
    builtins.input = lambda: print("yes") or "yes"
    lindy_deploy.ROBOT_VENV = Path(sys.prefix)          # this venv has all but ROS 2, which is replaced
    lindy_deploy.RUNS = folder / "rehearsal"
    code = lindy_deploy.main([str(folder)])

    log = max(lindy_deploy.RUNS.glob("*.csv"))
    with open(log) as f:
        times = [float(row["time"]) for row in csv.DictReader(f)]
    step_ms = 1000 * float(np.diff(times).mean())
    print("\nrehearsal : %d policy steps, %.1f ms each on average, %.1f ms at worst; robot left in mode %d"
          % (len(times), step_ms, 1000 * float(np.diff(times).max()), robot.mode))
    passed = step_ms <= MAX_STEP_MS and ((code, robot.mode) == ((1, DAMPING) if shove else (0, WALKING)))
    if shove:
        lean = max(map(abs, core4d_sim.trunk_rpy(robot.data.qpos[3:7])))
        passed = passed and lean > lindy_deploy.TILT_LIMIT
    else:
        with np.load(motion) as m:
            passed = passed and len(times) >= len(m["joint_pos"])
    print("Result    : %s" % ("PASS" if passed else "FAIL"))
    return passed


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--shove", action="store_true", help="push the robot over, to see the watchdog stop it")
    a = ap.parse_args()
    sys.exit(0 if main(a.folder, a.shove) else 1)
