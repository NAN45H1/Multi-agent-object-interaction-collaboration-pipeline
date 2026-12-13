"""The sim2real pipeline: any CORE4D clip -> a policy that runs on the real T1. One command per stage (SIM2REAL.md).

On the training PC, from the repo root:
    python3 training/core4d.py prepare 20231018/039 1          # person 1: the four stages below in one go
or one by one:
    python3 training/core4d.py data 20231018/039 1             # -> training/motions/core4d_20231018_039_p1.npz
    python3 training/core4d.py check core4d_20231018_039_p1    # pass/fail, check.mp4, sim_log.csv
    python3 training/core4d.py rehearse core4d_20231018_039_p1 # the deploy command against a simulated robot
    python3 training/core4d.py pack core4d_20231018_039_p1     # -> training/robot/core4d_20231018_039_p1.tar.gz
Once, to make the policy that `check` uses for every clip:
    python3 training/core4d.py library                         # every usable clip; a tenth is held out as a test
    python3 training/core4d.py train
    python3 training/core4d.py exam                            # the policy on the held-out clips
On the robot:
    python3 training/core4d.py deploy core4d_20231018_039_p1 --seconds 3
Back on the training PC, with the log `deploy` wrote:
    python3 training/core4d.py compare core4d_20231018_039_p1 training/runs/<run>.csv

Everything uses the T1 with its original forearms and hand balls (lindy_stock.py's "stock" model).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRAINING = REPO / "training"
SIM_PYTHON = REPO / "external" / "sim-venv" / "bin" / "python"
BASE = TRAINING / "policies" / "core4d_base"               # the general policy's full checkpoint and info.json
TRAIN_STEPS = 15_000_000_000                               # on top of the base policy; about 6 h on the RTX 5090
LIBRARY, HELD_OUT = "core4d_all", "core4d_heldout"         # motion folders; the policy is named after LIBRARY
HOLD_OUT_EVERY = 10                                        # every 10th sequence, both people
LIBRARY_WORKERS = 24
UNUSABLE = 3                                               # core4d_sim.py clean's exit code for a clip with too little left


def data_home() -> Path:
    """Holds venvs/gmr, data/CORE4D (CORE4D-Real v2: <date>/<take>/person_{1,2}/result.npz) and data/smplx/models."""
    if "CORE4D_HOME" not in os.environ:
        raise SystemExit("Set CORE4D_HOME to the folder with venvs/gmr, data/CORE4D and data/smplx (see SIM2REAL.md)")
    return Path(os.environ["CORE4D_HOME"])


def run(*cmd: str | Path) -> None:
    if subprocess.call([str(c) for c in cmd], cwd=REPO) != 0:
        raise SystemExit(1)


def data_commands(person: Path, folder: Path) -> tuple[list[str], list[str]]:
    """The retarget and the clean command for one CORE4D person folder; the motion goes into `folder`."""
    name = "core4d_%s_%s_p%s.npz" % (person.parts[-3], person.parts[-2], person.name.removeprefix("person_"))
    raw = TRAINING / "motions" / "core4d_raw" / name
    raw.parent.mkdir(parents=True, exist_ok=True)
    return ([str(c) for c in (data_home() / "venvs" / "gmr" / "bin" / "python", TRAINING / "core4d_retarget.py",
                              person, data_home() / "data" / "smplx" / "models", raw)],
            [str(c) for c in (SIM_PYTHON, TRAINING / "core4d_sim.py", "clean", raw, folder / name)])


def data(args: argparse.Namespace) -> None:
    for command in data_commands(data_home() / "data" / "CORE4D" / args.sequence / ("person_%d" % args.person), TRAINING / "motions"):
        run(*command)


def library_clip(person: Path, folder: Path) -> bool:
    """Make one motion of the library. False if too little of the clip is usable."""
    env = os.environ | {"OMP_NUM_THREADS": "1"}
    retarget, clean = data_commands(person, folder)
    subprocess.run(retarget, cwd=REPO, env=env, check=True, capture_output=True, text=True)
    code = subprocess.run(clean, cwd=REPO, env=env, capture_output=True, text=True)
    if code.returncode not in (0, UNUSABLE):
        raise RuntimeError("cleaning %s failed:\n%s" % (person, code.stderr))
    return code.returncode == 0


def library(args: argparse.Namespace) -> None:
    persons = sorted(p.parent for p in (data_home() / "data" / "CORE4D").glob("*/*/person_[12]/result.npz"))
    sequences = sorted({p.parent for p in persons})
    held_out = set(sequences[::HOLD_OUT_EVERY])
    folders = {name: TRAINING / "motions" / name for name in (LIBRARY, HELD_OUT)}
    for folder in folders.values():
        folder.mkdir()
    jobs = [(p, folders[HELD_OUT if p.parent in held_out else LIBRARY]) for p in persons]
    with ThreadPoolExecutor(LIBRARY_WORKERS) as pool:
        usable = list(pool.map(lambda job: library_clip(*job), jobs))
    print("%d of %d clips usable: %d to train on, %d held out" % (
        sum(usable), len(jobs), *(len(list(f.glob("*.npz"))) for f in folders.values())))


def export(policy: str) -> None:
    run(sys.executable, TRAINING / "lindy_stock.py", "stock", "lindy_gpu_train.py", "export", policy)


def train(args: argparse.Namespace) -> None:
    steps = json.loads((BASE / "info.json").read_text())["env_steps"] + args.steps
    run(sys.executable, TRAINING / "lindy_stock.py", "stock", "lindy_gpu_train.py", "train", args.name, "--plan", "--resume",
        "--start-from", BASE / "model.pt", "--envs", "16384", "--steps", str(steps),
        "--desired-kl", "0.004", "--max-lr", "1e-4", "--entropy", "0.002")


def check(args: argparse.Namespace) -> None:
    export(args.policy)
    folder = TRAINING / "policies" / args.name
    if args.policy != args.name:
        folder.mkdir(exist_ok=True)
        for f in ("policy.pt", "info.json"):
            shutil.copyfile(TRAINING / "policies" / args.policy / f, folder / f)
        shutil.copyfile(TRAINING / "motions" / (args.name + ".npz"), folder / "motion.npz")
    os.environ["MUJOCO_GL"] = "egl"
    run(SIM_PYTHON, TRAINING / "core4d_sim.py", "check", folder)


def rehearse(args: argparse.Namespace) -> None:
    for shove in ([], ["--shove"]):
        run(SIM_PYTHON, TRAINING / "core4d_rehearse.py", TRAINING / "policies" / args.name, *shove)


def pack(args: argparse.Namespace) -> None:
    """Everything the robot needs, in one file that unpacks to training/."""
    folder = TRAINING / "policies" / args.name
    files = [*sorted(TRAINING.glob("*.py")), TRAINING / "SIM2REAL.md",
             *(folder / f for f in ("policy.pt", "info.json", "motion.npz", "check.json"))]
    out = TRAINING / "robot" / (args.name + ".tar.gz")
    out.parent.mkdir(exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        for f in files:
            tar.add(f, f.relative_to(REPO))
    print("For the robot: %s" % out)


def prepare(args: argparse.Namespace) -> None:
    args.name = "core4d_%s_p%d" % (args.sequence.replace("/", "_"), args.person)
    for stage in (data, check, rehearse, pack):
        stage(args)


def exam(args: argparse.Namespace) -> None:
    export(args.policy)
    run(SIM_PYTHON, TRAINING / "core4d_sim.py", "exam", TRAINING / "policies" / args.policy, TRAINING / "motions" / HELD_OUT)


def deploy(args: argparse.Namespace) -> None:
    seconds = ["--seconds", str(args.seconds)] if args.seconds else []
    run(sys.executable, TRAINING / "lindy_deploy.py", TRAINING / "policies" / args.name, *seconds)


def compare(args: argparse.Namespace) -> None:
    run(SIM_PYTHON, TRAINING / "core4d_compare.py", TRAINING / "policies" / args.name / "sim_log.csv", args.log)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    d = sub.add_parser("data", help="retarget one person of a clip to the T1 and cut out what it can't safely do")
    d.add_argument("sequence", help="CORE4D sequence, e.g. 20231018/039")
    d.add_argument("person", type=int, choices=(1, 2))
    d.set_defaults(func=data)
    p = sub.add_parser("prepare", help="data, check, rehearse and pack for one person of a clip; stops at the first failure")
    p.add_argument("sequence", help="CORE4D sequence, e.g. 20231018/039")
    p.add_argument("person", type=int, choices=(1, 2))
    p.add_argument("--policy", default=LIBRARY, help="the trained policy that plays it (default: the library's)")
    p.set_defaults(func=prepare)
    lib = sub.add_parser("library", help="do `data` for every CORE4D clip, and hold some sequences out")
    lib.set_defaults(func=library)
    t = sub.add_parser("train", help="fine-tune the general policy, with sim2real randomization")
    t.add_argument("name", nargs="?", default=LIBRARY, help="a motion, or a folder of them (default: the library)")
    t.add_argument("--steps", type=int, default=TRAIN_STEPS)
    t.set_defaults(func=train)
    c = sub.add_parser("check", help="the gate: export, run in booster_deploy's MuJoCo, pass/fail and video")
    c.add_argument("name", help="the motion")
    c.add_argument("--policy", default=LIBRARY, help="the trained policy that plays it (default: the library's)")
    c.set_defaults(func=check)
    h = sub.add_parser("rehearse", help="the deploy command against a simulated robot: one normal run, one push-over")
    h.add_argument("name")
    h.set_defaults(func=rehearse)
    k = sub.add_parser("pack", help="one file with all the robot needs to deploy a checked policy")
    k.add_argument("name")
    k.set_defaults(func=pack)
    x = sub.add_parser("exam", help="how well a policy does on the held-out clips")
    x.add_argument("--policy", default=LIBRARY)
    x.set_defaults(func=exam)
    r = sub.add_parser("deploy", help="run a checked policy on the real T1 and log it (on the robot)")
    r.add_argument("name")
    r.add_argument("--seconds", type=float, help="play only the first SECONDS")
    r.set_defaults(func=deploy)
    m = sub.add_parser("compare", help="a robot log against the simulated run")
    m.add_argument("name")
    m.add_argument("log", type=Path)
    m.set_defaults(func=compare)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
