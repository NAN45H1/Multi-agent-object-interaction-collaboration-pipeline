"""One person of a CORE4D-Real sequence -> a raw T1 motion at 15 fps, through GMR's SMPL-X retargeting.

Called by `core4d.py data`; runs in the venv that has GMR and smplx:
    python training/core4d_retarget.py PERSON_DIR SMPLX_DIR OUT.npz      # PERSON_DIR holds CORE4D v2's result.npz

OUT.npz: rows (frames, 30), Booster's CSV layout, and upper_arms (frames, 2, 3), the person's left and right
shoulder-to-elbow directions, so core4d_clean.py can drop frames where GMR's arms went wrong.

Adapted from the box-carry work's core4d_to_t1.py, with one fix: CORE4D's world is y-up (the plane through the planted
feet is within 3 deg of y in all 9 sequences checked on 2026-12-12). That script guessed "up" from how the people
stand, which tilts the motion by up to 16 deg when they bend.
"""
import sys
from pathlib import Path

import numpy as np
import smplx
import torch
from general_motion_retargeting import GeneralMotionRetargeting as GMR
from scipy.spatial.transform import Rotation as R
from smplx.joint_names import JOINT_NAMES

HUMAN_HEIGHT = 1.8   # smplx_to_t1.json's human_height_assumption: GMR's scale factors then apply as written
Y_UP_TO_Z_UP = R.from_euler("x", 90, degrees=True)


def load_person(result: Path, smplx_dir: Path) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """(joint positions, joint axis-angles, parents), one row per frame, in CORE4D's world."""
    d = np.load(result)
    n = len(d["transl"])
    model = smplx.create(str(smplx_dir), "smplx", gender="neutral", use_pca=False, num_betas=10)
    zeros = {k: torch.zeros(n, s) for k, s in (("left_hand_pose", 45), ("right_hand_pose", 45), ("jaw_pose", 3),
                                               ("leye_pose", 3), ("reye_pose", 3), ("expression", 10))}
    out = model(betas=torch.tensor(d["betas"].mean(axis=0, keepdims=True)).float(),
                global_orient=torch.tensor(d["global_orient"]).float(),
                body_pose=torch.tensor(d["body_pose"].reshape(n, 63)).float(),
                transl=torch.tensor(d["transl"]).float(), return_full_pose=True, **zeros)
    return out.joints.detach().numpy(), out.full_pose.detach().numpy().reshape(n, -1, 3), model.parents.tolist()


def gmr_frame(joints: np.ndarray, pose: np.ndarray, parents: list[int]) -> dict:
    """GMR's human data for one frame: {joint: (position, quaternion w x y z)}, z up."""
    rots: list[R] = []
    frame = {}
    for i, name in enumerate(JOINT_NAMES[: len(parents)]):
        local = R.from_rotvec(pose[i])
        rots.append(local if i == 0 else rots[parents[i]] * local)
        frame[name] = (Y_UP_TO_Z_UP.apply(joints[i]), (Y_UP_TO_Z_UP * rots[i]).as_quat(scalar_first=True))
    return frame


def main(person_dir: str, smplx_dir: str, out: str) -> None:
    joints, pose, parents = load_person(Path(person_dir) / "result.npz", Path(smplx_dir))
    gmr = GMR(src_human="smplx", tgt_robot="booster_t1", actual_human_height=HUMAN_HEIGHT, verbose=False)
    q = np.array([gmr.retarget(gmr_frame(j, p, parents)) for j, p in zip(joints, pose)])
    if q.shape[1] != 30:
        raise ValueError("GMR booster_t1 gave %d joints, expected 23" % (q.shape[1] - 7))
    arms = np.stack([joints[:, JOINT_NAMES.index(s + "_elbow")] - joints[:, JOINT_NAMES.index(s + "_shoulder")]
                     for s in ("left", "right")], axis=1)
    np.savez(out, rows=q[:, [0, 1, 2, 4, 5, 6, 3, *range(7, 30)]],
             upper_arms=Y_UP_TO_Z_UP.apply(arms.reshape(-1, 3)).reshape(-1, 2, 3))
    print("retargeted %d frames -> %s" % (len(q), out))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
