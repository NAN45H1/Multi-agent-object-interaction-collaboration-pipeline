"""Ball-to-box-surface gap in the reference clips (numpy only). Ball centre = elbow_yaw_link pose * offset (0, +-0.216, 0), radius 0.031. Gap = ball surface to box surface (negative = inside). Stats over reference-contact frames."""
import sys
import numpy as np
R_BALL = 0.031
OFFSET = {"left_elbow_yaw_link": np.array([0.0, 0.216, 0.0]), "right_elbow_yaw_link": np.array([0.0, -0.216, 0.0])}
def rot(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], -1),
                     np.stack([2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], -1),
                     np.stack([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1)], -2)
def box_sdf(p, half):
    d = np.abs(p) - half
    return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0)
lib = sys.argv[1]
obj = np.load(lib + "/object.npz")
start, names, sizes = obj["clip_start"], obj["clip_names"], obj["size"]
Rb = rot(obj["quat_w"])
allg = []
print("clip  contact%  median gap cm (A-L A-R B-L B-R)  share |gap|<2cm")
for k, name in enumerate(names):
    s, e = start[k], start[k + 1]
    gaps = []
    for robot in "ab":
        m = np.load("%s/%s.npz" % (lib, robot))
        bn = list(m["body_names"])
        for link in ("left_elbow_yaw_link", "right_elbow_yaw_link"):
            i = bn.index(link)
            c = m["body_pos_w"][s:e, i] + np.einsum("nij,j->ni", rot(m["body_quat_w"][s:e, i]), OFFSET[link])
            pb = np.einsum("nji,nj->ni", Rb[s:e], c - obj["pos_w"][s:e])
            gaps.append(box_sdf(pb, sizes[k] / 2) - R_BALL)
    gaps = np.stack(gaps, -1)
    con = obj["contact"][s:e]
    g = gaps[con] if con.any() else np.zeros(0)
    allg.append(g)
    med = [np.median(gaps[con[:, j], j]) * 100 if con[:, j].any() else np.nan for j in range(4)]
    print("%-16s %5.0f%%  %s  %4.0f%%" % (name, 100 * con.mean(), " ".join("%6.1f" % x for x in med), 100 * (np.abs(g) < 0.02).mean() if g.size else np.nan))
g = np.concatenate(allg)
print("ALL: median %.1f cm, p10 %.1f, p90 %.1f, |gap|<2cm %.0f%%, <5cm %.0f%%" % (np.median(g)*100, np.percentile(g, 10)*100, np.percentile(g, 90)*100, 100*(np.abs(g) < .02).mean(), 100*(np.abs(g) < .05).mean()))
