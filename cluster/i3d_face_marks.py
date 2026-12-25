"""The cat's own face in 3D, from marks read by hand in seven frames (PROTOCOL_CAT.md, "The head gets the cat's own face"). CPU, private.
python i3d_face_marks.py ROOT OUT   one symmetric rigid face, a pose for each frame, the phone's focal length as fitted to the body; writes OUT/face3d.json
python i3d_face_marks.py ROOT OUT LEN   the same with the distance from the eyes to the nose given, in eye spacings (the marks alone leave it open), started from OUT/face3d.json; writes OUT/face3d_LEN.json"""
import sys, json, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rn
D, OUT = sys.argv[1:3]; cam = json.load(open(D + "/experiments_c7/i3d/coat/cam.json")); FOC = np.exp(cam["p"][6]); PC = np.array([960., 540.])
# marks in the cut's own pixels, twice the frame's size; the cut's corner first. R is the cat's right (the picture's left). o, i, t, b, c: the eye's outer corner and tear duct, top, bottom, middle
# left out of the public copy (set on a creator's private footage or on a shape made from it). Fill in your own: M = {frame: dict(at=(x, y), eRo=(x, y), eRi=(x, y), ...)}
M = {}
PAIR, MID = ["eo", "ei", "et", "eb", "ec", "w", "t", "bi", "bo"], ["nb", "mo"]; FR = list(M); SW = dict(t=.12, bi=.15, bo=.15, w=.8, mo=.6)   # ears turn on the head, so they count less
G0 = dict(eo=[.75, 0, .0], ei=[.28, -.03, .12], et=[.5, .17, .1], eb=[.5, -.17, .1], ec=[.5, 0, .1], w=[.16, -.6, .4], t=[1.15, 1.75, -.7], bi=[.6, 1.1, -.5], bo=[1.2, .6, -.6], nb=[-.72, .42], mo=[-.9, .36])
obs = []
for f in FR:
    for k, q in M[f].items():
        if k == "at": continue
        if k in MID: name, s = k, 0
        else: L = "L" in k; s = 1 if L else -1; name = k.replace("L", "").replace("R", "")
        obs.append((FR.index(f), name, s, *(np.array(M[f]["at"]) + np.array(q) / 2.)))
def pts(x): g = {k: x[3 * i:3 * i + 3] for i, k in enumerate(PAIR)}; n = 3 * len(PAIR); g.update({k: np.r_[0, x[n + 2 * i:n + 2 * i + 2]] for i, k in enumerate(MID)}); return g
nX = 3 * len(PAIR) + 2 * len(MID); x0 = np.concatenate([np.array(G0[k], float) for k in PAIR + MID])
def proj(pose, P): q = Rn.from_rotvec(pose[:3]).apply(P) + [pose[3], pose[4], -np.exp(pose[5])]; return np.stack([PC[0] + FOC * q[:, 0] / -q[:, 2], PC[1] - FOC * q[:, 1] / -q[:, 2]], 1)
def P3(x): g = pts(x); return np.array([g[n] * [s if s else 1, 1, 1] for _, n, s, _, _ in obs])
ix = np.array([o[0] for o in obs]); uv = np.array([o[3:] for o in obs], float); sw = np.array([SW.get(o[1], 1.) for o in obs])
def res(z, full=False):
    x, po = z[:nX], z[nX:].reshape(-1, 6); X = P3(x); r = np.zeros_like(uv)
    for f in range(len(FR)): m = ix == f; r[m] = proj(po[f], X[m]) - uv[m]
    if full: return r
    g = pts(x); return np.r_[(r * sw[:, None]).ravel() / 2., (x - x0) / .8, (g["ec"][0] - .5) / .001, (g["ec"][1]) / .001, (g["ec"][2]) / .001]
if len(sys.argv) > 3:
    LEN = float(sys.argv[3]); J = json.load(open(OUT + "/face3d.json")); z = np.r_[np.concatenate([J["face"][k] if k in PAIR else J["face"][k][1:] for k in PAIR + MID]), np.concatenate([J["poses"][str(f)] for f in FR])]; i = 3 * len(PAIR); dirn = np.arctan2(z[i + 1], -z[i]); z[i:i + 2] *= LEN / np.hypot(*z[i:i + 2])
    r = least_squares(lambda z: np.r_[res(z), (np.hypot(z[i], z[i + 1]) - LEN) / .005, (np.arctan2(z[i + 1], -z[i]) - dirn) / .017], z, loss="soft_l1", max_nfev=200); z = r.x; e = np.linalg.norm(res(z, True), axis=1); print("eyes to nose %.2f: marks off %.2f px median (all), %.2f without the ears; cost %.1f" % (LEN, np.median(e), np.median(e[sw >= .6]), r.cost)); po = z[nX:].reshape(-1, 6)
    for f in range(len(FR)): print("raw %3d" % FR[f], "roll, pitch, yaw", Rn.from_rotvec(po[f, :3]).as_euler("ZXY", degrees=True).round(0))
    json.dump(dict(J, face={k: v.tolist() for k, v in pts(z[:nX]).items()}, poses={str(f): p.tolist() for f, p in zip(FR, po)}), open(OUT + "/face3d_%s.json" % sys.argv[3], "w")); sys.exit()
best = None; rng = np.random.default_rng(0); costs = []
def start(pit, yaw):
    po = []
    for f, a, b in zip(FR, pit, yaw):
        m = M[f]; e = (np.array(m["eLc"]) - np.array(m["eRc"])) / 2.; roll = -np.arctan2(e[1], e[0]); d = FOC / np.linalg.norm(e); c = np.array(m["at"]) + (np.array(m["eLc"]) + np.array(m["eRc"])) / 4.; R = Rn.from_euler("z", roll) * Rn.from_euler("x", a, degrees=True) * Rn.from_euler("y", b, degrees=True); po.append(np.r_[R.as_rotvec(), (c[0] - PC[0]) * d / FOC, -(c[1] - PC[1]) * d / FOC, np.log(d)])
    return np.r_[x0, np.concatenate(po)]
for t in range(10):   # many starts: seen from a little above to far above, turned either way
    r = least_squares(res, start(rng.uniform(-30, 60, len(FR)), rng.uniform(-30, 30, len(FR))), loss="soft_l1", max_nfev=120); costs.append(round(r.cost, 1)); best = r if best is None or r.cost < best.cost else best
best = least_squares(res, best.x, loss="soft_l1", max_nfev=400); print("costs from 14 starts", sorted(costs), "kept %.1f" % best.cost)
z = best.x; R = np.linalg.norm(res(z, True), axis=1); g = pts(z[:nX]); po = z[nX:].reshape(-1, 6); print("marks off by (frame px): median %.1f, 90%% %.1f; without the ears median %.1f" % (np.median(R), np.percentile(R, 90), np.median(R[sw >= .6])))
for f in range(len(FR)): e = Rn.from_rotvec(po[f, :3]).as_euler("ZXY", degrees=True); print("raw %3d" % FR[f], "roll, pitch, yaw", e.round(0), "distance %.1f eye spacings" % np.exp(po[f, 5]), "off %.1f" % np.median(R[ix == f]))
print("off by, mark by mark:"); [print("  %-3s" % n, {FR[f]: int(R[(ix == f) & (np.array([o[1] for o in obs]) == n)].max().round()) for f in range(len(FR)) if ((ix == f) & (np.array([o[1] for o in obs]) == n)).any()}) for n in PAIR + MID]
print("the cat's face, in eye spacings (sideways, up, forward):")
for k, v in g.items(): print("  %-3s %s" % (k, v.round(2)))
J = np.linalg.svd(best.jac[:, :], compute_uv=False); cov = np.linalg.pinv(best.jac.T @ best.jac); sd = np.sqrt(np.diag(cov))[:nX]; print("uncertainty of nose and eye marks", {k: sd[3 * i:3 * i + 3].round(2).tolist() for i, k in enumerate(PAIR) if k[0] in "ew"}, sd[-4:].round(2).tolist())
json.dump(dict(face={k: v.tolist() for k, v in g.items()}, poses={str(f): p.tolist() for f, p in zip(FR, po)}, focal=float(FOC), centre=PC.tolist(), marks={str(f): {k: (np.array(M[f]["at"]) + np.array(v) / 2.).tolist() for k, v in M[f].items() if k != "at"} for f in FR}), open(OUT + "/face3d.json", "w"))
