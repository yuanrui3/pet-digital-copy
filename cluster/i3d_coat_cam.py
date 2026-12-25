"""The photo laid over the new body, step 1: where the phone was (PROTOCOL_CAT.md, "The new body gets its coat"). CPU.
python i3d_coat_cam.py ROOT OUT   writes OUT/cam.json and OUT/cam_grid.jpg (the body from the fitted phone beside the photo, both with the photo's own grid)"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from i3d_rig import *
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rn
D, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True); z = np.load(D + "/experiments_c7/i3d/vox142.npz"); V, F = z["V"].astype(float), z["F"].astype(int); rgba = cv2.imread(D + "/experiments_c7/i3d/in/raw142.png", -1); S = rgba.shape[0]
PC = np.array(json.load(open(OUT + "/crop.json"))["centre"], float)    # the full picture's middle, in the cut-out's pixels
# view (az 0, el 8, 900 px, scale 1) -> photo cut-out pixel
# left out of the public copy (set on a creator's private footage or on a shape made from it). Fill in your own: PAIRS = dict(name=[(x, y) in the view, (x, y) in the photo], ...)
PAIRS = {}
R0 = rot(0, 8).numpy().astype(float); q = V @ R0.T; x, y = (q[:, 0] * 450 + 450), (450 - q[:, 1] * 450); names, P3, P2 = [], [], []
for k, (a, b) in PAIRS.items():
    d = np.hypot(x - a[0], y - a[1]); m = d < 6 if (d < 6).any() else d < d.min() + 2; i = np.where(m)[0]; i = i[np.argmax(q[i, 2])]; names.append(k); P3.append(V[i]); P2.append(b)
P3, P2 = np.array(P3), np.array(P2, float); body = np.array([k not in ("nose", "eyeR", "eyeL", "earR", "earL", "tailtip") for k in names])
def proj(p, P):  # p: rotation vector, camera shift, log focal; the camera looks along -z, y up
    q = Rn.from_rotvec(p[:3]).apply(P) + p[3:6]; f = np.exp(p[6]); return np.stack([PC[0] + f * q[:, 0] / -q[:, 2], PC[1] - f * q[:, 1] / -q[:, 2]], 1), -q[:, 2]
def fit(sel, p0, prior): r = least_squares(lambda p: np.concatenate([(proj(p, P3[sel])[0] - P2[sel]).ravel() / 10, (p[6] - np.log(prior)) / .1 * np.ones(1)]), p0, loss="soft_l1", max_nfev=600); return r.x, r.cost
best = min((fit(body, np.r_[Rn.from_euler("xy", [e, a], degrees=True).as_rotvec(), 0, 0, -3, np.log(1550)], 1550) for a in (-15, 0, 15) for e in (5, 20)), key=lambda t: t[1]); p = best[0]; e = np.linalg.norm(proj(p, P3)[0] - P2, axis=1)
Rb = Rn.from_rotvec(p[:3]).as_matrix(); cam = -Rb.T @ p[3:6]; print("focal %.0f px" % np.exp(p[6]), "phone at", cam.round(2), "distance %.2f m" % (np.linalg.norm(cam) * .31), "above level %.0f deg" % np.degrees(np.arcsin(cam[1] / np.linalg.norm(cam))), "round to the front %.0f deg" % np.degrees(np.arctan2(-cam[0], cam[2])))
for k, d, u in zip(names, e, proj(p, P3)[0]): print("%-10s off by %4.0f px, at %s" % (k, d, u.round()))
json.dump(dict(p=p.tolist(), centre=PC.tolist(), names=names, P3=P3.tolist(), P2=P2.tolist()), open(OUT + "/cam.json", "w"))
# the body drawn from that phone, shaded, beside the photo
dr = Drawer(V, F).pose(V); uv, d = proj(p, dr.p.numpy().astype(float)); n = dr.n.numpy() @ Rb.T; ij = np.floor(uv).astype(int); im = np.full((S, S, 3), 38, np.uint8); I = np.concatenate([ij, ij + [1, 0], ij + [0, 1], ij + 1]); dd, sh = np.tile(d, 4), np.tile(60 + 185 * np.clip(n @ [-.35, .55, .76], 0, 1), 4); ok = ((I >= 0) & (I < S)).all(1); I, dd, sh = I[ok], dd[ok], sh[ok]; o = np.argsort(-dd); im[I[o, 1], I[o, 0]] = sh[o][:, None]
ph = (rgba[..., :3] * (rgba[..., 3:] / 255.) + 90 * (1 - rgba[..., 3:] / 255.)).astype(np.uint8)
def grid(q):
    q = q.copy()
    for t in range(0, S, 50): c = (60, 200, 60) if t % 100 == 0 else (200, 120, 60); cv2.line(q, (t, 0), (t, S), c, 1); cv2.line(q, (0, t), (S, t), c, 1)
    for t in range(0, S, 100): cv2.putText(q, str(t), (t + 2, 374), 0, .5, (0, 255, 255), 1); cv2.putText(q, str(t), (2, t - 3), 0, .5, (0, 255, 255), 1)
    return q
edge = cv2.morphologyEx((rgba[..., 3] > 127).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0; a = im.copy(); a[edge] = (0, 160, 255); cv2.imwrite(OUT + "/cam_grid.jpg", np.vstack([grid(a)[360:1100], grid(ph)[360:1100]]), [1, 90])
