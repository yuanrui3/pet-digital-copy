"""Stage 2a: what the new body takes from the page cat's walk (PROTOCOL_CAT.md, "The new body walks, in plain grey"). CPU.
python i3d_walk_src.py ROOT OUT   ->  OUT/walk_src.npz: per stretch, 30 steps a second, room turned so y is up: middle of the hips and of the shoulders, facing, bend, head and tail angles, and when each paw is down"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import ndimage as nd
from feet_check import Page
from home2_transfer import read_blobs
D, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True); P = Page(D + "/experiments_feet/page"); g = D + "/experiments_gait/g12"; m = json.load(open(g + "/gait.json")); wr = read_blobs(g + "/gait.bin", m)["wrist"].astype(float); bn = np.load(g + "/gait_bones.npz")["bones"]
Jr = np.array(m["rest_joints"], float); CH = np.array(m["chains"]); print("rest joints (left, down, tailward)"); [print(i, j.round(3).tolist()) for i, j in enumerate(Jr)]
runs, off = [], 0
for t in P.tracks:
    n = len(t["bones"])
    if t["kind"] == "walk":
        if t["sub"] == "free": runs.append((t["name"], off, n, t["root"], t["H"]))
        off += n
best = []
for name, o, n, r, H in runs:  # stretch A by the written rule: net distance minus 0.5 m per 90 degrees turned, 8 s
    yaw = np.unwrap(np.arctan2(H[:, 0, 2], H[:, 2, 2]))
    for a in range(20, n - 81, 5): best.append((np.linalg.norm(r[a + 80, [0, 2]] - r[a, [0, 2]]) - .5 * np.degrees(np.abs(np.diff(yaw[a:a + 81])).sum()) / 90, name, a))
best.sort(reverse=True); print("stretch A candidates", [(round(b[0], 2), b[1], b[2]) for b in best[:4]]); pick = dict(A=(best[0][1], best[0][2]), B=("walk 1", 40)); out = {}
R = np.diag([1., -1, -1])  # room (y down) -> y up, still right-handed
for k, (name, a) in pick.items():
    _, o, n, r, H = next(q for q in runs if q[0] == name); pad = 15; s, e = max(a - pad, 0), min(a + 80 + pad, n - 1); T = bn[o + s:o + e + 1]; J = np.einsum("nbij,bj->nbi", T[..., :3], Jr) + T[..., 3]; W = np.einsum("nij,nbj->nbi", H[s:e + 1], J) + r[s:e + 1, None]
    w = (wr[o + s:o + e] + r[s:e][:, None, None]).reshape(-1, 4, 3); mv = np.linalg.norm(np.diff(w[..., [0, 2]], axis=0), axis=2) * 30; mv = np.vstack([mv, mv[-1:]]); y = -w[..., 1]
    base = np.stack([np.array([np.median(np.sort(y[max(i - 30, 0):i + 31, p])[:30]) for i in range(len(y))]) for p in range(4)], 1); up_ = (mv > .30) | ((mv > .12) & (y - base > .008)); down = np.ones_like(up_)
    for p in range(4):   # a swing: a run of quick or lifted steps, small gaps closed, at least 4 steps long
        q = nd.binary_closing(np.pad(up_[:, p], 3), np.ones(3))[3:-3]; l, c = nd.label(q)
        for i in range(1, c + 1):
            if (l == i).sum() >= 4: down[l == i, p] = False
    t10, t30 = np.arange(e - s + 1) / 10, np.arange((e - s) * 3) / 30; up = lambda q: np.stack([np.interp(t30, t10, q[:, j]) for j in range(q.shape[1])], 1)
    hips, shou = up(W[:, CH[2:, 0]].mean(1)) @ R, up(W[:, CH[:2, 0]].mean(1)) @ R; fwd = up(-H[s:e + 1, :, 2]) @ R; Jc = J
    ang = lambda u, v: np.degrees(np.arctan2(u[:, 0] * v[:, 2] - u[:, 2] * v[:, 0], u[:, 0] * v[:, 0] + u[:, 2] * v[:, 2]))
    out.update({k + "_hips": hips, k + "_shoulders": shou, k + "_fwd": fwd, k + "_down": down, k + "_wrist": w @ R, k + "_J": np.stack([up(Jc[:, j]) for j in range(25)], 1), k + "_headfwd": up(-T[:, 9, :, 2]), k + "_chestfwd": up(-T[:, 2, :, 2]), k + "_hipfwd": up(-T[:, 0, :, 2]), k + "_speed": mv, k + "_t0": pad / 10 if a >= pad else a / 10})
    lat = ((w @ R - hips[:, None]) * np.cross(np.array([0, 1., 0]), fwd)[:, None]).sum(-1); d = np.linalg.norm(np.diff(hips[:, [0, 2]], axis=0), axis=1)
    print(k, name, "from %.1f s" % (a / 10), "speed median %.2f m/s (10%% %.2f, 90%% %.2f)" % tuple(np.percentile(d * 30, [50, 10, 90])), "hips to shoulders %.3f m" % np.median(np.linalg.norm((hips - shou)[:, [0, 2]], axis=1)), "share of time down", down.mean(0).round(2), "side of each paw (+ left)", np.median(lat, 0).round(3))
    yw = lambda v: np.degrees(np.arctan2(-v[:, 0], -v[:, 2])); hf, cf, pf = out[k + "_headfwd"], out[k + "_chestfwd"], out[k + "_hipfwd"]; Jx = out[k + "_J"]; pc = lambda v: np.percentile(v, [5, 50, 95]).round(1).tolist()
    print("  angles 5/50/95%: hips yaw", pc(yw(pf)), "chest yaw", pc(yw(cf)), "head yaw", pc(yw(hf)), "head pitch (+ up)", pc(np.degrees(np.arcsin(-hf[:, 1] / np.linalg.norm(hf, axis=1)))), "tail yaw", pc(np.degrees(np.arctan2(Jx[:, 16, 0] - Jx[:, 12, 0], Jx[:, 16, 2] - Jx[:, 12, 2]))), "tail rise", pc(np.degrees(np.arctan2(-(Jx[:, 16, 1] - Jx[:, 12, 1]), np.hypot(Jx[:, 16, 0] - Jx[:, 12, 0], Jx[:, 16, 2] - Jx[:, 12, 2])))))
    for p in range(4):
        q = down[:, p].astype(int); L = np.where(np.diff(q) == 1)[0]; U = np.where(np.diff(q) == -1)[0]; print("  leg", p, "lifts", len(U), "swing s", np.round([(L[L > u][0] - u) / 30 for u in U if (L > u).any()], 2).tolist(), "step m", np.round([np.linalg.norm((w[min(L[L > u][0] + 2, len(w) - 1), p] - w[max(u - 1, 0), p])[[0, 2]]) for u in U if (L > u).any()], 2).tolist())
np.savez_compressed(OUT + "/walk_src.npz", rest=Jr, chains=CH, **out); print("SRC DONE")
