"""R0 on the Body tab cat (C1, the 12-second close-up reconstruction; PROTOCOL_CAT.md, "Re-rig result: R0 fails"): does
its mesh have real legs? Same test and pass heights as r0_slices.py, on each of its 92 posed frames (it has no rest
mesh on the page), turned so its "down" is +y; head at -z.
Per frame:
  - seam copies welded first (as for the home cat);
  - legs: the 4 leg outlines at 2.5 cm up (4 cm in the first run, where crossing legs touched) (perimeter >= 2 cm), split front / hind by z; shoulders and hips taken at
    their mean z (front_z, hind_z), L = hind_z - front_z;
  - withers = back top (|x - midline| < 3 cm) at front_z + 0.21 L (the home cat's 6 cm behind the shoulders, scaled by
    its L of 0.28 m); hip height at hind_z;
  - pass heights: elbow 0.40 x withers, knee 0.45 x hip (as fixed for the home cat);
  - front pair separate from the height where both appear (>= 1.5 cm) continuously up to the elbow height; same for
    the hind pair and the knee.
Writes rerig/out/r0_c1.json; prints a summary over frames."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
meta, B = cm.blobs("cat")
lo, hi = np.array(meta["lo"]), np.array(meta["hi"])
PP = lo + np.array(B["pos"], dtype=np.float64) / 65535 * (hi - lo)
F0 = np.array(B["faces"], dtype=np.int64)
d = np.array(meta["down"]); d /= np.linalg.norm(d)
yv = np.array([0, 1.0, 0]); v = np.cross(d, yv); c = d @ yv; s = np.linalg.norm(v)
K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
R = np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def outlines(P, F, floor, h):
    """closed outlines (perimeter >= 2 cm) of the slice h above the floor -> [(perimeter, centroid (x, z))]"""
    y = floor - h
    dd = P[:, 1] - y
    sg = np.sign(dd); sg[sg == 0] = 1
    cut = ~((sg[F] == sg[F][:, :1]).all(1))
    par = {}

    def find(k):
        while par.setdefault(k, k) != k:
            par[k] = par[par[k]]; k = par[k]
        return k
    segs = []
    for f in F[cut]:
        pts = []
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            if sg[a] != sg[b]:
                t = dd[a] / (dd[a] - dd[b])
                pts.append(((min(a, b), max(a, b)), P[a] + t * (P[b] - P[a])))
        if len(pts) == 2:
            segs.append(pts)
            r1, r2 = find(pts[0][0]), find(pts[1][0])
            if r1 != r2:
                par[r1] = r2
    comp = {}
    for (k1, p1), (k2, p2) in segs:
        cc = comp.setdefault(find(k1), [0.0, []])
        cc[0] += float(np.linalg.norm(p1 - p2)); cc[1] += [p1, p2]
    return [(L_, np.array(q)[:, [0, 2]].mean(0)) for L_, q in comp.values() if L_ >= 0.02]


def frame(P, F):
    floor = P[:, 1].max()
    rep, _ = cm.weld(P, tol=1e-6)
    F = rep[F]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    legs = outlines(P, F, floor, 0.025)
    if len(legs) != 4:
        return {"legs_at_2_5cm": len(legs)}
    zs = sorted(c[1] for _, c in legs)
    front_z, hind_z = np.mean(zs[:2]), np.mean(zs[2:])
    split = (front_z + hind_z) / 2; L = hind_z - front_z
    mid = np.median(P[:, 0])

    def back_top(z0, half=0.015):
        m = (np.abs(P[:, 2] - z0) < half) & (np.abs(P[:, 0] - mid) < 0.03)
        return P[m, 1].min()
    withers = floor - back_top(front_z + 0.21 * L); hip = floor - back_top(hind_z)
    need = {"front": 0.40 * withers, "hind": 0.45 * hip}
    hs = np.arange(0.015, 0.30, 0.005)
    cnt = {"front": [], "hind": []}
    for h in hs:
        o = outlines(P, F, floor, h)
        cnt["front"].append(sum(c[1] < split for _, c in o)); cnt["hind"].append(sum(c[1] >= split for _, c in o))
    res = {"withers_cm": withers * 100, "hip_cm": hip * 100, "L_cm": L * 100}
    for side in ("front", "hind"):
        n = np.array(cnt[side])
        start = np.argmax(n == 2) if (n == 2).any() else None
        top = 0.0
        if start is not None:
            k = start
            while k < len(n) and n[k] == 2:
                k += 1
            top = hs[k - 1]
        res[side + "_separate_to_cm"] = top * 100
        res[side + "_needed_cm"] = need[side] * 100
        res[side + "_pass"] = bool(top >= need[side] - 1e-9)
    return res


rows = []
for f in range(len(PP)):
    r = frame(PP[f] @ R.T, F0)
    r["frame"] = f
    rows.append(r)
ok = [r for r in rows if "withers_cm" in r]
summ = {"frames": len(rows), "frames_with_4_legs_at_2_5cm": len(ok)}
for k in ("withers_cm", "hip_cm", "front_separate_to_cm", "front_needed_cm", "hind_separate_to_cm", "hind_needed_cm"):
    summ[k + "_q10_q50_q90"] = np.percentile([r[k] for r in ok], [10, 50, 90]).round(1).tolist()
for side in ("front", "hind"):
    summ[side + "_pass_share"] = round(float(np.mean([r[side + "_pass"] for r in ok])), 3)
    summ[side + "_separate_over_needed_median"] = round(float(np.median([r[side + "_separate_to_cm"] / r[side + "_needed_cm"] for r in ok])), 2)
json.dump({"summary": summ, "rows": rows}, open(os.path.join(OUT, "r0_c1.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
