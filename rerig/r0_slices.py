"""R0, geometry (PROTOCOL_CAT.md, "Re-rigging the home cat"): can the home cat's rest mesh bend at elbows and knees?
Horizontal slices of the rest mesh (seam copies welded) every 0.5 cm from the floor up; each slice's closed outlines
(perimeter >= 2 cm) counted in the front half (z < split) and the hind half.
Heights fixed before looking (domestic-cat proportions, lenient): elbow at 0.40 of the withers height, knee at 0.45 of
the hip height (withers / hip height: the back's top over the front / hind legs, from the mesh).
Pass: 2 separate front outlines from 1 cm up to the elbow height, and 2 separate hind outlines up to the knee height.
Writes rerig/out/r0.json and r0_slices.png (outlines at a few heights, from above)."""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
C = cm.cat()
P0, F0 = C["pos"].astype(np.float64), C["faces"].astype(np.int64)
rep, _ = cm.weld(P0)
F = rep[F0]
F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
P = P0
floor = P[:, 1].max()
G = json.load(open(os.path.join(cm.DATA, "gait.json")))
J = np.array(G["rest_joints"])
front_z = J[[4, 8], 2].mean(); hind_z = J[[17, 21], 2].mean(); split = (front_z + hind_z) / 2


def back_top(z0, half=0.03):
    """the back's top (smallest y) over the legs at z0, the body only (|x| < 3 cm)"""
    m = (np.abs(P[:, 2] - z0) < half) & (np.abs(P[:, 0]) < 0.03)
    return P[m, 1].min()


# the head stands over the front legs in the rest pose, so the withers are read 6 cm behind the shoulders (corrected
# after the first run, which caught the head: withers 36.9 cm); the pass heights still come from the fixed proportions
withers_as_run = floor - back_top(front_z)
withers = floor - back_top(front_z + 0.06); hip = floor - back_top(hind_z)
h_elbow, h_knee = 0.40 * withers, 0.45 * hip


def outlines(h):
    """closed and open outlines of the slice at height h above the floor -> list of (perimeter, centroid xz, closed)"""
    y = floor - h
    d = P[:, 1] - y
    s = np.sign(d); s[s == 0] = 1
    cut = ~((s[F] == s[F][:, :1]).all(1))
    segs = []
    for f in F[cut]:
        pts = []
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            if s[a] != s[b]:
                t = d[a] / (d[a] - d[b])
                pts.append(((min(a, b), max(a, b)), P[a] + t * (P[b] - P[a])))
        if len(pts) == 2:
            segs.append(pts)
    # union-find over edge keys
    par = {}
    find = lambda k: k if par.setdefault(k, k) == k else find(par[k])
    for (k1, _), (k2, _) in segs:
        r1, r2 = find(k1), find(k2)
        if r1 != r2:
            par[r1] = r2
    deg = {}
    for (k1, _), (k2, _) in segs:
        deg[k1] = deg.get(k1, 0) + 1; deg[k2] = deg.get(k2, 0) + 1
    comp = {}
    for (k1, p1), (k2, p2) in segs:
        r = find(k1)
        c = comp.setdefault(r, {"len": 0.0, "pts": [], "open": 0})
        c["len"] += float(np.linalg.norm(p1 - p2)); c["pts"] += [p1, p2]
    for k, v in deg.items():
        if v == 1:
            comp[find(k)]["open"] += 1
    out = []
    for c in comp.values():
        q = np.array(c["pts"])
        out.append((c["len"], q[:, [0, 2]].mean(0), c["open"] == 0, q))
    return [o for o in out if o[0] >= 0.02]


rows = []
for h in np.arange(0.01, 0.30, 0.005):
    o = outlines(h)
    fr = [x for x in o if x[1][1] < split]; hi = [x for x in o if x[1][1] >= split]
    rows.append({"h_cm": round(h * 100, 1), "front": len(fr), "hind": len(hi),
                 "front_perim_cm": [round(x[0] * 100, 1) for x in fr], "hind_perim_cm": [round(x[0] * 100, 1) for x in hi],
                 "open": sum(not x[2] for x in o)})
ok_front = all(r["front"] == 2 for r in rows if r["h_cm"] <= h_elbow * 100 + 1e-9)
ok_hind = all(r["hind"] == 2 for r in rows if r["h_cm"] <= h_knee * 100 + 1e-9)
sep_front = max([r["h_cm"] for r in rows if r["front"] == 2 and all(q["front"] == 2 for q in rows if q["h_cm"] <= r["h_cm"])], default=0)
sep_hind = max([r["h_cm"] for r in rows if r["hind"] == 2 and all(q["hind"] == 2 for q in rows if q["h_cm"] <= r["h_cm"])], default=0)
old_wrist = [round(float(floor - J[b, 1]) * 100, 1) for b in (10, 6, 23, 19)]  # the old rig's wrist/hock joints
old_mid = [round(float(floor - J[b, 1]) * 100, 1) for b in (9, 5, 22, 18)]    # and its middle joints
res = {"floor_y": float(floor), "withers_as_first_run_cm": round(withers_as_run * 100, 1),
       "old_rig_wrist_hock_height_cm": old_wrist, "old_rig_middle_joint_height_cm": old_mid,
       "withers_cm": round(withers * 100, 1), "hip_cm": round(hip * 100, 1),
       "elbow_needed_cm": round(h_elbow * 100, 1), "knee_needed_cm": round(h_knee * 100, 1),
       "front_separate_up_to_cm": sep_front, "hind_separate_up_to_cm": sep_hind,
       "R0_front": ok_front, "R0_hind": ok_hind, "R0": ok_front and ok_hind, "rows": rows}
json.dump(res, open(os.path.join(OUT, "r0.json"), "w"), indent=1)
print({k: v for k, v in res.items() if k != "rows"})
for r in rows:
    print(r["h_cm"], "front", r["front"], r["front_perim_cm"], "hind", r["hind"], r["hind_perim_cm"], "open", r["open"])
# picture: outlines from above at a few heights
img = np.full((700, 1400, 3), 255, np.uint8)
for i, h in enumerate([0.02, 0.05, h_elbow, h_knee, 0.15, 0.20]):
    ox = 30 + (i % 3) * 460; oy = 30 + (i // 3) * 340
    cv2.putText(img, "%.1f cm" % (h * 100), (ox, oy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    for per, cen, closed, q in outlines(h):
        col = (40, 40, 200) if cen[1] < split else (200, 80, 40)
        for a, b in q.reshape(-1, 2, 3):
            pa = (int(ox + (a[0] + 0.12) * 1800), int(oy + 20 + (a[2] + 0.36) * 500))
            pb = (int(ox + (b[0] + 0.12) * 1800), int(oy + 20 + (b[2] + 0.36) * 500))
            cv2.line(img, pa, pb, col, 1, cv2.LINE_AA)
cv2.imwrite(os.path.join(OUT, "r0_slices.png"), img)
lines = [((0.2, floor - h_elbow, -0.36), (0.2, floor - h_elbow, split), (0, 0, 220)),
         ((0.2, floor - h_knee, split), (0.2, floor - h_knee, 0.2), (220, 80, 0))]
for v in ("side", "side_l", "front"):
    cv2.imwrite(os.path.join(OUT, "r0_%s.png" % v), cm.render(P0, F0, col=C["col"][:, ::-1].astype(float), view=v, lines=lines))
