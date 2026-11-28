"""Checks R1 to R6 of the re-rig (PROTOCOL_CAT.md, "Re-rigging the home cat" and "The re-rig, restarted"), version 25
measured the same way on the same frames. Writes rerig/out/checks.json and bend sheets. CPU, a few minutes.
  R1 bending: each leg's middle joint bent 36, 45, 60 degrees further (forearm/shank and paw/foot together), in the
     rest pose and the recorded poses 500, 3000, 6000, 9000 (as P0-4): share of the leg's edges past log 1.3 against
     unbent, and the narrowest girth (mean distance from the bone axis in 1 cm slices within 4 cm of the joint) against
     unbent. Pass at 45: share <= 10% and girth >= 80% for every leg and pose (plus no tears by eye).
  R2 legs bent 60 degrees: head and graft points move <= 1 mm.
  R3 seam copies within 0.1 mm.
  R4 edges past log 1.3, the same 200 random walk steps (seed 1): new <= version 25.
  R5 paws (centre of each paw's points, room frame): share of down 0.1 s steps (paw within 2 cm of the cat's lowest
     point at both samples) moving >= 1.5 cm: new <= version 25; also 30 Hz windows at the 4 and 8 mm lines.
  R6 body and head points within 5 mm (median) of version 25 (the 200 steps)."""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402
import rig  # noqa: E402

OUT = rig.OUT
res = {}
P, F = rig.REST, rig.FACES
rep, _ = cm.weld(P)
FW = rep[F]; FW = FW[(FW[:, 0] != FW[:, 1]) & (FW[:, 1] != FW[:, 2]) & (FW[:, 2] != FW[:, 0])]
E = cm.edges(FW)
LOG13 = np.log(1.3)
W = np.zeros((len(P), rig.NB)); np.put_along_axis(W, rig.NEW_IDX, rig.NEW_W, 1)
region = np.array(rig.S["region"], dtype=object)


def stretch(X0, X1, e):
    l0 = np.linalg.norm(X0[e[:, 0]] - X0[e[:, 1]], axis=1); l1 = np.linalg.norm(X1[e[:, 0]] - X1[e[:, 1]], axis=1)
    ok = l0 > 1e-7
    return np.abs(np.log(np.maximum(l1[ok], 1e-12) / l0[ok]))


# ---- R1, R2: bending
_, A = cm.blobs("a2s_cat")
rec = A["bones"].astype(np.float64).reshape(-1, 25, 3, 4)
poses = {"rest": np.concatenate([np.eye(3), np.zeros((3, 1))], 1)[None].repeat(25, 0)}
for fr in (500, 3000, 6000, 9000):
    poses["recorded %d" % fr] = rec[fr]
legv = [W[:, L["bones"]].sum(1) > 0.5 for L in rig.LEGS]
lege = [E[legv[p][E[:, 0]] & legv[p][E[:, 1]]] for p in range(4)]
headv = np.isin(region, ["head"])
r1, r2, sheets = {}, [], []
for pname, Told in poses.items():
    T = Told[None]
    X25 = rig.lbs(T, P, rig.OLD_IDX, rig.OLD_W); Xg25 = rig.lbs(T, rig.REST_G, rig.OLD_IDX_G, rig.OLD_W_G)
    Tn0, X0, Xg0, _ = rig.pose(None, fit_from=(X25, Xg25, T))
    row = [cm.render(X0[0], F, view="side", size=(300, 260))]
    for ang in (36, 45, 60):
        Tn1, X1, Xg1, _ = rig.pose(None, fit_from=(X25, Xg25, T), legs_bend=np.radians(ang))
        for p, L in enumerate(rig.LEGS):
            sh = float((stretch(X0[0], X1[0], lege[p]) > LOG13).mean())
            bu, bm, bl = L["bones"]
            # girth: the leg's points within 4 cm of the middle joint, in 1 cm slices along the bone they sit on; slice
            # membership fixed in the unbent pose, distances to each pose's own bone axes (corrected before judging: the
            # first run re-sliced the bent pose and mixed in chest points)
            def axes(Tb):
                Em = Tb[bm, :, :3] @ L["pts"][1] + Tb[bm, :, 3]
                return Em, [Tb[bm, :, :3] @ L["pts"][2] + Tb[bm, :, 3], Tb[bu, :, :3] @ L["pts"][0] + Tb[bu, :, 3]]
            pv = np.nonzero(legv[p])[0]
            E0, ends0 = axes(Tn0[0]); E1, ends1 = axes(Tn1[0])
            ratios = []
            for side in (0, 1):
                ax0 = (ends0[side] - E0) / np.linalg.norm(ends0[side] - E0); ax1 = (ends1[side] - E1) / np.linalg.norm(ends1[side] - E1)
                q0 = X0[0][pv] - E0; t0 = q0 @ ax0; r0 = np.linalg.norm(q0 - t0[:, None] * ax0, axis=1)
                q1 = X1[0][pv] - E1; t1 = q1 @ ax1; r1_ = np.linalg.norm(q1 - t1[:, None] * ax1, axis=1)
                for k in range(4):
                    m = (t0 >= k * 0.01) & (t0 < (k + 1) * 0.01)
                    if m.sum() > 5:
                        ratios.append(r1_[m].mean() / r0[m].mean())
            ratio = min(ratios) if ratios else float("nan")
            r1.setdefault(str(ang), []).append({"pose": pname, "leg": p, "edges_past_log1.3": round(sh, 4), "girth_min_ratio": round(float(ratio), 3)})
        if ang == 60:
            hd = max(float(np.linalg.norm(X1[0][headv] - X0[0][headv], axis=1).max()), float(np.linalg.norm(Xg1[0] - Xg0[0], axis=1).max()))
            r2.append(hd)
        if pname in ("rest", "recorded 3000"):
            row.append(cm.render(X1[0], F, view="side", size=(300, 260)))
    if len(row) == 4:
        sheets.append(np.hstack(row))
cv2.imwrite(os.path.join(OUT, "bend_sheet.png"), np.vstack(sheets))
res["R1"] = {a: {"worst_share": max(x["edges_past_log1.3"] for x in v), "worst_girth": min(x["girth_min_ratio"] for x in v),
                 "median_share": float(np.median([x["edges_past_log1.3"] for x in v]))} for a, v in r1.items()}
res["R1"]["passes_numbers"] = res["R1"]["45"]["worst_share"] <= 0.10 and res["R1"]["45"]["worst_girth"] >= 0.80
res["R1"]["detail"] = r1
res["R2"] = {"head_move_max_mm": round(max(r2) * 1000, 3), "passes": max(r2) <= 0.001}
print("R1", {k: v for k, v in res["R1"].items() if k != "detail"}, "\nR2", res["R2"], flush=True)

# ---- R3, R4, R6: 200 random walk steps
D = rig.dense()
rng = np.random.default_rng(1)
walk = rng.integers(len(D["n"]), size=200)
steps = D["start"][walk] + rng.integers(D["n"][walk] * 3)
X25, Xg25, Told = rig.v25(steps)
Tn, Xn, Xgn, _ = rig.pose(steps, fit_from=(X25, Xg25, Told))
grp = rep != np.arange(len(P))
res["R3"] = {"seam_gap_max_mm": float(np.linalg.norm(Xn[:, grp] - Xn[:, rep[grp]], axis=-1).max() * 1000) if grp.any() else 0.0}
res["R3"]["passes"] = res["R3"]["seam_gap_max_mm"] <= 0.1
s25 = np.array([(stretch(P, X25[k], E) > LOG13).mean() for k in range(len(steps))])
snew = np.array([(stretch(P, Xn[k], E) > LOG13).mean() for k in range(len(steps))])
reg_e = {}
for nm, m in (("legs", np.any(legv, 0)), ("shoulders and hips (body points with an upper leg bone)", (region == "body") & (W[:, [L["bones"][0] for L in rig.LEGS]].sum(1) > 0.05)),
              ("head", headv), ("tail", region == "tail")):
    e = E[m[E[:, 0]] & m[E[:, 1]]]
    reg_e[nm] = {"v25": float(np.mean([(stretch(P, X25[k], e) > LOG13).mean() for k in range(len(steps))])),
                 "new": float(np.mean([(stretch(P, Xn[k], e) > LOG13).mean() for k in range(len(steps))]))}


def tri_area(X):
    return np.linalg.norm(np.cross(X[FW[:, 1]] - X[FW[:, 0]], X[FW[:, 2]] - X[FW[:, 0]]), axis=1) / 2


a0 = tri_area(P)
ar25 = np.array([tri_area(X25[k]) / np.maximum(a0, 1e-12) for k in range(len(steps))])
arn = np.array([tri_area(Xn[k]) / np.maximum(a0, 1e-12) for k in range(len(steps))])
res["R4"] = {"v25_share": float(s25.mean()), "new_share": float(snew.mean()), "passes": bool(snew.mean() <= s25.mean()),
             "by_region": reg_e, "triangle_area_ratio_q01_q99": {"v25": np.percentile(ar25, [1, 99]).round(3).tolist(), "new": np.percentile(arn, [1, 99]).round(3).tolist()},
             "triangles_shrunk_below_0.3_share": {"v25": float((ar25 < 0.3).mean()), "new": float((arn < 0.3).mean())}}
bodyhead = np.isin(region, ["body", "head", "tail"])
e6 = np.linalg.norm(Xn - X25, axis=-1)
eg6 = np.linalg.norm(Xgn - Xg25, axis=-1)
res["R6"] = {"body_head_tail_median_mm": float(np.median(e6[:, bodyhead]) * 1000), "graft_head_median_mm": float(np.median(eg6) * 1000),
             "head_region_median_mm": float(np.median(e6[:, headv]) * 1000), "tail_median_mm": float(np.median(e6[:, region == "tail"]) * 1000),
             "back_top_above_28cm_median_mm": float(np.median(e6[:, (region == "body") & ((rig.S["floor_y"] - P[:, 1]) > 0.28)]) * 1000),
             "body_below_20cm_median_mm": float(np.median(e6[:, (region == "body") & ((rig.S["floor_y"] - P[:, 1]) < 0.20)]) * 1000)}
res["R6"]["passes"] = res["R6"]["body_head_tail_median_mm"] <= 5 and res["R6"]["graft_head_median_mm"] <= 5
print("R3", res["R3"], "\nR4", res["R4"], "\nR6", res["R6"], flush=True)

# ---- R5: paws on every step
paws = [np.nonzero(W.argmax(1) == L["bones"][2])[0] for L in rig.LEGS]
lowc = np.nonzero((rig.S["floor_y"] - P[:, 1]) < 0.04)[0]
sub = np.r_[np.concatenate(paws), lowc]
cut = np.cumsum([len(x) for x in paws])
out = {"v25": [], "new": []}
for wi in range(len(D["n"])):
    st_all = D["start"][wi] + np.arange(D["n"][wi] * 3)
    pw = {"v25": [], "new": []}; lowy = {"v25": [], "new": []}
    for c0 in range(0, len(st_all), 300):
        st = st_all[c0:c0 + 300]
        T = D["bones"][st].astype(np.float64)
        X25s = rig.lbs(T, P[sub], rig.OLD_IDX[sub], rig.OLD_W[sub])
        X25f = rig.lbs(T, P, rig.OLD_IDX, rig.OLD_W); Xg = rig.lbs(T, rig.REST_G, rig.OLD_IDX_G, rig.OLD_W_G)
        _, Xns, _, _ = rig.pose(st, fit_from=(X25f, Xg, T), subset=sub)
        Hm, root, dy = D["H"][st].astype(np.float64), D["root"][st].astype(np.float64), D["dy"][st].astype(np.float64)
        for nm, X in (("v25", X25s), ("new", Xns)):
            Xw = np.einsum("sij,svj->svi", Hm, X) + root[:, None] + np.c_[np.zeros(len(st)), dy, np.zeros(len(st))][:, None]
            pw[nm].append(np.stack([Xw[:, a:b].mean(1) for a, b in zip(np.r_[0, cut[:-1]], cut)], 1))
            lowy[nm].append(Xw[:, cut[-1]:, 1].max(1))
    for nm in out:
        pp = np.concatenate(pw[nm]); ly = np.concatenate(lowy[nm])
        out[nm].append((pp, ly))
r5 = {}
for nm in out:
    m10, m4, m8 = [], [], []
    for pp, ly in out[nm]:
        down = (ly[:, None] - pp[..., 1]) <= 0.02                      # y is down: lowest point has the largest y
        s10 = np.arange(0, len(pp) - 3, 3)
        both = down[s10] & down[s10 + 3]
        mv = np.linalg.norm((pp[s10 + 3] - pp[s10])[..., [0, 2]], axis=-1)
        m10.append(mv[both])
        s30 = np.arange(len(pp) - 3)
        both30 = down[s30] & down[s30 + 1] & down[s30 + 2] & down[s30 + 3]
        mv30 = np.linalg.norm((pp[s30 + 3] - pp[s30])[..., [0, 2]], axis=-1)
        m4.append(mv30[both30])
    a10, a30 = np.concatenate(m10), np.concatenate(m4)
    r5[nm] = {"down_steps_10hz": int(len(a10)), "share_1.5cm": float((a10 >= 0.015).mean()),
              "share_30hz_over_4mm": float((a30 > 0.004).mean()), "share_30hz_over_8mm": float((a30 > 0.008).mean())}
r5["passes"] = r5["new"]["share_1.5cm"] <= r5["v25"]["share_1.5cm"]
res["R5"] = r5
print("R5", r5, flush=True)
json.dump(res, open(os.path.join(OUT, "checks.json"), "w"), indent=1)
