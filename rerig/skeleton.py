"""The new skeleton for the home cat (PROTOCOL_CAT.md, "The re-rig, restarted"): joints placed from the rest mesh's
outline and cat anatomy, the body's centre line, and the skin regions used to fence the weights.
Writes rerig/out/skel.json (joints, bones, legs, regions) and skel_side/front/top.png for the eye. CPU, seconds."""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
C = cm.cat()
G = cm.graft()
P = C["pos"].astype(np.float64).copy()
P[G["body_idx"].astype(np.int64)] += G["body_off"]          # the neck as the page shows it (head graft)
F0 = C["faces"].astype(np.int64)
rep, _ = cm.weld(P)
FW = rep[F0]; FW = FW[(FW[:, 0] != FW[:, 1]) & (FW[:, 1] != FW[:, 2]) & (FW[:, 2] != FW[:, 0])]
floor = P[:, 1].max()
J = np.array(json.load(open(os.path.join(cm.DATA, "gait.json")))["rest_joints"])
r0 = json.load(open(os.path.join(OUT, "r0.json")))
WITHERS, HIP = r0["withers_cm"] / 100, r0["hip_cm"] / 100
UP = np.array([0, -1.0, 0]); FWD = np.array([0, 0, -1.0])
OLD_CHAINS = [[8, 9, 10, 11], [4, 5, 6, 7], [21, 22, 23, 24], [17, 18, 19, 20]]   # -x front, +x front, -x hind, +x hind
LEGS = ["front -x", "front +x", "hind -x", "hind +x"]


def slice_pts(h):
    """outline pieces at height h: list of point arrays (x, z) per closed piece"""
    y = floor - h
    d = P[:, 1] - y
    s = np.sign(d); s[s == 0] = 1
    cut = ~((s[FW] == s[FW][:, :1]).all(1))
    par = {}

    def find(k):
        while par.setdefault(k, k) != k:
            par[k] = par[par[k]]; k = par[k]
        return k
    segs = []
    for f in FW[cut]:
        pts = []
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            if s[a] != s[b]:
                t = d[a] / (d[a] - d[b])
                pts.append(((min(a, b), max(a, b)), P[a] + t * (P[b] - P[a])))
        if len(pts) == 2:
            segs.append(pts)
            r1, r2 = find(pts[0][0]), find(pts[1][0])
            if r1 != r2:
                par[r1] = r2
    comp = {}
    for (k1, p1), (k2, p2) in segs:
        c = comp.setdefault(find(k1), [0.0, []])
        c[0] += float(np.linalg.norm(p1 - p2)); c[1] += [p1, p2]
    return [np.array(q)[:, [0, 2]] for L_, q in comp.values() if L_ >= 0.02]


# 1. the four legs' outlines, from 1.5 cm up while each stays a separate piece
leg_ref = np.array([[J[c[2], 0], J[c[2], 2]] for c in OLD_CHAINS])   # old wrist joints' (x, z): which leg is which
legs = {p: {"h": [], "c": [], "zmin": [], "zmax": []} for p in range(4)}
done = [False] * 4
for h in np.arange(0.015, 0.12, 0.0025):
    pcs = slice_pts(h)
    small = [q for q in pcs if np.ptp(q[:, 1]) < 0.12 and np.ptp(q[:, 0]) < 0.08]   # leg-sized pieces only
    for p in range(4):
        if done[p]:
            continue
        near = [q for q in small if np.linalg.norm(q.mean(0) - leg_ref[p]) < 0.06]
        if len(near) != 1 or any(np.linalg.norm(q.mean(0) - leg_ref[p]) < 0.06 for q in pcs if q is not near[0] and not any(q is s_ for s_ in small)):
            if legs[p]["h"]:
                done[p] = True
            continue
        q = near[0]
        legs[p]["h"].append(h); legs[p]["c"].append(q.mean(0)); legs[p]["zmin"].append(q[:, 1].min()); legs[p]["zmax"].append(q[:, 1].max())
joints, info = {}, {}
for p in range(4):
    h = np.array(legs[p]["h"]); c = np.array(legs[p]["c"])
    hj = h.max()
    fit = lambda hh, k: np.polyval(np.polyfit(h, c[:, k], 1), hh)   # centre line, straight fit
    zmin = np.interp(hj, h, legs[p]["zmin"]); zmax_half = np.interp(0.5 * hj, h, legs[p]["zmax"])
    near = P[(np.abs(P[:, 0] - fit(0.01, 0)) < 0.04) & (np.abs(P[:, 2] - fit(0.01, 1)) < 0.06) & (floor - P[:, 1] < 0.01)]
    toe = np.array([near[np.argmin(near[:, 2]), 0], floor, near[:, 2].min()])
    at = lambda hh, x, z: np.array([x, floor - hh, z])
    if p < 2:   # front: elbow at the junction, wrist at 0.30, shoulder 0.40 withers up, tilted 30 deg forward
        top_mid = at(hj, fit(hj, 0), fit(hj, 1))
        low = at(0.30 * hj, fit(0.30 * hj, 0), fit(0.30 * hj, 1))
        top = top_mid + 0.40 * WITHERS * (np.cos(np.radians(30)) * UP + np.sin(np.radians(30)) * FWD)
        names = ["shoulder", "elbow", "wrist", "toe"]
    else:       # hind: knee at the junction's front edge, hock on the back edge at 0.50, hip 0.40 hip-height up, 30 deg back
        if os.environ.get("ROUND", "2") in ("0", "1"):   # rounds 0 and 1: knee on the front edge, hock on the back edge
            top_mid = at(hj, fit(hj, 0), zmin + 0.005)
            low = at(0.50 * hj, fit(0.50 * hj, 0), zmax_half - 0.005)
        else:   # round 2: the pivots inside the leg: knee on the centre line, hock halfway from it to the back edge
            top_mid = at(hj, fit(hj, 0), fit(hj, 1))
            low = at(0.50 * hj, fit(0.50 * hj, 0), (fit(0.50 * hj, 1) + zmax_half) / 2)
        top = top_mid + 0.40 * HIP * (np.cos(np.radians(30)) * UP - np.sin(np.radians(30)) * FWD)
        names = ["hip", "knee", "hock", "toe"]
    for nm, pt in zip(names, (top, top_mid, low, toe)):
        joints["%s %s" % (nm if nm != "toe" else "toe " + LEGS[p].split()[0], LEGS[p].split()[1])] = pt
    info[LEGS[p]] = {"junction_cm": round(hj * 100, 1), "separate_from_cm": round(h.min() * 100, 1),
                     "joints": names, "old_paw_bone": OLD_CHAINS[p][3], "old_top_bone": OLD_CHAINS[p][0]}
# 2. the body's centre line: tail (old joints 16..12), pelvis between the hips, spine (old 0..2), head joint (old 3), nose
hips = [joints["hip -x"], joints["hip +x"]]
pelvis = np.mean(hips, 0); pelvis[0] = 0.0
head_pts = np.r_[P[G["body_idx"].astype(np.int64)], G["pos"]]
nose = head_pts[np.argmin(head_pts[:, 2])]
head_c = G["pos"].astype(np.float64).mean(0)   # the grafted head's centre: the head bone runs from the nose to it
body = [("tail4", J[15], J[16]), ("tail3", J[14], J[15]), ("tail2", J[13], J[14]), ("tail1", J[12], J[13]),
        ("pelvis", pelvis, J[12]), ("lumbar", J[0], pelvis), ("back", J[1], J[0]), ("chest", J[2], J[1]),
        ("neck", head_c, J[2]), ("head", nose, head_c)]
# bones: (name, start, end, kind). Body bones are fitted to version 25; leg bones bend by inverse kinematics
bones = [{"name": n, "a": a.tolist(), "b": b.tolist(), "kind": "body"} for n, a, b in body]
for p in range(4):
    s = LEGS[p].split()[1]
    nm = ["shoulder", "elbow", "wrist", "toe front"] if p < 2 else ["hip", "knee", "hock", "toe hind"]
    seg = ["upper arm", "forearm", "paw"] if p < 2 else ["thigh", "shank", "foot"]
    for k in range(3):
        bones.append({"name": "%s %s" % (seg[k], s), "a": joints["%s %s" % (nm[k], s)].tolist(),
                      "b": joints["%s %s" % (nm[k + 1], s)].tolist(), "kind": "leg", "leg": p, "seg": k})
# 3. regions for the fences: head (the graft's neck points and everything in front of them), tail (old tail bones),
# each leg's lower part (below its junction + 0.5 cm, nearest leg centre), the rest body
old_w = np.zeros((len(P), 25))
np.put_along_axis(old_w, C["skin_idx"].astype(np.int64), C["skin_w"].astype(np.float64), 1)
region = np.full(len(P), "body", dtype=object)
# head: in front of the old chest joint (J2) and above 25 cm (the graft's neck points reach down the chest front,
# which is body here)
neck_z = float(J[2, 2])
region[(P[:, 2] < neck_z) & (floor - P[:, 1] > 0.25)] = "head"
region[old_w[:, 12:17].sum(1) > 0.5] = "tail"
for_leg = np.full(len(P), -1)
# a leg's lower part: below its junction + 0.5 cm and within 3.5 cm (across the floor) of its outline's centre at that
# height (the belly that hangs between the legs stays body)
hjs = np.array([info[LEGS[p]]["junction_cm"] / 100 for p in range(4)])
hv = floor - P[:, 1]
dist = np.full((len(P), 4), np.inf)
for p in range(4):
    hh, cc = np.array(legs[p]["h"]), np.array(legs[p]["c"])
    cx = np.polyval(np.polyfit(hh, cc[:, 0], 1), hv); cz = np.interp(hv, hh, cc[:, 1])
    ok = hv < hjs[p] + 0.005
    dist[ok, p] = np.hypot(P[ok, 0] - cx[ok], P[ok, 2] - cz[ok])
near_leg = dist.argmin(1)
low = dist.min(1) < 0.035
for_leg[low] = near_leg[low]
for p in range(4):
    region[for_leg == p] = "leg%d" % p
counts = {r: int((region == r).sum()) for r in sorted(set(region))}
json.dump({"floor_y": float(floor), "withers_m": WITHERS, "hip_m": HIP, "joints": {k: v.tolist() for k, v in joints.items()},
           "legs": info, "bones": bones, "region_counts": counts, "region": region.tolist(), "neck_z": float(neck_z)},
          open(os.path.join(OUT, "skel.json"), "w"))
print(json.dumps(info, indent=1)); print(counts)
for k, v in joints.items():
    print("%-14s height %5.1f cm  x %6.1f  z %6.1f" % (k, (floor - v[1]) * 100, v[0] * 100, v[2] * 100))
# pictures: mesh (light) with the bones
lines = []
for b in bones:
    col = (0, 0, 220) if b["kind"] == "leg" else (220, 90, 0)
    lines.append((b["a"], b["b"], col))
pts = [(v, (0, 160, 0), 4) for v in joints.values()]
rc = {"body": (200, 200, 200), "head": (150, 200, 240), "tail": (200, 170, 140), "leg0": (130, 230, 130), "leg1": (100, 200, 100),
      "leg2": (230, 160, 230), "leg3": (200, 120, 200)}
col = np.array([rc[r] for r in region], dtype=float)
for v in ("side", "side_l", "front", "top"):
    cv2.imwrite(os.path.join(OUT, "skel_%s.png" % v), cm.render(P, F0, col=col, view=v, lines=lines, points=pts, size=(900, 620)))
