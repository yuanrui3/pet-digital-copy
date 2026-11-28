"""The real video's outlines (PROTOCOL_CAT.md, "The real video's outlines: Pikachu's legs, or the reconstructions?"):
how much clear leg is under the belly in side views, r = (floor - belly) / (floor - back), in
  1. the close-up video's real outlines against the Body tab cat drawn with the same cameras (frames.npz), and
  2. Pikachu's cat-85 clips against the other cats' clips (real outlines only).
Runs on the cluster, CPU, a few minutes. Writes OUT_DIR/legs_video.json and a few example pictures.
usage: python legs_video.py PETS_DIR OUT_DIR   (PETS_DIR = .../claude-pets)"""
import glob
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi

pets, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
PIKA = ["cat-85-%04d" % i for i in list(range(55, 66)) + [70, 81]]
LEAVE_OUT = ["cat-85-%04d" % i for i in (66, 71, 72, 73, 74, 75, 83, 77, 68, 69, 78, 79, 80, 67, 82, 84)]


def leg_fraction(m, edge=None):
    """m: bool outline (H, W). edge: optional full-frame outline for the edge test. -> (r, details) or (None, why)"""
    if not m.any():
        return None, "empty"
    if edge is not None and edge.any():
        ey, ex = np.nonzero(edge)
        if ey.min() == 0 or ex.min() == 0 or ey.max() == edge.shape[0] - 1 or ex.max() == edge.shape[1] - 1:
            return None, "edge"
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    bh, bw = y1 - y0 + 1, x1 - x0 + 1
    band = m.copy(); band[: y1 - bh // 4 + 1] = False
    lab, n = ndi.label(band)
    if n < 2:
        return None, "pieces"
    sizes = ndi.sum(band, lab, range(1, n + 1))
    keep = [i + 1 for i, s in enumerate(sizes) if s >= 0.003 * m.sum()]
    if len(keep) < 2:
        return None, "pieces"
    cx = {i: np.nonzero(lab == i)[1].mean() for i in keep}
    L, R = min(keep, key=lambda i: cx[i]), max(keep, key=lambda i: cx[i])
    if cx[R] - cx[L] < 0.4 * bw:
        return None, "not side"
    lys, lxs = np.nonzero(lab == L); rys, rxs = np.nonzero(lab == R)
    fly, flx = lys.max(), lxs[lys == lys.max()].mean()
    fry, frx = rys.max(), rxs[rys == rys.max()].mean()
    # the widest run of columns between the two pieces with no leg in the bottom band (the belly gap)
    kept_band = np.isin(lab, keep)
    occ = kept_band.any(0)
    best, run = None, None
    for c in range(int(lxs.max()) + 1, int(rxs.min())):
        if not occ[c]:
            run = (run[0], c) if run else (c, c)
            if best is None or run[1] - run[0] > best[1] - best[0]:
                best = run
        else:
            run = None
    if best is None or best[1] - best[0] < 3:
        return None, "no gap"
    g0, g1 = best
    c0, c1 = int(round(g0 + 0.2 * (g1 - g0))), int(round(g1 - 0.2 * (g1 - g0)))
    rs = []
    for c in range(c0, c1 + 1):
        col = np.nonzero(m[:, c])[0]
        if len(col) == 0:
            continue
        floor = fly + (fry - fly) * (c - flx) / max(frx - flx, 1e-6)
        if floor - col.min() <= 0:
            continue
        rs.append((floor - col.max()) / (floor - col.min()))
    if not rs:
        return None, "no columns"
    return float(np.median(rs)), {"gap": [int(g0), int(g1)], "floor": [float(fly), float(fry)]}


res = {}
# 1. the close-up video: real against drawn, same views
d = np.load(os.path.join(pets, "experiments_cat/fg-skel-heldout-r120/frames.npz"))
held = set(int(x) for x in d["held"])
ann = os.path.join(pets, "data/lab4d/database/processed/Annotations/Full-Resolution/cat-pikachu-0-0000")
rows = []
for k in range(len(d["real_mask"])):
    raw = int(d["raw"][k]) if k < len(d["raw"]) else None
    full = None
    if raw is not None and os.path.exists(os.path.join(ann, "%05d.npy" % raw)):
        full = np.load(os.path.join(ann, "%05d.npy" % raw)) > 0
    rr, why = leg_fraction(d["real_mask"][k].astype(bool), full)
    if rr is None:
        rows.append({"k": k, "skip": why}); continue
    rd, whyd = leg_fraction(d["drawn_mask"][k].astype(bool))
    rows.append({"k": k, "raw": raw, "held": k in held, "r_real": rr, "r_drawn": rd if rd is not None else None,
                 "drawn_skip": None if rd is not None else whyd})
both = [r for r in rows if r.get("r_drawn") is not None]
dd = np.array([r["r_real"] - r["r_drawn"] for r in both])
hd = np.array([r["r_real"] - r["r_drawn"] for r in both if r["held"]])
res["closeup"] = {"frames": len(rows), "side_frames": len([r for r in rows if "r_real" in r]), "with_drawn": len(both),
                  "r_real_median": float(np.median([r["r_real"] for r in both])) if both else None,
                  "r_drawn_median": float(np.median([r["r_drawn"] for r in both])) if both else None,
                  "d_median": float(np.median(dd)) if len(dd) else None,
                  "d_q25_q75": np.percentile(dd, [25, 75]).round(3).tolist() if len(dd) else None,
                  "held_back_n": int(len(hd)), "held_back_d_median": float(np.median(hd)) if len(hd) else None,
                  "skips": {w: sum(1 for r in rows if r.get("skip") == w) for w in set(r.get("skip") for r in rows) if w},
                  "rows": rows}
cl = res["closeup"]
if cl["d_median"] is not None:
    cl["reading"] = ("the reconstruction fills in under the body" if cl["d_median"] >= 0.05 else
                     "the reconstruction matches the video" if cl["d_median"] > -0.05 else "the reconstruction shows MORE leg than the video")
# 2. cat-85: Pikachu against the other cats
base = os.path.join(pets, "experiments_judge/real/database/processed/Annotations/Full-Resolution")
clips = {}
for seq in sorted(os.listdir(base)):
    if seq in LEAVE_OUT:
        continue
    M = np.load(os.path.join(base, seq, "crop-256.npy"))[..., 0]
    Mf = np.load(os.path.join(base, seq, "full-256.npy"))[..., 0]
    rs = []
    for k in range(len(M)):
        r, _ = leg_fraction(M[k], Mf[k])
        if r is not None:
            rs.append(r)
    clips[seq] = {"pikachu": seq in PIKA, "side_frames": len(rs), "frames": int(len(M)),
                  "r_median": float(np.median(rs)) if len(rs) >= 5 else None}
pk = [v["r_median"] for s, v in clips.items() if v["pikachu"] and v["r_median"] is not None]
ot = [v["r_median"] for s, v in clips.items() if not v["pikachu"] and v["r_median"] is not None]
res["cat85"] = {"pikachu_clips": len(pk), "other_clips": len(ot),
                "pikachu_clip_medians_q25_q50_q75": np.percentile(pk, [25, 50, 75]).round(3).tolist() if pk else None,
                "other_clip_medians_q25_q50_q75": np.percentile(ot, [25, 50, 75]).round(3).tolist() if ot else None,
                "clips": clips}
if pk and ot:
    res["cat85"]["reading"] = ("Pikachu has unusually little leg under its belly" if np.median(pk) < np.percentile(ot, 25)
                               else "Pikachu is within the other cats' range")
json.dump(res, open(os.path.join(out, "legs_video.json"), "w"), indent=1)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("rows", "clips")} for k, v in res.items()}, indent=1))
# pictures: 6 close-up side frames, real | drawn outlines, nearest the median difference first
import cv2  # noqa: E402
pick = sorted(both, key=lambda r: abs((r["r_real"] - r["r_drawn"]) - (cl["d_median"] or 0)))[:6]
tiles = []
for r in pick:
    k = r["k"]
    a = (d["real"][k]).astype(np.uint8)[..., ::-1].copy()
    for m, colr in ((d["real_mask"][k], (0, 200, 0)), (d["drawn_mask"][k], (0, 0, 255))):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(a, cs, -1, colr, 1)
    cv2.putText(a, "real %.2f model %.2f" % (r["r_real"], r["r_drawn"]), (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    tiles.append(a)
while len(tiles) < 6:
    tiles.append(np.zeros((256, 256, 3), np.uint8))
cv2.imwrite(os.path.join(out, "closeup_outlines.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))
