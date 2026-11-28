"""Skin weights for the new skeleton (PROTOCOL_CAT.md, "The re-rig, restarted"): bone heat (Baran and Popovic 2007),
(C + M H) w_b = M H p_b on the welded rest mesh (cotangent stiffness C, lumped areas M, H = 1/d^2 to the nearest
allowed bone, p_b = 1 where b is that bone), with fences:
  head: neck, head, chest; tail: tail1..4, pelvis; a leg's lower part: its own 3 bones;
  body: pelvis, lumbar, back, chest, neck, tail1, plus a leg's upper and middle bones within 6 cm of that bone.
Then disallowed weights zeroed, 4 largest kept, renormalised. Seam copies share their welded point's weights.
The head graft's own points take the weights of the nearest point of the body's head region (rest, after the graft's neck offsets).
Writes rerig/out/weights.npz (idx, w for body and graft) and weights_side/front.png. CPU, about a minute."""
import json
import os
import sys

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
S = json.load(open(os.path.join(OUT, "skel.json")))
C_ = cm.cat(); G = cm.graft()
P = C_["pos"].astype(np.float64).copy()
P[G["body_idx"].astype(np.int64)] += G["body_off"]
F0 = C_["faces"].astype(np.int64)
rep, nu = cm.weld(P)
_, first = np.unique(rep, return_index=True)          # one original index per welded point
remap = np.full(len(P), -1); remap[first] = np.arange(len(first)); wid = remap[rep]   # welded id of every point
U = P[first]
FW = wid[F0]; FW = FW[(FW[:, 0] != FW[:, 1]) & (FW[:, 1] != FW[:, 2]) & (FW[:, 2] != FW[:, 0])]
region = np.array(S["region"], dtype=object)[first]
bones = S["bones"]; NB = len(bones)
name = [b["name"] for b in bones]; bi = {n: i for i, n in enumerate(name)}
A_, B_ = np.array([b["a"] for b in bones]), np.array([b["b"] for b in bones])


def seg_dist(X, a, b):
    ab = b - a
    t = np.clip(((X - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(X - (a + t[:, None] * ab), axis=1)


D = np.stack([seg_dist(U, A_[k], B_[k]) for k in range(NB)], 1)
allow = np.zeros((len(U), NB), bool)
body_set = [bi[n] for n in ("pelvis", "lumbar", "back", "chest", "neck", "tail1")]
for k, r in enumerate(region):
    pass
is_ = lambda r: region == r
allow[np.ix_(is_("head"), [bi["neck"], bi["head"], bi["chest"]])] = True
allow[np.ix_(is_("tail"), [bi[n] for n in ("tail1", "tail2", "tail3", "tail4", "pelvis")])] = True
for p in range(4):
    legb = [k for k, b in enumerate(bones) if b.get("leg") == p]
    allow[np.ix_(is_("leg%d" % p), legb)] = True
    for k in legb[:2]:   # upper and middle bones reach into the body within 6 cm
        allow[is_("body") & (D[:, k] < 0.06), k] = True
allow[np.ix_(is_("body"), body_set)] = True
Dm = np.where(allow, D, np.inf)
d = Dm.min(1)
near = Dm <= d[:, None] * 1.0001
pmat = near / near.sum(1, keepdims=True)
C, M, area = cm.cotan_laplacian(U, FW)
Hd = 1.0 / np.maximum(d, 1e-3) ** 2
A = (C + sp.diags(area * Hd)).tocsc()
lu = splu(A)
W = np.stack([lu.solve(area * Hd * pmat[:, k]) for k in range(NB)], 1)
W = np.clip(W, 0, None)
if os.environ.get("FENCE", "soft") == "hard":   # round 0: every fence hard (left jagged creases where regions meet)
    W = np.where(allow, W, 0)
else:   # round 1: hard fences only round the head and the tail; legs and body blend smoothly where they meet, and
    # leaks under 2% are dropped
    hard = is_("head") | is_("tail")
    W[hard] = np.where(allow[hard], W[hard], 0)
    # ... and the bones a fenced region may not take fade out over the 4 cm of body next to it, so the edge is smooth
    from scipy.spatial import cKDTree as _T
    for reg in ("head", "tail"):
        dist, _ = _T(U[is_(reg)]).query(U)
        ramp = np.clip(dist / 0.04, 0, 1)
        notok = ~allow[is_(reg)].any(0)                       # bones that region never takes
        W[:, notok] *= np.where(is_(reg), 0, ramp)[:, None]
    if os.environ.get("ROUND", "2") not in ("0", "1"):   # round 2: an upper arm or thigh moves only the skin round its
        # elbow or knee: on body points its weight fades from full at the junction's height to none 5 cm above it
        hj = {p: S["legs"][nm]["junction_cm"] / 100 for p, nm in enumerate(["front -x", "front +x", "hind -x", "hind +x"])}
        hU = S["floor_y"] - U[:, 1]
        for p in range(4):
            ku, km = [kk for kk, b in enumerate(bones) if b.get("leg") == p][:2]
            W[is_("body"), ku] *= np.clip(1 - (hU[is_("body")] - hj[p]) / 0.05, 0, 1)
            W[is_("body"), km] *= np.clip(1 - (hU[is_("body")] - hj[p]) / 0.02, 0, 1)   # forearm/shank: 2 cm
    W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    W[W < 0.02] = 0
W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
top = np.argsort(-W, 1)[:, :4]
w4 = np.take_along_axis(W, top, 1); w4 /= w4.sum(1, keepdims=True)
idx_b, w_b = top[wid], w4[wid]                      # back to every original point (seam copies identical)
# the head graft's points: nearest body point's weights
hv = np.nonzero(np.array(S["region"], dtype=object) == "head")[0]   # nearest point of the body's head region
tree = cKDTree(P[hv])
_, nn = tree.query(G["pos"].astype(np.float64)); nn = hv[nn]
idx_g, w_g = idx_b[nn], w_b[nn]
np.savez(os.path.join(OUT, "weights.npz"), idx=idx_b, w=w_b, idx_g=idx_g, w_g=w_g, names=np.array(name))
dom = idx_b[:, 0]
print({name[k]: int((dom == k).sum()) for k in range(NB)})
print("points with a leg bone among their 4: %d; graft points by dominant bone:" % int(np.isin(idx_b, [k for k, b in enumerate(bones) if b["kind"] == "leg"]).any(1).sum()),
      {name[k]: int((idx_g[:, 0] == k).sum()) for k in set(idx_g[:, 0])})
rng = np.random.default_rng(3); pal = rng.integers(60, 240, (NB, 3)).astype(float)
col = (pal[idx_b] * w_b[..., None]).sum(1)
for v in ("side", "side_l", "front"):
    cv2.imwrite(os.path.join(OUT, "weights_%s.png" % v), cm.render(P, F0, col=col, view=v, size=(900, 620),
                lines=[(b["a"], b["b"], (0, 0, 0)) for b in bones]))
