"""The new rig on version 25's motion (PROTOCOL_CAT.md, "The re-rig, restarted"). Import as a module.
  v25(steps)  -> version 25's posed body and graft points (old bones, linear blending), cat frame
  pose(steps) -> the new rig's bone transforms (22 x 3x4) and its posed points (dual-quaternion skinning)
Motion: rerig/data/gait_dense.npz (version 25 at every 30 Hz step: bones, root, H, dy; 16 copy walks)."""
import json
import os

import numpy as np

import common as cm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
S = json.load(open(os.path.join(OUT, "skel.json")))
_W = np.load(os.path.join(OUT, "weights.npz"))
_C = cm.cat(); _G = cm.graft()
REST = _C["pos"].astype(np.float64).copy(); REST[_G["body_idx"].astype(np.int64)] += _G["body_off"]
REST_G = _G["pos"].astype(np.float64)
FACES, FACES_G = _C["faces"].astype(np.int64), _G["faces"].astype(np.int64)
OLD_IDX, OLD_W = _C["skin_idx"].astype(np.int64), _C["skin_w"].astype(np.float64)
OLD_IDX_G, OLD_W_G = _G["skin_idx"].astype(np.int64), _G["skin_w"].astype(np.float64)
NEW_IDX, NEW_W, NEW_IDX_G, NEW_W_G = _W["idx"], _W["w"], _W["idx_g"], _W["w_g"]
BONES = S["bones"]; NB = len(BONES); NAMES = [b["name"] for b in BONES]; BI = {n: i for i, n in enumerate(NAMES)}
BODY = [k for k, b in enumerate(BONES) if b["kind"] == "body"]
LEGS = []   # per leg: top, middle, low, toe joints (rest), bone ids (upper, middle, low), carrier body bone, old paw bone
for p, (side, kind) in enumerate([("-x", "front"), ("+x", "front"), ("-x", "hind"), ("+x", "hind")]):
    j = S["joints"]
    nm = ["shoulder", "elbow", "wrist", "toe front"] if kind == "front" else ["hip", "knee", "hock", "toe hind"]
    pts = [np.array(j["%s %s" % (n, side)]) for n in nm]
    ids = [k for k, b in enumerate(BONES) if b.get("leg") == p]
    LEGS.append({"pts": pts, "bones": ids, "carrier": BI["chest"] if kind == "front" else BI["pelvis"],
                 "old_paw": S["legs"]["%s %s" % (kind, side)]["old_paw_bone"], "front": kind == "front"})
STRETCH = 1.05
_D = None


def dense():
    global _D
    if _D is None:
        d = np.load(os.path.join(HERE, "data", "gait_dense.npz"))
        _D = {k: d[k] for k in d.files}
        _D["start"] = np.r_[0, np.cumsum(_D["n"] * 3)[:-1]]   # each walk's first step in the dense arrays
    return _D


def lbs(T, X, idx, w):
    """T: (S, B, 3, 4) bone transforms; X: (V, 3) rest; idx, w: (V, 4) -> (S, V, 3)"""
    out = np.zeros((len(T), len(X), 3))
    for j in range(idx.shape[1]):
        Tj = T[:, idx[:, j]]                                   # (S, V, 3, 4)
        out += w[None, :, j, None] * (np.einsum("svik,vk->svi", Tj[..., :3], X) + Tj[..., 3])
    return out


def v25(steps):
    T = dense()["bones"][steps].astype(np.float64)
    return lbs(T, REST, OLD_IDX, OLD_W), lbs(T, REST_G, OLD_IDX_G, OLD_W_G), T


def kabsch(X, Y, w):
    """weighted rigid fit Y ~ R X + t per step. X: (V, 3) rest, Y: (S, V, 3), w: (V,) -> R (S,3,3), t (S,3)"""
    w = w / w.sum()
    cx = (w[:, None] * X).sum(0)
    cy = np.einsum("v,svi->si", w, Y)
    Hm = np.einsum("v,vi,svj->sij", w, X - cx, Y - cy[:, None])
    Uu, _, Vt = np.linalg.svd(Hm)
    dd = np.sign(np.linalg.det(np.einsum("sji,skj->sik", Vt, Uu)))
    Dg = np.zeros((len(Y), 3, 3)); Dg[:, 0, 0] = 1; Dg[:, 1, 1] = 1; Dg[:, 2, 2] = dd
    R = np.einsum("sji,sjk,slk->sil", Vt, Dg, Uu)
    return R, cy - np.einsum("sij,j->si", R, cx)


def rot_between(u, v):
    """smallest rotations taking unit u to unit v, batched (S, 3) -> (S, 3, 3); opposite vectors turn about any normal"""
    ax = np.cross(u, v); c = np.clip((u * v).sum(1), -1, 1)
    K = np.zeros((len(u), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -ax[:, 2], ax[:, 1], ax[:, 2], -ax[:, 0], -ax[:, 1], ax[:, 0]
    R = np.eye(3)[None] + K + np.einsum("sij,sjk->sik", K, K) / np.maximum(1 + c, 1e-9)[:, None, None]
    bad = c < -0.999999
    if bad.any():   # 180 degrees: about an axis normal to u
        n = np.cross(u[bad], np.array([1.0, 0, 0])); n[np.linalg.norm(n, axis=1) < 1e-6] = np.cross(u[bad], [0, 1.0, 0])[np.linalg.norm(n, axis=1) < 1e-6]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        R[bad] = 2 * np.einsum("si,sj->sij", n, n) - np.eye(3)[None]
    return R


def tf(R, c_rest, c_pose):
    """x -> R (x - c_rest) + c_pose as (S, 3, 4)"""
    return np.concatenate([R, (c_pose - np.einsum("sij,j->si", R, c_rest))[..., None]], -1)


def pose(steps, fit_from=None, legs_bend=None, subset=None):
    """the new rig at these dense steps -> (Tn (S, NB, 3, 4), body points, graft points, info).
    fit_from: optional (X25, Xg25, Told) to reuse; legs_bend: optional extra bend (radians) of every middle joint, for
    the bending checks (applied after the solve, about the leg plane's normal)."""
    X25, Xg25, Told = fit_from if fit_from is not None else v25(steps)
    nS = len(Told)
    Tn = np.zeros((nS, NB, 3, 4))
    Xall = np.r_[REST, REST_G]; Yall = np.concatenate([X25, Xg25], 1)
    Wall = np.zeros((len(Xall), NB))
    np.put_along_axis(Wall[:len(REST)], NEW_IDX, NEW_W, 1)
    np.put_along_axis(Wall[len(REST):], NEW_IDX_G, NEW_W_G, 1)
    for b in BODY:
        w = Wall[:, b]
        if w.sum() < 1e-6:
            Tn[:, b, :, :3] = np.eye(3); continue
        sel = w > 0.05
        R, t = kabsch(Xall[sel], Yall[:, sel], w[sel])
        Tn[:, b, :, :3], Tn[:, b, :, 3] = R, t
    info = {"stretched": [], "reach": []}
    for L in LEGS:
        Sx, Ex, Wx, _ = L["pts"]
        Tc = Tn[:, L["carrier"]]
        Rc = Tc[..., :3]
        Sp = np.einsum("sij,j->si", Rc, Sx) + Tc[..., 3]
        Tp = Told[:, L["old_paw"]]
        Wt = np.einsum("sij,j->si", Tp[..., :3], Wx) + Tp[..., 3]
        a, b = np.linalg.norm(Ex - Sx), np.linalg.norm(Wx - Ex)
        dv = Wt - Sp; dn = np.maximum(np.linalg.norm(dv, axis=1), 1e-9)
        s = np.clip(dn / (0.999 * (a + b)), 1, STRETCH); a2, b2 = a * s, b * s
        u = dv / dn[:, None]
        d = np.minimum(np.maximum(dn, np.abs(a2 - b2) + 1e-3), 0.999 * (a2 + b2))
        # the bend side: the rest middle joint's offset from the rest top-to-low line, carried by the body
        l0 = (Wx - Sx) / np.linalg.norm(Wx - Sx); off = (Ex - Sx) - l0 * ((Ex - Sx) @ l0)
        pole = np.einsum("sij,j->si", Rc, off)
        pole -= u * (pole * u).sum(1, keepdims=True)
        v = pole / np.maximum(np.linalg.norm(pole, axis=1, keepdims=True), 1e-9)
        cosA = np.clip((a2 ** 2 + d ** 2 - b2 ** 2) / (2 * a2 * d), -1, 1); sinA = np.sqrt(1 - cosA ** 2)
        E2 = Sp + a2[:, None] * (u * cosA[:, None] + v * sinA[:, None]); W2 = Sp + d[:, None] * u
        Ru = np.einsum("sij,sjk->sik", rot_between(np.einsum("sij,j->si", Rc, (Ex - Sx) / a), (E2 - Sp) / a2[:, None]), Rc)
        Rf = np.einsum("sij,sjk->sik", rot_between(np.einsum("sij,j->si", Ru, (Wx - Ex) / b), (W2 - E2) / np.linalg.norm(W2 - E2, axis=1, keepdims=True)), Ru)
        Rp = Tp[..., :3]
        if legs_bend is not None:   # extra bend of the middle joint: forearm and paw turn together about E2, in the leg's
            # plane (P0-4's test), further from straight
            n = np.cross(E2 - Sp, W2 - E2); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            K = np.zeros((nS, 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -n[:, 2], n[:, 1], n[:, 2], -n[:, 0], -n[:, 1], n[:, 0]
            Rb = np.eye(3)[None] + np.sin(legs_bend) * K + (1 - np.cos(legs_bend)) * np.einsum("sij,sjk->sik", K, K)
            W2 = E2 + np.einsum("sij,sj->si", Rb, W2 - E2)
            Rf = np.einsum("sij,sjk->sik", Rb, Rf); Rp = np.einsum("sij,sjk->sik", Rb, Rp)
        bu, bm, bl = L["bones"]
        Tn[:, bu] = tf(Ru, Sx, Sp); Tn[:, bm] = tf(Rf, Ex, E2); Tn[:, bl] = tf(Rp, Wx, W2)
        info["stretched"].append(float((s > 1.0001).mean())); info["reach"].append(np.linalg.norm(W2 - Wt, axis=1))
    if subset is not None:   # only these body points (no graft)
        return Tn, dqs(Tn, REST[subset], NEW_IDX[subset], NEW_W[subset]), None, info
    return Tn, dqs(Tn, REST, NEW_IDX, NEW_W), dqs(Tn, REST_G, NEW_IDX_G, NEW_W_G), info


def quat(R):
    """(..., 3, 3) -> (..., 4) w, x, y, z"""
    m = R
    w = np.sqrt(np.maximum(1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2], 0)) / 2
    x = np.sqrt(np.maximum(1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], 0)) / 2
    y = np.sqrt(np.maximum(1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], 0)) / 2
    z = np.sqrt(np.maximum(1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2], 0)) / 2
    x = np.copysign(x, m[..., 2, 1] - m[..., 1, 2]); y = np.copysign(y, m[..., 0, 2] - m[..., 2, 0]); z = np.copysign(z, m[..., 1, 0] - m[..., 0, 1])
    q = np.stack([w, x, y, z], -1)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0); w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def dqs(T, X, idx, w):
    """dual-quaternion skinning. T: (S, B, 3, 4) -> (S, V, 3)"""
    qr = quat(T[..., :3])                                         # (S, B, 4)
    qt = np.concatenate([np.zeros(T.shape[:2] + (1,)), T[..., 3]], -1)
    qd = 0.5 * qmul(qt, qr)
    r0 = qr[:, idx[:, 0]]                                          # each point's main bone, for the signs
    br, bd = np.zeros((len(T), len(X), 4)), np.zeros((len(T), len(X), 4))
    for j in range(idx.shape[1]):
        a, d = qr[:, idx[:, j]], qd[:, idx[:, j]]
        sg = np.sign((a * r0).sum(-1, keepdims=True)); sg[sg == 0] = 1
        br += w[None, :, j, None] * sg * a; bd += w[None, :, j, None] * sg * d
    n = np.linalg.norm(br, axis=-1, keepdims=True); br /= n; bd /= n
    conj = br * np.array([1, -1, -1, -1.0])
    t = 2 * qmul(bd, conj)[..., 1:]
    ww, v = br[..., :1], br[..., 1:]
    Xv = np.broadcast_to(X, br.shape[:-1] + (3,))
    rot = Xv + 2 * np.cross(v, np.cross(v, Xv) + ww * Xv)
    return rot + t
