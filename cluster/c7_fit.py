"""Creator 7's cat: the page cat's rigged body fitted to the standing frames (PROTOCOL_CAT.md, "a ready-made cat model
fitted to the footage"). CPU only (torch on the login node). Private.

usage: python c7_fit.py selftest OUT        a known reshaped, posed template drawn from known cameras, then fitted back
       python c7_fit.py fit OUT             the real standing frames; env SHAPE=0 keeps the template's shape (baseline)
env: HOLD (every HOLD-th frame is left out of the shape fit, default 4), THREADS (8), IT1, IT2, ITH (steps of the joint
     stage, the per-frame stage and the left-out frames: 300, 300, 200), SEED
     UPPER=1 (rerun 1): the upper legs get their own length (front, hind: shape numbers 9 and 10) and torso depth no
       longer stretches them; SWING=k (rerun 1, k = 100): legs and spine are pulled k times harder against twisting
       and bending sideways than against swinging fore and aft or arching
     BELLY=1 (rerun 2, with UPPER=1): two soft-tissue shapes on the trunk that move no joint, belly sag and girth
       (shape numbers 11 and 12, in units of 5 cm), and the bone numbers held near the template's (BOUNDS)
     NECK=1: a neck joint at the base of the neck (bone 25, parent 2); the skin ahead of it and above the chest follows it
       with a smooth fade, and the head (bone 3) turns on its own joint from there
     REST=whole.npz: the rest shape is taken from this file (c7_round.py's hand-made body) in place of the page cat's;
       use with SHAPE=0, so that only the pose and the cameras are fitted

The model
  - Template: the page cat at rest, body and head piece as one mesh (page_cat_whole.npz), the body's 25 bones and top-4
    skin weights; the head (points within 1 cm of the head piece, fading out over 5 cm) is given bone 3 with its joint
    at the neck ring, because the rig as recorded hangs the head on a front-leg bone.
  - Shape, 8 numbers, the same left and right, none of them a free point: torso width and depth (about the midline and
    the spine line; torso length is the unit, since size and distance cannot be told apart in one lens), head size,
    tail size, and for the front and the hind legs the length and the thickness below the middle joint. Joints move
    with the shape.
  - Pose: turns of the bones about their joints (bone lengths cannot change with time): one stand shared by all frames
    plus a small change per frame. Per frame also the camera; one focal length for all frames.
  - Data terms, in units of the outline's size: model points must fall inside the outline; outline points must have a
    model point near them; named points must fall on the keypoints found in the frame.
Writes OUT/fit.npz, fit.json, sheet_*.jpg (the model's outline over the frames), whole_rest.npz and whole_stand.npz
(the fitted cat at rest and in one frame's stand, in page_cat_whole.npz's layout, for c7_views.py).
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from home_coat import load_page  # noqa: E402

D = "/scratch/CLUSTER/USER/claude-pets"
PAGE, WHOLE = D + "/experiments_c7/in", D + "/experiments_c7/r1h/page_cat_whole.npz"
JOINTS, KPF = D + "/experiments_c7/fit/template_joints.npz", D + "/experiments_c7/fit/kp.npz"
DB = D + "/code/lab4d/database/processed"
JPEG, ANNOT = DB + "/JPEGImages/Full-Resolution/cat-c73-0000", DB + "/Annotations/Full-Resolution/cat-c73-0000"
MID, Y0 = -0.008, -0.186  # the body's midline (x) and the spine line (y, down is +)
LEGS = [(5, 6, 7), (9, 10, 11), (18, 19, 20), (22, 23, 24)]  # top, middle, paw bone: front +x, front -x, hind +x, hind -x
FREE = [0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 18, 19, 20, 22, 23, 24]  # bones that may turn
LEGB = [b for leg in LEGS for b in leg]
SNAMES = ["torso width", "torso depth", "head", "tail", "front leg length", "front leg thickness", "hind leg length", "hind leg thickness",
          "front upper leg length", "hind upper leg length", "belly sag (x 5 cm)", "girth (x 5 cm)"]
UPPER, SWING = os.environ.get("UPPER") == "1", float(os.environ.get("SWING", 1))
BELLY = os.environ.get("BELLY") == "1"
NECK = os.environ.get("NECK") == "1"  # a neck joint (bone 25) between the trunk and the head (hand-shaped body, pose fix)
NB = 26 if NECK else 25
NECKJ = [-0.008, -0.159, -0.22]  # the base of the neck: on the midline, 2.7 cm under the back line
NS = 12 if BELLY else (10 if UPPER else 8)
NSC = min(NS, 10)  # the first NSC numbers are scales (kept as logarithms); the rest are amounts
MODE_UNIT = 0.05
BOUNDS = [(0.75, 1.4), (0.75, 1.4), (0.65, 1.3), (0.65, 1.3), (0.85, 1.15), (0.9, 1.35), (0.85, 1.15), (0.9, 1.35), (0.85, 1.15), (0.85, 1.15),
          (0.0, 2.2), (0.0, 1.6)]  # rerun 2
SWINGB = [0, 1, 2] + LEGB  # spine and legs: bones whose twist and sideways bend the SWING option holds down
LM = {"nose": [0.0107, -0.1142, -0.3313], "right_earend": [-0.0611, -0.2157, -0.3361], "left_earend": [0.0657, -0.2227, -0.2949],
      "back_base": [0.011, -0.1577, -0.2027], "back_middle": [0.0288, -0.1702, -0.0558], "tail_base": [0.0317, -0.177, 0.0955]}
PAWKP = ["front_left_paw", "front_right_paw", "back_left_paw", "back_right_paw"]  # the animal's left is +x
FOCAL0, WK = 1500.0, 1e3  # first guess of the focal length (pixels of the 1920-wide frame); scale of the data terms
NSUB = 6000  # points used in the fitting steps
T = torch.float32


def sstep(a, b, x):
    t = ((x - a) / (b - a)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def rodrigues(r):
    """(...,3) axis-angle -> (...,3,3)"""
    th = torch.sqrt((r * r).sum(-1, keepdim=True) + 1e-12)
    k = r / th
    z = torch.zeros_like(k[..., 0])
    K = torch.stack([z, -k[..., 2], k[..., 1], k[..., 2], z, -k[..., 0], -k[..., 1], k[..., 0], z], -1).reshape(r.shape[:-1] + (3, 3))
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, dtype=r.dtype) + s * K + (1 - c) * (K @ K)


def values(logs):
    """the fitted vector -> the shape numbers: scales are kept as logarithms, soft-tissue amounts as they are"""
    return torch.cat([torch.exp(logs[:NSC]), logs[NSC:]])


class Template:
    def __init__(self):
        w = np.load(WHOLE)
        X, self.F, self.UV, nb = w["X"].astype(np.float64), w["F"].astype(np.int64), w["UV"], int(w["n_body"])
        _, B = load_page(PAGE, "a2s_cat")
        si, sw = B["skin_idx"].astype(int), B["skin_w"].astype(np.float64)
        assert len(si) == nb
        Wb = np.zeros((nb, 25))
        np.add.at(Wb, (np.repeat(np.arange(nb), 4), si.ravel()), sw.ravel())
        Wb /= Wb.sum(1, keepdims=True)
        z = np.load(JOINTS)
        J, self.par = z["Jr"].astype(np.float64).copy(), z["parents"].astype(int)
        if NECK:
            J, self.par = np.vstack([J, NECKJ]), np.append(self.par, 2)
            self.par[3] = 25
        self.order = [b for b in range(NB) if b != 3] + [3]  # parents before children
        # the head: body points near the head piece, bone 3, its joint at the neck ring
        d = cKDTree(X[nb:]).query(X[:nb])[0]
        hb = 1 - (np.clip((d - 0.01) / 0.04, 0, 1) ** 2 * (3 - 2 * np.clip((d - 0.01) / 0.04, 0, 1)))
        ring = (hb > 0.3) & (hb < 0.7)
        J[3] = X[:nb][ring].mean(0)
        h = np.concatenate([hb, np.ones(len(X) - nb)])
        W = np.zeros((len(X), NB))
        W[:nb, :25] = Wb * (1 - hb)[:, None]
        if not NECK:
            W[:, 3] += h
        if NECK:  # ahead of the neck's base and above the chest, fading in; the head keeps its own bone
            u = lambda a, b, x: (lambda q: q * q * (3 - 2 * q))(np.clip((x - a) / (b - a), 0, 1))  # noqa: E731
            mn = u(-0.215, -0.27, X[:, 2]) * u(Y0 + 0.145, Y0 + 0.095, X[:, 1])
            W[:, :25] *= (1 - mn)[:, None]
            W[:, 3] += h
            W[:, 25] = (1 - h) * mn
            assert np.allclose(W.sum(1), 1, atol=1e-6)
        lam = np.zeros((len(X), 4))
        for k, (bt, bm, bp) in enumerate(LEGS):
            lam[:nb, k] = (Wb[:, bm] + Wb[:, bp] + (Wb[:, bt] if UPPER else 0)) * (1 - hb)
        tau = np.zeros(len(X))
        tau[:nb] = Wb[:, 13:17].sum(1) * (1 - hb)
        # soft tissue of the trunk (rerun 2): where the belly can sag and where the trunk can widen
        trunk = np.zeros(len(X))
        trunk[:nb] = Wb[:, :3].sum(1) * (1 - hb)
        core = trunk > 0.8
        yb, z0, z1 = np.percentile(X[core, 1], 98), np.percentile(X[core, 2], 2), np.percentile(X[core, 2], 98)
        ss = lambda a, b, x: (lambda u: u * u * (3 - 2 * u))(np.clip((x - a) / (b - a), 0, 1))  # noqa: E731
        along = ss(z0, z0 + 0.08, X[:, 2]) * (1 - ss(z1 - 0.08, z1, X[:, 2]))
        self.msag = trunk * ss(Y0 + 0.04, yb - 0.01, X[:, 1]) * along
        self.mgirth = trunk * ss(Y0 + 0.02, Y0 + 0.10, X[:, 1]) * along * np.tanh((X[:, 0] - MID) / 0.02)
        self.X, self.J, self.W, self.h, self.lam, self.tau, self.nb = X, J, W, h, lam, tau, nb
        # joints' own memberships
        self.hJ, self.tauJ, self.lamJ = np.zeros(NB), np.zeros(NB), np.zeros((NB, 4))
        self.hJ[3] = 1
        self.tauJ[13:17] = 1
        for k, (_, bm, bp) in enumerate(LEGS):
            self.lamJ[bm, k] = self.lamJ[bp, k] = 1
        # named points: vertex numbers
        tree = cKDTree(X)
        self.lm = {n: int(tree.query(p)[1]) for n, p in LM.items()}
        tail = np.where(tau > 0.5)[0]
        self.lm["tail_end"] = int(tail[np.argmin(X[tail, 1])])
        for k, name in enumerate(PAWKP):
            leg = np.where(lam[:, k] > 0.5)[0]
            low = leg[X[leg, 1] > X[leg, 1].max() - 0.02]
            self.lm[name] = int(low[np.argmin(np.linalg.norm(X[low] - X[low].mean(0), axis=1))])
        self.edges = np.unique(np.sort(np.concatenate([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]]), 1), axis=0)
        self.centre = X[:nb].mean(0)
        if os.environ.get("REST"):  # a rest shape made elsewhere (c7_round.py): same points, faces and skin; its own joints if it has them
            r = np.load(os.environ["REST"])
            assert r["X"].shape == X.shape
            self.X = r["X"].astype(np.float64)
            if "J" in r.files:
                self.J = np.vstack([r["J"][:25].astype(np.float64), J[25:]])
        self.t = {k: torch.tensor(getattr(self, k), dtype=T) for k in ("X", "J", "W", "h", "lam", "tau", "hJ", "tauJ", "lamJ", "centre", "msag", "mgirth")}

    def shape(self, X, h, tau, lam, s, soft=None):
        """rest points X (N,3) with their memberships -> the reshaped rest points; s: the shape numbers; soft: the
        points' belly and girth memberships (None for joints, which soft tissue does not move)"""
        J = self.t["J"]

        def body(P):
            return torch.stack([MID + s[0] * (P[:, 0] - MID), Y0 + s[1] * (P[:, 1] - Y0), P[:, 2]], 1)
        Bd = body(X)
        out = Bd
        for k, (bt, bm, bp) in enumerate(LEGS):
            slo, sth = (s[4], s[5]) if k < 2 else (s[6], s[7])
            jt, jm, jp = J[bt], J[bm], J[bp]
            t = (X[:, 1] - jm[1]) / (jp[1] - jm[1])
            ax, az = jm[0] + t * (jp[0] - jm[0]), jm[2] + t * (jp[2] - jm[2])
            if UPPER:  # the leg hangs from its top joint: upper part scaled in length only, below the middle joint as before
                sup = s[8] if k < 2 else s[9]
                Bt = body(jt[None])[0]
                ymid = Bt[1] + sup * (jm[1] - jt[1])
                tu = ((X[:, 1] - jt[1]) / (jm[1] - jt[1])).clamp(0, 1)  # 0 at the top joint, 1 at the knee
                aux, auz = jt[0] + tu * (jm[0] - jt[0]), jt[2] + tu * (jm[2] - jt[2])
                Up = torch.stack([MID + s[0] * (aux - MID) + (s[0] + (sth - s[0]) * tu) * (X[:, 0] - aux), Bt[1] + sup * (X[:, 1] - jt[1]),
                                  auz + (1 + (sth - 1) * tu) * (X[:, 2] - auz)], 1)
                Bm0 = body(jm[None])[0]
                Lo = torch.stack([Bm0[0] + t * (jp[0] - jm[0]) + sth * (X[:, 0] - ax), ymid + slo * (X[:, 1] - jm[1]),
                                  Bm0[2] + t * (jp[2] - jm[2]) + sth * (X[:, 2] - az)], 1)
                below = sstep(jm[1] - 0.015, jm[1] + 0.015, X[:, 1])[:, None]
                L = Up + below * (Lo - Up)
                out = out + (lam[:, k] * sstep(jt[1] - 0.005, jt[1] + 0.02, X[:, 1]))[:, None] * (L - Bd)
                continue
            Bm = body(jm[None])[0]
            L = torch.stack([Bm[0] + t * (jp[0] - jm[0]) + sth * (X[:, 0] - ax), Bm[1] + slo * (X[:, 1] - jm[1]),
                             Bm[2] + t * (jp[2] - jm[2]) + sth * (X[:, 2] - az)], 1)
            out = out + (lam[:, k] * sstep(jm[1] - 0.015, jm[1] + 0.015, X[:, 1]))[:, None] * (L - Bd)
        out = out + h[:, None] * (body(J[3][None]) + s[2] * (X - J[3]) - Bd)
        out = out + tau[:, None] * (body(J[13][None]) + s[3] * (X - J[13]) - Bd)
        if BELLY and soft is not None:
            z = torch.zeros_like(soft[0])
            out = out + MODE_UNIT * torch.stack([s[11] * soft[1], s[10] * soft[0], z], 1)
        return out

    def shaped(self, logs, sel=None):
        s = values(logs)
        t = self.t
        pick = (lambda a: a) if sel is None else (lambda a: a[sel])
        return (self.shape(pick(t["X"]), pick(t["h"]), pick(t["tau"]), pick(t["lam"]), s, (pick(t["msag"]), pick(t["mgirth"]))),
                self.shape(t["J"], t["hJ"], t["tauJ"], t["lamJ"], s))

    def pose(self, Xs, Js, rot, sel=None):
        """reshaped rest points and joints, rot (F,25,3) axis-angle per bone -> posed points (F,V,3)"""
        W = self.t["W"] if sel is None else self.t["W"][sel]
        R = rodrigues(rot)
        A, P = [None] * NB, [None] * NB
        for b in self.order:
            p = self.par[b]
            if p < 0:
                A[b], P[b] = R[:, b], Js[b].expand(len(rot), 3)
            else:
                A[b] = A[p] @ R[:, b]
                P[b] = P[p] + (A[p] @ (Js[b] - Js[p])[None, :, None]).squeeze(-1)
        A, P = torch.stack(A, 1), torch.stack(P, 1)
        Tr = P - (A @ Js[None, :, :, None]).squeeze(-1)
        M = (W @ A.reshape(len(rot), NB, 9)).reshape(len(rot), -1, 3, 3)
        return (M @ Xs[None, :, :, None]).squeeze(-1) + W @ Tr


def project(V, rc, tc, focal, centre, wh):
    """posed points (F,V,3), camera turn rc and shift tc (F,3) -> pixels (F,V,2), depth (F,V)"""
    Xc = (rodrigues(rc)[:, None] @ (V - centre)[..., None]).squeeze(-1) + tc[:, None]
    z = Xc[..., 2].clamp_min(0.05)
    return torch.stack([focal * Xc[..., 0] / z + wh[0] / 2, focal * Xc[..., 1] / z + wh[1] / 2], -1), Xc[..., 2]


def raster(uv, F, wh, scale=0.5):
    """filled outline of the projected mesh at scale -> bool (h, w)"""
    h, w = int(wh[1] * scale), int(wh[0] * scale)
    img = np.zeros((h, w), np.uint8)
    pts = np.round(uv[F] * scale * 8).astype(np.int32)
    ok = (np.abs(pts).max((1, 2)) < 8 * 8000)
    for tri in pts[ok]:  # one by one: filled together, overlapping triangles would cancel (even-odd rule)
        cv2.fillConvexPoly(img, tri, 1, shift=3)
    return img > 0


def frame_terms(mask, nb=500):
    """a full-size bool outline -> distance outside it (half size, in full-size pixels), outline points (full-size
    pixels, those on the picture's edge left out), size (square root of the area)"""
    m2 = cv2.resize(mask.astype(np.uint8), (mask.shape[1] // 2, mask.shape[0] // 2), interpolation=cv2.INTER_NEAREST)
    dt = cv2.distanceTransform(1 - m2, cv2.DIST_L2, 5) * 2.0
    cs, _ = cv2.findContours(m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)[:, 0, :].astype(np.float64)
    keep = (c[:, 0] > 2) & (c[:, 0] < m2.shape[1] - 3) & (c[:, 1] > 2) & (c[:, 1] < m2.shape[0] - 3)
    c = c[keep]
    c = c[np.round(np.linspace(0, len(c) - 1, nb)).astype(int)] * 2 + 1
    ys, xs = np.nonzero(m2)
    box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) * 2.0
    return dt.astype(np.float32), c.astype(np.float32), float(np.sqrt(m2.sum() * 4.0)), box


class Data:
    """frames: outlines' terms and keypoints"""

    def __init__(self, masks, kps, wh, names):
        self.wh, self.masks, self.n = wh, masks, len(masks)
        tt = [frame_terms(m) for m in masks]
        self.dt = torch.tensor(np.stack([t[0] for t in tt]))[:, None]
        self.bd = torch.tensor(np.stack([t[1] for t in tt]))
        self.size = torch.tensor([t[2] for t in tt], dtype=T)
        self.box = np.stack([t[3] for t in tt])
        self.kp = torch.tensor(kps, dtype=T)  # (F, K, 3)
        self.names = names


class Fit:
    def __init__(self, tpl, data, seed=0):
        self.tpl, self.data = tpl, data
        self.gen = torch.Generator().manual_seed(seed)
        n = data.n
        self.logs = torch.zeros(NS, dtype=T, requires_grad=True)
        self.aniso = torch.ones(NB, 3, dtype=T)  # how hard each bone's turn about x, y, z is pulled to zero
        self.aniso[SWINGB, 1:] = SWING
        self.stand = torch.zeros(NB, 3, dtype=T, requires_grad=True)
        self.delta = torch.zeros(n, NB, 3, dtype=T, requires_grad=True)
        self.rc = torch.zeros(n, 3, dtype=T, requires_grad=True)
        self.tc = torch.zeros(n, 3, dtype=T, requires_grad=True)
        self.logf = torch.zeros(1, dtype=T, requires_grad=True)
        self.free = torch.zeros(NB, 1, dtype=T)
        self.free[FREE + ([25] if NECK else [])] = 1
        self.lmi = torch.tensor([tpl.lm[k] for k in data.names])
        # the fitting steps use a fixed subset of the points (the named points first); the scores use all of them
        rest = torch.randperm(len(tpl.X), generator=self.gen)[:NSUB]
        self.sub = torch.cat([self.lmi, rest])
        self.lms = torch.arange(len(self.lmi))

    def verts(self, idx, use_delta=True, sel=None):
        Xs, Js = self.tpl.shaped(self.logs, sel)
        rot = (self.stand[None] + (self.delta[idx] if use_delta else 0)) * self.free
        return self.tpl.pose(Xs, Js, rot.expand(len(idx), NB, 3) if not use_delta else rot, sel)

    def pixels(self, idx, use_delta=True, sel=None):
        V = self.verts(idx, use_delta, sel)
        uv, z = project(V, self.rc[idx], self.tc[idx], FOCAL0 * torch.exp(self.logf), self.tpl.t["centre"], self.data.wh)
        return uv, z

    def loss(self, idx, use_delta=True, nsub=3000, parts=False):
        d = self.data
        uv, z = self.pixels(idx, use_delta, self.sub)
        size = d.size[idx]
        wh = torch.tensor(d.wh, dtype=T)
        g = ((uv + 0.5) / wh * 2 - 1)[:, :, None, :]
        dist = torch.nn.functional.grid_sample(d.dt[idx], g, mode="bilinear", padding_mode="border", align_corners=False)[:, 0, :, 0]
        inside_pic = ((uv > 0) & (uv < wh)).all(-1).float()
        l_in = ((dist / size[:, None]) ** 2 * inside_pic).sum(1) / inside_pic.sum(1).clamp_min(1)
        sub = torch.randperm(uv.shape[1], generator=self.gen)[:nsub]
        cd = torch.cdist(d.bd[idx], uv[:, sub])
        l_cov = ((cd.min(2)[0] / size[:, None]) ** 2).mean(1)
        kp = d.kp[idx]
        e = torch.sqrt(((uv[:, self.lms] - kp[..., :2]) ** 2).sum(-1) + 1e-6) / size[:, None]
        hub = torch.where(e < 0.05, 0.5 * e * e, 0.05 * (e - 0.025))
        conf = kp[..., 2] * (kp[..., 2] > 0.3)
        l_kp = (conf * hub).sum(1) / conf.sum(1).clamp_min(1e-6)
        data_term = WK * (l_in + l_cov + 2.0 * l_kp).mean()
        rot = (self.stand[None] + self.delta[idx]) * self.free
        ang = torch.sqrt((rot[:, LEGB] ** 2).sum(-1) + 1e-12)
        prior = 0.05 * (self.logs[:NSC] ** 2).sum() + 0.02 * (self.aniso * self.stand ** 2).sum() \
            + 0.3 * (self.aniso.clamp(max=10) * self.delta[idx] ** 2).sum((1, 2)).mean() \
            + 20.0 * (torch.relu(ang - np.radians(55)) ** 2).sum(1).mean() + 5.0 * self.logf[0] ** 2
        if BELLY:  # rerun 2: bones near the template's, soft tissue inside its range
            v = values(self.logs)
            lo, hi = torch.tensor([b[0] for b in BOUNDS], dtype=T), torch.tensor([b[1] for b in BOUNDS], dtype=T)
            prior = prior + 2000.0 * ((torch.relu(v - hi) ** 2).sum() + (torch.relu(lo - v) ** 2).sum())
        elif UPPER:  # rerun 1: the shape numbers stay inside T2's range, 0.6 to 1.6
            prior = prior + 200.0 * ((torch.relu(self.logs - np.log(1.55)) ** 2).sum() + (torch.relu(np.log(0.63) - self.logs) ** 2).sum())
        if parts:
            return {"inside": float(WK * l_in.mean()), "covered": float(WK * l_cov.mean()), "keypoints": float(WK * 2 * l_kp.mean()),
                    "prior": float(prior)}
        return data_term + prior

    def run(self, idx, params, steps, lr, use_delta=True, tag="", smooth=False):
        opt = torch.optim.Adam([{"params": [p], "lr": l} for p, l in zip(params, lr)])
        idx = torch.as_tensor(idx)
        for it in range(steps):
            opt.zero_grad()
            L = self.loss(idx, use_delta)
            if smooth and len(idx) > 2:
                L = L + 0.5 * ((self.delta[idx][1:] - self.delta[idx][:-1]) ** 2).sum((1, 2)).mean()
            L.backward()
            opt.step()
            if tag and (it % 100 == 0 or it == steps - 1):
                with torch.no_grad():
                    p = self.loss(idx, use_delta, parts=True)
                print("  %s step %3d: loss %.3f (%s)" % (tag, it, float(L), ", ".join("%s %.3f" % kv for kv in p.items())), flush=True)

    # ---- cameras
    def start_camera(self, i, yaw_deg, pitch_deg=10.0):
        """frame i's camera: the cat turned yaw about the vertical, seen from pitch above level, placed on the outline's box"""
        a, e = np.radians(yaw_deg), np.radians(pitch_deg)
        Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
        rv = cv2.Rodrigues(Rx @ Ry)[0][:, 0]
        x0, y0, x1, y1 = self.data.box[i]
        X = self.tpl.X - self.tpl.centre
        ext = np.linalg.norm(X.max(0) - X.min(0)) * 0.75
        dist = FOCAL0 * ext / max(x1 - x0, y1 - y0)
        t = np.array([((x0 + x1) / 2 - self.data.wh[0] / 2) * dist / FOCAL0, ((y0 + y1) / 2 - self.data.wh[1] / 2) * dist / FOCAL0, dist])
        with torch.no_grad():
            self.rc[i] = torch.tensor(rv, dtype=T)
            self.tc[i] = torch.tensor(t, dtype=T)

    def cameras(self, order):
        """first frame: the best of 12 turns about the vertical; then each frame from the one before"""
        best = None
        i0 = order[0]
        for yaw in range(0, 360, 30):
            self.start_camera(i0, yaw)
            self.run([i0], [self.rc, self.tc], 80, [0.03, 0.015], use_delta=False)
            with torch.no_grad():
                L = float(self.loss(torch.tensor([i0]), False))
            if best is None or L < best[0]:
                best = (L, yaw, self.rc[i0].detach().clone(), self.tc[i0].detach().clone())
            print("  first frame, start turn %3d: loss %.3f" % (yaw, L), flush=True)
        with torch.no_grad():
            self.rc[i0], self.tc[i0] = best[2], best[3]
        print("  first frame: start turn %d kept" % best[1], flush=True)
        for a, b in zip(order[:-1], order[1:]):
            with torch.no_grad():
                self.rc[b] = self.rc[a]
                x0, y0, x1, y1 = self.data.box[b]
                dist = float(self.tc[a, 2])
                self.tc[b] = torch.tensor([((x0 + x1) / 2 - self.data.wh[0] / 2) * dist / FOCAL0, ((y0 + y1) / 2 - self.data.wh[1] / 2) * dist / FOCAL0, dist], dtype=T)
            self.run([b], [self.rc, self.tc], 50, [0.01, 0.005], use_delta=False)

    # ---- numbers
    @torch.no_grad()
    def score(self, idx):
        d, out = self.data, []
        uv, _ = self.pixels(torch.as_tensor(idx))
        uv = uv.numpy()
        for k, i in enumerate(idx):
            m = raster(uv[k], self.tpl.F, d.wh)
            r = cv2.resize(d.masks[i].astype(np.uint8), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            kp = d.kp[i].numpy()
            vis = kp[:, 2] > 0.5
            L = max(d.box[i][2] - d.box[i][0], d.box[i][3] - d.box[i][1])
            e = np.linalg.norm(uv[k][self.lmi.numpy()] - kp[:, :2], axis=1) / L
            out.append({"frame": int(i), "iou": float((m & r).sum() / max((m | r).sum(), 1)), "kp_median": float(np.median(e[vis])) if vis.any() else None,
                        "kp_each": {n: (round(float(x), 4) if v else None) for n, x, v in zip(d.names, e, vis)}})
        return out

    @torch.no_grad()
    def anatomy(self, idx):
        Xs, Js = self.tpl.shaped(self.logs)
        rot = (self.stand[None] + self.delta[torch.as_tensor(idx)]) * self.free
        V = self.tpl.pose(Xs, Js, rot).numpy()
        E = self.tpl.edges
        rest = np.linalg.norm(Xs.numpy()[E[:, 0]] - Xs.numpy()[E[:, 1]], axis=1)
        st = np.linalg.norm(V[:, E[:, 0]] - V[:, E[:, 1]], axis=2) / np.maximum(rest, 1e-9)
        ang = np.degrees(np.linalg.norm(rot.numpy()[:, LEGB], axis=2))
        tw = (rot.numpy()[:, SWINGB, 1:] ** 2).sum(-1) ** 0.5
        return {"shape": {n: round(float(v), 3) for n, v in zip(SNAMES, values(self.logs).numpy())},
                "legs_spine_twist_or_sideways_deg_95th": float(np.degrees(np.percentile(tw, 95))),
                "leg_bone_turn_deg_max": float(ang.max()), "leg_bone_turn_deg_95th": float(np.percentile(ang, 95)),
                "skin_stretch_95th": float(np.percentile(st, 95)), "skin_stretch_99th": float(np.percentile(st, 99)),
                "head_turn_deg_median": float(np.degrees(np.median(np.linalg.norm(rot.numpy()[:, 3], axis=1)))),
                "focal": float(FOCAL0 * np.exp(self.logf.numpy()[0]))}


def sheet(fit, idx, images, path, cols=6):
    """the model's outline (magenta) and the real one (green) on the frames"""
    with torch.no_grad():
        uv, _ = fit.pixels(torch.as_tensor(idx))
    tiles = []
    for k, i in enumerate(idx):
        im = images[i].copy()
        m = raster(uv[k].numpy(), fit.tpl.F, fit.data.wh, 1.0).astype(np.uint8)
        for mm, col in ((fit.data.masks[i].astype(np.uint8), (0, 255, 0)), (m, (255, 0, 255))):
            cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, cs, -1, col, 3)
        x0, y0, x1, y1 = fit.data.box[i]
        c = max(x1 - x0, y1 - y0) * 0.62
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        a, b, e, g = int(max(0, cx - c)), int(max(0, cy - c)), int(min(im.shape[1], cx + c)), int(min(im.shape[0], cy + c))
        t = cv2.resize(im[b:g, a:e], (360, 360))
        cv2.putText(t, str(fit.data.label[i]), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(path, np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def fit_all(tpl, data, images, out, shape_on, hold):
    it1, it2, ith = [int(os.environ.get(k, v)) for k, v in (("IT1", 300), ("IT2", 300), ("ITH", 200))]
    f = Fit(tpl, data, int(os.environ.get("SEED", 0)))
    n = data.n
    test = [i for i in range(n) if i % hold == hold - 1]
    train = [i for i in range(n) if i not in test]
    print("frames %d: %d for the fit, %d left out; shape %s" % (n, len(train), len(test), "free" if shape_on else "kept as the template's"), flush=True)
    import time
    t0 = time.time()
    f.cameras(list(range(n)))
    print("cameras: %.0f s" % (time.time() - t0), flush=True)
    sc0 = f.score(list(range(n)))
    print("after the cameras alone (template's shape and rest pose): overlap median %.3f" % np.median([s["iou"] for s in sc0]), flush=True)
    shape_p, shape_lr = ([f.logs], [0.01]) if shape_on else ([], [])
    f.run(train, [f.rc, f.tc, f.stand, f.logf] + shape_p, it1, [0.005, 0.003, 0.01, 0.003] + shape_lr, use_delta=False, tag="joint")
    f.run(train, [f.rc, f.tc, f.stand, f.logf, f.delta] + shape_p, it2, [0.003, 0.002, 0.005, 0.002, 0.01] + [l / 2 for l in shape_lr], tag="per frame", smooth=True)
    with torch.no_grad():  # a left-out frame starts from the change of the fitted frame before it
        for i in test:
            f.delta[i] = f.delta[i - 1]
    f.run(test, [f.rc, f.tc, f.delta], ith, [0.005, 0.003, 0.01], tag="left out")
    s_tr, s_te = f.score(train), f.score(test)
    res = {"frames": n, "train": train, "left_out": test, "shape_free": bool(shape_on),
           "iou_train_median": float(np.median([s["iou"] for s in s_tr])), "iou_left_out_median": float(np.median([s["iou"] for s in s_te])),
           "iou_left_out_min": float(np.min([s["iou"] for s in s_te])), "iou_left_out": [round(s["iou"], 4) for s in s_te],
           "kp_left_out_median": float(np.median([s["kp_median"] for s in s_te if s["kp_median"] is not None])),
           "anatomy": f.anatomy(list(range(n))), "per_frame": s_tr + s_te, "iou_cameras_only_median": float(np.median([s["iou"] for s in sc0]))}
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_frame", "train", "left_out")}, indent=1), flush=True)
    json.dump(res, open(os.path.join(out, "fit.json"), "w"), indent=1)
    np.savez(os.path.join(out, "fit.npz"), logs=f.logs.detach().numpy(), stand=f.stand.detach().numpy(), delta=f.delta.detach().numpy(),
             rc=f.rc.detach().numpy(), tc=f.tc.detach().numpy(), logf=f.logf.detach().numpy(), train=np.array(train), test=np.array(test),
             label=np.array(data.label), free=np.array(FREE + ([25] if NECK else [])), centre=tpl.centre, J=tpl.J, head=tpl.h)
    if images is not None:
        sheet(f, test, images, os.path.join(out, "sheet_left_out.jpg"), cols=5)
        sheet(f, train[:: max(1, len(train) // 12)][:12], images, os.path.join(out, "sheet_fitted.jpg"))
    return f, res


def export(f, out, frame):
    """the fitted cat at rest and in one frame's stand, in page_cat_whole.npz's layout and the page cat's frame"""
    tpl = f.tpl
    with torch.no_grad():
        Xs, Js = tpl.shaped(f.logs)
        V = tpl.pose(Xs, Js, ((f.stand[None] + f.delta[[frame]]) * f.free)).numpy()[0]
    w = np.load(WHOLE)
    for name, X in (("whole_rest", Xs.numpy()), ("whole_stand", V)):
        np.savez(os.path.join(out, name + ".npz"), X=X.astype(np.float64), F=w["F"], UV=w["UV"], n_body=w["n_body"])
    np.save(os.path.join(out, "joints_rest.npy"), Js.numpy())


def selftest(out):
    """a known reshape and stand of the template, drawn from 24 known cameras over 100 degrees, then fitted from nothing"""
    tpl = Template()
    wh = (1920, 1080)
    rng = np.random.default_rng(1)
    true_s = np.array([1.25, 1.30, 0.90, 1.10, 0.80, 1.10, 0.85, 1.10, 0.75, 0.85])[:NS]
    if BELLY:
        true_s = np.array([1.2, 1.2, 0.9, 1.1, 0.9, 1.1, 0.95, 1.1, 0.9, 1.05, 1.2, 0.8])
    stand = np.zeros((NB, 3))
    stand[3] = [0.9, 0.0, 0.0]      # the head turned about the cat's x axis
    stand[14] = [-0.4, 0.0, 0.0]    # the tail
    stand[6] = [0.25, 0, 0]
    stand[19] = [-0.2, 0, 0]
    n = 24
    stub = type("Stub", (), {"n": n, "wh": wh, "names": list(tpl.lm.keys())})()
    f = Fit(tpl, stub)
    with torch.no_grad():
        f.logs[:] = torch.tensor(np.concatenate([np.log(true_s[:NSC]), true_s[NSC:]]), dtype=T)
        f.stand[:] = torch.tensor(stand, dtype=T)
        f.delta[:] = torch.tensor(rng.normal(0, 0.04, (n, NB, 3)), dtype=T)
        f.logf[:] = float(np.log(1400 / FOCAL0))
        for i in range(n):
            a, e = np.radians(-200 + 100 * i / (n - 1)), np.radians(12)
            Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
            f.rc[i] = torch.tensor(cv2.Rodrigues(Rx @ Ry)[0][:, 0], dtype=T)
            f.tc[i] = torch.tensor([rng.normal(0, 0.05), rng.normal(0, 0.03), 1.1 + rng.normal(0, 0.05)], dtype=T)
        uv, _ = f.pixels(torch.arange(n))
        uv = uv.numpy()
    masks = [raster(uv[i], tpl.F, wh, 1.0) for i in range(n)]
    hb = tpl.h[:tpl.nb]
    print("head: %d body points fully on the head bone, %d in the fade; neck ring joint %s; body points ahead of the ring still on other bones: %d" % (
        (hb > 0.99).sum(), ((hb > 0.01) & (hb < 0.99)).sum(), np.round(tpl.J[3], 3).tolist(), ((hb < 0.5) & (tpl.X[:tpl.nb, 2] < tpl.J[3][2] - 0.03)).sum()), flush=True)
    print("named points:", {k: np.round(tpl.X[v], 3).tolist() for k, v in tpl.lm.items()}, flush=True)
    lmi = np.array([tpl.lm[k] for k in tpl.lm])
    kps = np.concatenate([uv[:, lmi] + rng.normal(0, 6, (n, len(lmi), 2)), np.full((n, len(lmi), 1), 0.8)], 2)
    true_rot = (f.stand[None] + f.delta).detach().numpy().copy()
    data = Data(masks, kps, wh, list(tpl.lm.keys()))
    data.label = ["test %d" % i for i in range(n)]
    g, res = fit_all(tpl, data, None, out, True, 4)
    got = values(g.logs.detach()).numpy()
    print("\nself-test, shape numbers (true, found, ratio):")
    for nm, a, b in zip(SNAMES, true_s, got):
        print("  %-20s %.3f  %.3f  %.3f" % (nm, a, b, b / a))
    hd = np.degrees([np.linalg.norm(true_rot[:, 3], axis=1).mean(), np.linalg.norm((g.stand[None] + g.delta).detach().numpy()[:, 3], axis=1).mean()])
    ok = bool(np.all(np.abs(got / true_s - 1) < 0.10) and res["iou_left_out_median"] >= 0.93)
    print("head turn: true %.0f, found %.0f degrees; focal true 1400, found %.0f" % (hd[0], hd[1], res["anatomy"]["focal"]))
    print("self-test %s (every shape number within 10%% and left-out overlap at least 0.93)" % ("PASSES" if ok else "FAILS"))
    json.dump({"true": true_s.tolist(), "found": got.tolist(), "pass": ok, "iou_left_out_median": res["iou_left_out_median"]}, open(os.path.join(out, "selftest.json"), "w"), indent=1)


def real(out):
    tpl = Template()
    z = np.load(KPF)
    raws, names_all = z["raw"], [str(s) for s in z["names"]]
    names = list(tpl.lm.keys())
    kps = z["kp"][:, [names_all.index(k) for k in names]]
    masks, images = [], []
    for r in raws:
        masks.append(np.load(os.path.join(ANNOT, "%05d.npy" % r), allow_pickle=True) > 0)
        images.append(cv2.imread(os.path.join(JPEG, "%05d.jpg" % r)))
    data = Data(masks, kps, (masks[0].shape[1], masks[0].shape[0]), names)
    data.label = ["raw %d" % r for r in raws]
    f, res = fit_all(tpl, data, images, out, os.environ.get("SHAPE", "1") == "1", int(os.environ.get("HOLD", 4)))
    k105 = int(np.argmin(np.abs(raws - 105)))
    export(f, out, k105)
    print("exported the fitted cat at rest and in the stand of raw %d" % raws[k105], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("THREADS", 8)))
    os.makedirs(sys.argv[2], exist_ok=True)
    {"selftest": selftest, "fit": real}[sys.argv[1]](sys.argv[2])
