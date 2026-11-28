"""Shared helpers for the re-rig (PROTOCOL_CAT.md, "Re-rigging the home cat"): page data, mesh structure, pictures.
Cat frame of the page data: metres, x across the body, y DOWN (paws near y = +0.15), z backwards (head at -z)."""
import json
import os

import numpy as np

PETS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PETS, "viewer", "data")


def blobs(name, folder=DATA):
    """the page's packed data file NAME.bin + NAME.json -> (meta, {blob: array})"""
    meta = json.load(open(os.path.join(folder, name + ".json")))
    raw = open(os.path.join(folder, name + ".bin"), "rb").read() if os.path.exists(os.path.join(folder, name + ".bin")) \
        else b"".join(__import__("base64").b64decode(open(os.path.join(folder, "%s.b64.%d.txt" % (name, i))).read())
                      for i in range(meta.get("chunks", 1)))
    out = {}
    for b in meta["blobs"]:
        out[b["name"]] = np.frombuffer(raw[b["offset"]:b["offset"] + b["bytes"]], dtype=b["dtype"]).reshape(b["shape"])
    return meta, out


def cat():
    """the home cat (Pikachu): rest points, faces, uv, old skin (4 per point)"""
    _, A = blobs("a2s_cat")
    return {k: np.array(A[k]) for k in ("pos", "faces", "uv", "skin_idx", "skin_w", "col")}


def graft():
    _, G = blobs("a2s_graft")
    return {k: np.array(v) for k, v in G.items()}


def weld(P, tol=1e-7):
    """copies of a point at the same place (texture seams) -> (rep index per point, unique count)"""
    key = np.round(P / tol).astype(np.int64)
    _, rep, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return rep[inv.ravel()], len(rep)


def edges(F):
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    return np.unique(E, axis=0)


def cotan_laplacian(P, F):
    """C (positive semi-definite stiffness, cotangent weights) and lumped areas M, both sparse"""
    import scipy.sparse as sp
    n = len(P)
    I, Jj, W = [], [], []
    area = np.zeros(n)
    for k in range(3):
        i, j, o = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
        u, v = P[i] - P[o], P[j] - P[o]
        cr = np.linalg.norm(np.cross(u, v), axis=1)
        cot = (u * v).sum(1) / np.maximum(cr, 1e-12)
        I += [i, j, i, j]; Jj += [j, i, i, j]; W += [-cot / 2, -cot / 2, cot / 2, cot / 2]
    tri = np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1) / 2
    for k in range(3):
        np.add.at(area, F[:, k], tri / 3)
    C = sp.csr_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(Jj))), shape=(n, n))
    return C, sp.diags(area), area


# views: screen x axis, screen y axis (both as (axis, sign)), and the axis+sign pointing TOWARDS the camera
VIEWS = {"side": ((2, 1), (1, 1), (0, 1)),      # from the cat's +x side: head on the left
         "side_l": ((2, -1), (1, 1), (0, -1)),  # from the -x side: head on the right
         "front": ((0, -1), (1, 1), (2, -1)),   # from in front of the head
         "top": ((0, 1), (2, 1), (1, -1))}      # from above (y is down)


def render(P, F, col=None, view="side", size=(900, 520), box=None, lines=(), points=(), light=(0.3, -0.8, -0.5)):
    """flat-shaded orthographic picture, painter's order. lines: [(p, q, bgr)], points: [(p, bgr, radius)], same frame
    as P. box: ((x0, y0), (x1, y1)) in screen units (metres) to share a scale between pictures. Returns a BGR image."""
    import cv2
    (a0, s0), (a1, s1), (ad, sd) = VIEWS[view]
    scr = lambda q: np.c_[q[:, a0] * s0, q[:, a1] * s1]
    X = scr(P)
    lo, hi = (X.min(0), X.max(0)) if box is None else (np.array(box[0]), np.array(box[1]))
    W, H = size
    s = min((W - 40) / (hi[0] - lo[0]), (H - 40) / (hi[1] - lo[1]))
    to = lambda q: (np.c_[(q[:, 0] - lo[0]) * s + 20, (q[:, 1] - lo[1]) * s + 20]).round().astype(np.int32)
    img = np.full((H, W, 3), 245, np.uint8)
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    sh = np.abs(n @ (np.array(light) / np.linalg.norm(light))) * 0.7 + 0.3
    base = np.full((len(F), 3), 200.0) if col is None else col[F].mean(1)
    c = (base * sh[:, None]).clip(0, 255).astype(np.uint8)
    order = np.argsort((P[:, ad] * sd)[F].mean(1))  # far first
    Q = to(X)
    for f in order:
        cv2.fillConvexPoly(img, Q[F[f]], tuple(int(v) for v in c[f]), lineType=cv2.LINE_AA)
    for p, q, bgr in lines:
        a, b = to(scr(np.array([p]))), to(scr(np.array([q])))
        cv2.line(img, tuple(int(v) for v in a[0]), tuple(int(v) for v in b[0]), bgr, 2, cv2.LINE_AA)
    for p, bgr, r in points:
        a = to(scr(np.array([p])))
        cv2.circle(img, tuple(int(v) for v in a[0]), r, bgr, -1, cv2.LINE_AA)
    return img
