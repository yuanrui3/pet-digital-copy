"""Can the image-to-3D body bend? Hind legs only (PROTOCOL_CAT.md, "Can the new body bend?"). CPU.
python i3d_legs.py ROOT OUT [ADJUST]    ADJUST: a json with changed numbers (joints, cores), for the named adjustments
Frame of the shape: x back, y up, z the cat's left; body diagonal = 2. Writes grey and bone-coloured sheets and report.json."""
import sys, os, json, time
import numpy as np, scipy.sparse as sp, cv2, torch
from scipy import ndimage as nd
D, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True); T0 = time.time(); torch.set_num_threads(6)
C = dict(  # hip, knee, hock, toe joint, toe tip
    # left out of the public copy (set on a creator's private footage or on a shape made from it). Fill in your own: L and R five [x, y, z] points each (hip, knee, hock, toe joint, toe tip),
    # core four radii, belly_x, back_y and tail [x, y, z] as used below (the trunk's and the rump's fixed core)
    L=None, R=None, core=None, cut=[[.25, .85], [.2, .85], [.15, .8], [.35, 1.]], belly_x=None, back_y=None, tail=None)
if len(sys.argv) > 3 and sys.argv[3].endswith("json"): C.update(json.load(open(sys.argv[3])))
JL, JR = np.array(C["L"]), np.array(C["R"]); yaw = 0.   # how far the made shape stands turned; set your own
LAT = np.array([-np.sin(yaw), 0, np.cos(yaw)]); unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
mir = lambda d: d - 2 * (d @ LAT)[..., None] * LAT; dirs = lambda J: unit(np.diff(J, axis=0))


def slerp(a, b, t):
    w = np.arccos(np.clip((a * b).sum(-1), -1, 1))[:, None]; s = np.where(w < 1e-6, 1, np.sin(w))
    return unit(np.where(w < 1e-6, a, (np.sin((1 - t) * w) * a + np.sin(t * w) * b) / s))


def turn(a, b):  # the smallest rotation taking direction a to b
    v, c = np.cross(a, b), float(a @ b); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)


STEPS = (0, .25, .5, .75, 1); dL, dR = dirs(JL), dirs(JR); TL = [slerp(dL, mir(dR), t) for t in STEPS]; TR = [slerp(dR, mir(dL), t) for t in STEPS]


def chain(J, target):  # joints and one rotation + shift per segment
    A, b, P = [], [], [J[0]]; d = np.diff(J, axis=0); l = np.linalg.norm(d, axis=1)
    for k in range(4): R = turn(d[k] / l[k], target[k]); A.append(R); b.append(P[k] - R @ J[k]); P.append(P[k] + l[k] * target[k])
    return np.array(A), np.array(b), np.array(P)


def skin(V, W, A, b): return np.einsum("vk,kij,vj->vi", W, A, V, optimize=True) + W @ b


# ---- the new body: harmonic weights inside the solid
z = np.load(D + "/experiments_c7/i3d/vox142.npz"); ins, lo, h, V, F = z["ins"], z["lo"], float(z["h"]), z["V"].astype(np.float64), z["F"].astype(np.int64)
i0 = int((-.2 - lo[0]) / h); sub = ins[i0:]; idx = -np.ones(sub.shape, int); idx[sub] = np.arange(sub.sum()); cells = np.argwhere(sub)
P = (cells + [i0, 0, 0] + .5) * h + lo; n = len(P); lab = -np.ones(n, int)
lab[(P[:, 0] < C["belly_x"]) | (P[:, 1] > C["back_y"]) | ((P[:, 0] > C["tail"][0]) & (P[:, 1] > C["tail"][1]) & (P[:, 2] < C["tail"][2]))] = 0
for s, J in enumerate((JL, JR)):
    for k in range(4):
        a, d = J[k], J[k + 1] - J[k]; t = (P - a) @ d / (d @ d); r = np.linalg.norm(P - a - t[:, None] * d, axis=1)
        lab[(t > C["cut"][k][0]) & (t < C["cut"][k][1]) & (r < C["core"][k])] = 1 + 4 * s + k
print("cells", n, "core cells per bone", np.bincount(lab[lab >= 0], minlength=9), "%.0f s" % (time.time() - T0), flush=True)
I, Jn = [], []
for ax in range(3):
    a = idx[tuple(slice(None, -1) if q == ax else slice(None) for q in range(3))]; b = idx[tuple(slice(1, None) if q == ax else slice(None) for q in range(3))]
    m = (a >= 0) & (b >= 0); I += [a[m], b[m]]; Jn += [b[m], a[m]]
G = sp.csr_matrix((np.ones(sum(map(len, I)), np.float32), (np.concatenate(I), np.concatenate(Jn))), (n, n)); fr = lab < 0; deg = np.asarray(G.sum(1)).ravel()[fr].astype(np.float32)
Wc = np.zeros((n, 9), np.float32); Wc[~fr, lab[~fr]] = 1; Aff, rhs = G[fr][:, fr], G[fr][:, ~fr] @ Wc[~fr]
x = np.full_like(rhs, 1 / 9); mul = lambda v: deg[:, None] * v - Aff @ v; r = rhs - mul(x); q = r / deg[:, None]; p = q.copy(); rz = (r * q).sum(0)
for it in range(700):
    Ap = mul(p); al = rz / ((p * Ap).sum(0) + 1e-20); x += al * p; r -= al * Ap; q = r / deg[:, None]; rn = (r * q).sum(0); p = q + p * (rn / (rz + 1e-20)); rz = rn
    if np.abs(r).max() < 2e-4: break
Wc[fr] = np.clip(x, 0, 1); Wc /= Wc.sum(1, keepdims=True); print("weights: %d rounds, %.0f s" % (it + 1, time.time() - T0), flush=True)
g = np.zeros(sub.shape + (9,), np.float32); g[sub] = Wc; c = ((V - lo) / h - .5 - [i0, 0, 0]).T
den = nd.map_coordinates(sub.astype(np.float32), c, order=1); W = np.stack([nd.map_coordinates(g[..., k], c, order=1) for k in range(9)], 1); W[:, 0] += 1e-6
ahead = V[:, 0] < -.15; W[ahead] = 0; W[ahead, 0] = 1; W = W / W.sum(1, keepdims=True); np.savez_compressed(OUT + "/weights.npz", W=W.astype(np.float32))


def new_body(i):
    AL, bL, PL = chain(JL, TL[i]); AR, bR, PR = chain(JR, TR[i]); return skin(V, W, np.concatenate([np.eye(3)[None], AL, AR]), np.concatenate([np.zeros((1, 3)), bL, bR])), (PL, PR)


# ---- control: the page cat's own skin, the same directions
def page_body():
    sys.path.insert(0, D + "/tools"); from home_coat import load_page
    w = np.load(D + "/experiments_c7/r1h/page_cat_whole.npz"); X, Fp, nb = w["X"].astype(float), w["F"].astype(int), int(w["n_body"]); _, B = load_page(D + "/experiments_c7/in", "a2s_cat")
    si, sw = B["skin_idx"].astype(int), B["skin_w"].astype(float); Wb = np.zeros((len(X), 25)); np.add.at(Wb, (np.repeat(np.arange(nb), 4), si.ravel()), sw.ravel()); Wb[nb:, 3] = 1; Wb /= Wb.sum(1, keepdims=True)
    J = np.load(D + "/experiments_c7/fit/template_joints.npz")["Jr"].astype(float); M = np.array([[0, 0, 1.], [0, -1, 0], [1, 0, 0]]); X, J = X @ M.T, J @ M.T; k = 2 / np.linalg.norm(X.max(0) - X.min(0)); X, J = X * k, J * k
    leg = lambda b: np.vstack([J[b], J[b[-1]] + [-.06, -.02, 0]]); a, b = leg([17, 18, 19, 20]), leg([21, 22, 23, 24]); s = X[:, 2].copy(); s = 1 if a[0, 2] > b[0, 2] else -1
    if s < 0: a, b = b, a
    Wn = np.zeros((len(X), 9)); bl, br = ([17, 18, 19, 20], [21, 22, 23, 24])[::s]; Wn[:, 1:5], Wn[:, 5:9] = Wb[:, bl], Wb[:, br]; Wn[:, 0] = 1 - Wn[:, 1:].sum(1)
    un = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])  # the new body stands turned by yaw; the page body does not
    v = X[Fp]; vol = np.einsum("ij,ij->", v[:, 0], np.cross(v[:, 1], v[:, 2])); Fp = Fp if vol > 0 else Fp[:, ::-1]
    def f(i):
        AL, bL, PL = chain(a, TL[i] @ un.T); AR, bR, PR = chain(b, TR[i] @ un.T); return skin(X, Wn, np.concatenate([np.eye(3)[None], AL, AR]), np.concatenate([np.zeros((1, 3)), bL, bR])), (PL, PR)
    return X, Fp, Wn, f


def rot(az, el):
    a, e = np.radians(az), np.radians(el); return torch.tensor(np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]]) @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]), dtype=torch.float32)


def view(p, n, col, c, az, el, S, k, bones=None):
    R = rot(az, el); q, m = (p - c) @ R.T, n @ R.T; x, y = ((q[:, 0] * k + 1) * S / 2).long(), ((1 - q[:, 1] * k) * S / 2).long(); x, y = torch.cat([x, x + 1, x, x + 1]), torch.cat([y, y, y + 1, y + 1]); q, m, col = q.repeat(4, 1), m.repeat(4, 1), col.repeat(4, 1); ok = (x >= 0) & (x < S) & (y >= 0) & (y < S); idx = (y * S + x)[ok]; d = q[ok, 2]
    zb = torch.full((S * S,), -9.).scatter_reduce(0, idx, d, "amax"); near = d >= zb[idx] - .008; sh = (.28 + .72 * (m[ok] @ torch.tensor([-.35, .55, .76])).clamp(min=0))[near]; i, cs = idx[near], sh[:, None] * col[ok][near]
    o = torch.stack([torch.bincount(i, cs[:, j], minlength=S * S) for j in range(3)], 1).float(); w = torch.bincount(i, minlength=S * S); im = torch.where(w[:, None] > 0, o / w.clamp(min=1)[:, None], torch.tensor(38.)).reshape(S, S, 3).numpy().astype(np.uint8).copy()
    if bones is not None:
        for J in bones:
            u = (torch.tensor(J, dtype=torch.float32) - c) @ R.T; u = np.stack([(u[:, 0] * k + 1) * S / 2, (1 - u[:, 1] * k) * S / 2], 1).astype(int); cv2.polylines(im, [u.reshape(-1, 1, 2)], False, (255, 255, 255), 2)
            for a in u: cv2.circle(im, tuple(int(e) for e in a), 4, (0, 255, 255), -1)
    return im


PAL = torch.tensor([[200, 200, 200], [60, 60, 235], [40, 150, 250], [60, 220, 240], [120, 235, 180], [235, 90, 60], [240, 170, 60], [230, 220, 90], [220, 160, 220]], dtype=torch.float32); rep = {}


def sheet(name, X, Fc, Wx, f, c, k):
    v0 = X[Fc]; e1, e2 = v0[:, 1] - v0[:, 0], v0[:, 2] - v0[:, 0]; nr = np.cross(e1, e2); ar = np.linalg.norm(nr, axis=1); u = unit(e1 + 1e-15); w = np.cross(nr / (ar[:, None] + 1e-15), u); M0 = np.stack([np.stack([(e1 * u).sum(1), (e2 * u).sum(1)], 1), np.stack([0 * ar, (e2 * w).sum(1)], 1)], 1)
    good = ar > np.percentile(ar, 2); inv = np.zeros_like(M0); inv[good] = np.linalg.inv(M0[good]); leg = 1 - Wx[Fc].mean(1)[:, 0]; hind = good & (leg > .02); mix = good & (leg > .1) & (leg < .9)
    vol = lambda v: np.einsum("ij,ij->", v[:, 0], np.cross(v[:, 1], v[:, 2])) / 6
    keep = np.where(v0[:, :, 0].max(1) > c[0] - 1.05 / k)[0]; rng = np.random.default_rng(0); fi = keep[np.searchsorted(np.cumsum(ar[keep]) / ar[keep].sum(), rng.random(1_500_000)).clip(0, len(keep) - 1)]; r = rng.random((len(fi), 2)); s = np.sqrt(r[:, 0]); bc = np.stack([1 - s, s * (1 - r[:, 1]), s * r[:, 1]], 1)
    cw = torch.tensor(np.einsum("ij,ijk->ik", bc, Wx[Fc[fi]]), dtype=torch.float32) @ PAL; grey = torch.full_like(cw, 235); G, B = [], []; ct = torch.tensor(c, dtype=torch.float32); rep[name] = []
    for i, t in enumerate(STEPS):
        Y, bones = f(i); v = Y[Fc]; E = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]], 2) @ inv; e0, e1_, od = (E[:, :, 0] ** 2).sum(1), (E[:, :, 1] ** 2).sum(1), (E[:, :, 0] * E[:, :, 1]).sum(1); sv = np.sqrt((e0 + e1_) / 2 + np.sqrt(((e0 - e1_) / 2) ** 2 + od ** 2))
        rep[name].append(dict(step=t, stretched_1p5=round(float((ar[hind] * (sv[hind] > 1.5)).sum() / ar[hind].sum()), 4), stretched_2=round(float((ar[hind] * (sv[hind] > 2)).sum() / ar[hind].sum()), 4), join_p95=round(float(np.percentile(sv[mix], 95)), 2), volume=round(float(vol(v) / vol(v0)), 4)))
        p = torch.tensor(np.einsum("ij,ijk->ik", bc, v[fi]), dtype=torch.float32); nn = torch.tensor(unit(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]) + 1e-20)[fi], dtype=torch.float32)
        cams = ((0, 0), (180, 0), (235, -15), (0, -89)); G.append(np.vstack([view(p, nn, grey, ct, a, e, 420, k) for a, e in cams])); B.append(np.vstack([view(p, nn, cw, ct, a, e, 420, k, bones) for a, e in cams]))
        cv2.putText(G[-1], ("as made" if t == 0 else "swapped" if t == 1 else "%d%%" % (100 * t)) if name == "new" else "step %d" % (i + 1), (10, 28), 0, .8, (255, 255, 255), 2)
    cv2.imwrite(OUT + "/%s_grey.jpg" % name, np.hstack(G), [1, 90]); cv2.imwrite(OUT + "/%s_bones.jpg" % name, np.hstack(B), [1, 88]); print(name, json.dumps(rep[name]), "%.0f s" % (time.time() - T0), flush=True)


sheet("new", V, F, W, new_body, [.38, -.06, -.06], 1.75)
if "nopage" in sys.argv: json.dump(rep, open(OUT + "/report.json", "w"), indent=1); print("LEGS DONE"); sys.exit()
X, Fp, Wn, f = page_body(); cx = X[:, 0].max(); print("page body bounds", X.min(0).round(2), X.max(0).round(2)); sheet("page", X, Fp, Wn, f, [float(np.median(X[:, 0]) + .12), float((X[:, 1].min() + .47)), 0.], 1.75)
json.dump(rep, open(OUT + "/report.json", "w"), indent=1); print("LEGS DONE %.0f s" % (time.time() - T0))
