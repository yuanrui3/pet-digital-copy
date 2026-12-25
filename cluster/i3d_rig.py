"""Shared pieces for the image-to-3D body's rig (PROTOCOL_CAT.md, "The new body walks, in plain grey"). CPU, numpy + torch.
Standing frame: x towards the tail, y up with the floor at 0, z the cat's left, the trunk's middle at z = 0; the shape's body diagonal is 2 units."""
import ctypes, sys
if sys.platform == "linux": ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)  # no large memory pages for this program: on the busy login nodes they made array work 20 times slower (2026-12-24)
import numpy as np, scipy.sparse as sp, cv2, torch
from scipy import ndimage as nd
from scipy.spatial import cKDTree
torch.set_num_threads(2)  # the login nodes allow 2 processors and 10 GB
unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
YAW = np.radians(0.); STD = np.array([[np.cos(YAW), 0, np.sin(YAW)], [0, 1, 0], [-np.sin(YAW), 0, np.cos(YAW)]]); OFF = np.array([0., 0., 0.])   # turn and shift from the made shape's frame to the standing frame: left out of the public copy (set on a creator's private footage or on a shape made from it); set your own
std = lambda p: np.asarray(p, float) @ STD.T + OFF          # the shape's own frame -> standing frame
raw = lambda p: (np.asarray(p, float) - OFF) @ STD


def rotv(ax, deg):
    ax = unit(np.array(ax, float)); a = np.radians(deg); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def turn(a, b):  # the smallest rotation taking direction a to b
    a, b = unit(a), unit(b); v, c = np.cross(a, b), float(a @ b); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)


def normals(V, F):
    v = V[F]; n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); return unit(np.stack([sum(np.bincount(F[:, k], n[:, j], minlength=len(V)) for k in range(3)) for j in range(3)], 1))


def solid(V, F, h=.008, n=4_000_000, pad=4):  # filled voxels: a dense shell, then everything the outside cannot reach
    lo = V.min(0) - pad * h; N = np.ceil((V.max(0) - lo) / h).astype(int) + pad; rng = np.random.default_rng(0); A = V[F]; ar = np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1)
    i = np.searchsorted(np.cumsum(ar) / ar.sum(), rng.random(n)).clip(0, len(F) - 1); r = rng.random((n, 2)); s = np.sqrt(r[:, :1]); P = A[i, 0] * (1 - s) + A[i, 1] * s * (1 - r[:, 1:]) + A[i, 2] * s * r[:, 1:]
    g = np.zeros(N, bool); k = ((P - lo) / h).astype(int); g[k[:, 0], k[:, 1], k[:, 2]] = 1; out = nd.label(~g)[0]; return out != out[0, 0, 0], lo, h


class Dist:  # signed distance to a closed mesh: tangent planes next to the skin, the voxels' own distance further off
    def __init__(s, V, F, vox=None):
        s.V, s.N, s.t = V, normals(V, F), cKDTree(V); g, s.lo, s.h = vox or solid(V, F); g = np.pad(g, 12); s.lo = s.lo - 12 * s.h; s.e = ((nd.distance_transform_edt(~g) - nd.distance_transform_edt(g)) * s.h + s.h / 2).astype(np.float32)
    def __call__(s, P, near=.018):
        out = nd.map_coordinates(s.e, ((P - s.lo) / s.h - .5).T, order=1, mode="nearest").astype(float); m = np.where(np.abs(out) < near)[0]; d, i = s.t.query(P[m], k=4, workers=2)
        w = 1 / (d ** 2 + 1e-7); pl = (((P[m][:, None] - s.V[i]) * s.N[i]).sum(-1) * w).sum(1) / w.sum(1); t = np.clip((d[:, 0] - .008) / .006, 0, 1); out[m] = pl * (1 - t) + out[m] * t; return out


smin = lambda a, b, k: np.minimum(a, b) - np.maximum(k - np.abs(a - b), 0) ** 2 / (4 * k)
smax = lambda a, b, k: -smin(-a, -b, k)


def harmonic(ins, lab, nb, tol=2e-4, rounds=900):  # smooth weights inside the solid; lab: -1 free, else the bone a cell is fixed to
    idx = -np.ones(ins.shape, int); n = int(ins.sum()); idx[ins] = np.arange(n); I, J = [], []
    for ax in range(3):
        a = idx[tuple(slice(None, -1) if q == ax else slice(None) for q in range(3))]; b = idx[tuple(slice(1, None) if q == ax else slice(None) for q in range(3))]; m = (a >= 0) & (b >= 0); I += [a[m], b[m]]; J += [b[m], a[m]]
    G = sp.csr_matrix((np.ones(sum(map(len, I)), np.float32), (np.concatenate(I), np.concatenate(J))), (n, n)); fr = lab < 0; deg = np.asarray(G.sum(1)).ravel()[fr].astype(np.float32)
    W = np.zeros((n, nb), np.float32); W[~fr, lab[~fr]] = 1; A = G[fr][:, fr]; T = lambda m: torch.sparse_csr_tensor(torch.from_numpy(m.indptr.astype(np.int64)), torch.from_numpy(m.indices.astype(np.int64)), torch.from_numpy(m.data), m.shape)
    At, rhs, dg = T(A), torch.from_numpy(G[fr][:, ~fr] @ W[~fr]), torch.from_numpy(np.maximum(deg, 1))[:, None]; x = torch.full_like(rhs, 1 / nb); mul = lambda v: dg * v - At @ v; r = rhs - mul(x); q = r / dg; p = q.clone(); rz = (r * q).sum(0)
    for it in range(rounds):
        Ap = mul(p); al = rz / ((p * Ap).sum(0) + 1e-20); x += al * p; r -= al * Ap; q = r / dg; rn = (r * q).sum(0); p = q + p * (rn / (rz + 1e-20)); rz = rn
        if it % 10 == 9 and float(r.abs().max()) < tol: break
    W[fr] = x.clamp(0, 1).numpy(); return W / np.maximum(W.sum(1, keepdims=True), 1e-9), it + 1


def at_points(ins, lo, h, W, V):  # cell weights read at the mesh's points, from inside cells only
    c = ((V - lo) / h - .5).T; g = np.zeros(ins.shape, np.float32); den = nd.map_coordinates(ins.astype(np.float32), c, order=1); out = np.zeros((len(V), W.shape[1]), np.float32)
    for k in range(W.shape[1]): g[ins] = W[:, k]; out[:, k] = nd.map_coordinates(g, c, order=1)
    out /= np.maximum(den, 1e-6)[:, None]; bad = out.sum(1) < .5
    if bad.any(): cells = np.argwhere(ins); out[bad] = W[cKDTree(cells).query(c.T[bad])[1]]
    return out / out.sum(1, keepdims=True)


def skin(V, W, A, b): return np.einsum("vk,kij,vj->vi", W, A, V, optimize=True) + W @ b


def rot(az, el):
    a, e = np.radians(az), np.radians(el); return torch.tensor(np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]]) @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]), dtype=torch.float32)


class Drawer:  # a shaded picture from points spread evenly over the surface; the same points in every pose
    def __init__(s, V, F, N=1_300_000, seed=0, area=None):
        rng = np.random.default_rng(seed); v = V[F]; ar = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1) if area is None else area; s.fi = np.searchsorted(np.cumsum(ar) / ar.sum(), rng.random(N)).clip(0, len(F) - 1); r = rng.random((N, 2)); q = np.sqrt(r[:, 0]); s.bc = np.stack([1 - q, q * (1 - r[:, 1]), q * r[:, 1]], 1).astype(np.float32); s.F = F
    def pose(s, Y, col=None):
        N = normals(Y, s.F); f = s.F[s.fi]; mix = lambda A: torch.from_numpy(np.einsum("ij,ijk->ik", s.bc, A[f]).astype(np.float32)); s.p, s.n = mix(Y), torch.nn.functional.normalize(mix(N), dim=1); s.c = mix(col) if col is not None else torch.full((len(f), 3), 235.); return s
    def view(s, az, el, c, k, S=420, H=None, bones=None, bg=None):
        H = H or S; R = rot(az, el); c = torch.tensor(np.asarray(c, float), dtype=torch.float32); q, m = (s.p - c) @ R.T, s.n @ R.T; x, y = (q[:, 0] * k * S / 2 + S / 2).long(), (H / 2 - q[:, 1] * k * S / 2).long(); x, y = torch.cat([x, x + 1, x, x + 1]), torch.cat([y, y, y + 1, y + 1]); q, m, col = q.repeat(4, 1), m.repeat(4, 1), s.c.repeat(4, 1); ok = (x >= 0) & (x < S) & (y >= 0) & (y < H); idx = (y * S + x)[ok]; d = q[ok, 2]
        zb = torch.full((S * H,), -9.).scatter_reduce(0, idx, d, "amax"); near = d >= zb[idx] - .008; L = getattr(s, "lit", (.28, .72, [-.35, .55, .76])); sh = (L[0] + L[1] * (m[ok] @ torch.tensor(L[2])).clamp(min=0))[near]; i, cs = idx[near], sh[:, None] * col[ok][near]
        o = torch.stack([torch.bincount(i, cs[:, j], minlength=S * H) for j in range(3)], 1).float(); w = torch.bincount(i, minlength=S * H); im = torch.where(w[:, None] > 0, o / w.clamp(min=1)[:, None], torch.tensor(38.) if bg is None else torch.from_numpy(bg.reshape(-1, 3)).float()).reshape(H, S, 3).clamp(0, 255).numpy().astype(np.uint8).copy()
        P = lambda J: np.stack([((torch.tensor(np.asarray(J, float), dtype=torch.float32) - c) @ R.T)[:, a].numpy() * g * k * S / 2 + b for a, g, b in ((0, 1, S / 2), (1, -1, H / 2))], 1).astype(int)
        for J in bones or []:
            u = P(J); cv2.polylines(im, [u.reshape(-1, 1, 2)], False, (0, 160, 255), 2); [cv2.circle(im, tuple(int(e) for e in a), 4, (0, 255, 255), -1) for a in u]
        return im
    def eight(s, c, k=1.02, S=420, bones=None):  # eight sides, above, below, low front, low back
        v = [(a, 0) for a in range(0, 360, 45)] + [(0, 89), (0, -89), (60, -20), (240, -20)]; im = []
        for a, e in v: q = s.view(a, e, c, k, S, bones=bones); cv2.putText(q, str(a) if e == 0 else {89: "above", -89: "below"}.get(e, "low %d" % a), (10, 26), 0, .7, (255, 255, 255), 2, cv2.LINE_AA); im.append(q)
        return np.vstack([np.hstack(im[i:i + 4]) for i in (0, 4, 8)])
