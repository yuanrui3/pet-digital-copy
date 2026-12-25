"""Bigger, denser views of chosen steps of the leg test: python i3d_legs_zoom.py ROOT RUNDIR [ADJUST]  (uses RUNDIR/weights.npz)"""
import sys, re
D, RUN = sys.argv[1:3]; adj = sys.argv[3:4]; src = open(D + "/tools/i3d_legs.py").read(); a, b = src.index("# ---- the new body"), src.index("def new_body(i)"); c = src.index("# ---- control"); d, e = src.index("def rot(az, el)"), src.index('PAL = torch')
sys.argv = ["x", D, RUN] + adj; exec(src[:a]); z = np.load(D + "/experiments_c7/i3d/vox142.npz"); V, F = z["V"].astype(float), z["F"].astype(int); W = np.load(RUN + "/weights.npz")["W"].astype(float); exec(src[b:c]); exec(src[d:e])
keep = np.where(V[F][:, :, 0].max(1) > -.1)[0]; rng = np.random.default_rng(1); rows = []
for i in (0, 2, 4):
    Y, _ = new_body(i); v = Y[F[keep]]; nr = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]); ar = np.linalg.norm(nr, axis=1); cs = np.cumsum(ar)  # points spread over the POSED skin, so stretch leaves no specks
    j = np.searchsorted(cs / cs[-1], rng.random(3_000_000)).clip(0, len(keep) - 1); r = rng.random((len(j), 2)); s = np.sqrt(r[:, 0]); bc = np.stack([1 - s, s * (1 - r[:, 1]), s * r[:, 1]], 1)
    p = torch.tensor(np.einsum("ij,ijk->ik", bc, v[j]), dtype=torch.float32); n = torch.tensor(nr[j] / (ar[j][:, None] + 1e-20), dtype=torch.float32); g = torch.full((len(j), 3), 235.); ct = lambda *q: torch.tensor(q, dtype=torch.float32)
    rows.append(np.hstack([view(p, n, g, ct(.42, -.1, -.06), 0, 0, 640, 2.2), view(p, n, g, ct(.42, -.1, -.06), 180, 0, 640, 2.2), view(p, n, g, ct(.55, 0, 0), 60 + 230, 0, 640, 3.4), view(p, n, g, ct(.42, -.1, -.08), 0, -89, 640, 2.2)]))
cv2.imwrite(RUN + "/zoom.jpg", np.vstack(rows), [1, 90]); print("ZOOM DONE")
