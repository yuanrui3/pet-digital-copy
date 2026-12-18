"""Does each camera sit on the side of the cat that I see by eye? (cat-c73, PROTOCOL_CAT.md "Circle-clip copy")
Canonical frame (skel-quad after adjust_rest_joints): head toward -z, up -y, the cat's left +x, so the azimuth
atan2(x, z) of the camera's place is 0 behind, 90 left, 180 front, 270 right.
python cam_sides.py SEQ SRC         SRC = 01 or 00 (smooth cameras); reads 01-canonical(.orig).npy as the first guess
  prints each label's angle for the first guess, for SRC turned by the most-agreed turn, and for SRC turned by the
  turn that fits the labels best.  Add --write labels|agreed to save 01-canonical.npy (original kept)."""
import sys, glob, os, numpy as np
seq, src = sys.argv[1], sys.argv[2]
LAB = [(0, 0), (105, 90), (258, 180), (365, 270), (540, 0), (675, 90), (845, 180)]
d = "database/processed/Cameras/Full-Resolution/%s/" % seq
o = d + "01-canonical.orig.npy"; first = np.load(o if os.path.exists(o) else d + "01-canonical.npy").astype(np.float64)
S = np.load(d + src + ".npy").astype(np.float64)
ids = np.array([int(os.path.basename(p)[:-4]) for p in sorted(glob.glob("database/processed/JPEGImages/Full-Resolution/%s/*.jpg" % seq))])
assert len(ids) == len(S) == len(first), (len(ids), len(S), len(first))
at = [int(np.abs(ids - t).argmin()) for t, _ in LAB]; exp = np.array([a for _, a in LAB], float)
def ang(A, B):
    return np.degrees(np.arccos(np.clip((np.einsum("...ij,...ij->...", A, B) - 1) / 2, -1, 1)))
def steps(R):
    s = ang(R[1:], R[:-1]); return "largest step %.0f, over 20: %d, over 30: %d" % (np.nanmax(s), (s > 20).sum(), (s > 30).sum())
def place(R):  # camera place seen from the cat: azimuth, height
    p = -R[:, 2, :]; return np.degrees(np.arctan2(p[:, 0], p[:, 2])) % 360, np.degrees(np.arcsin(np.clip(-p[:, 1], -1, 1)))
def off(R):
    az, el = place(R); return (az[at] - exp + 180) % 360 - 180, el
def show(name, R):
    e, el = off(R); az, _ = place(R); t = np.unwrap(np.radians(az)); u = R[:, 1, :].mean(0)
    print("%-22s off the label %s | net turn %.0f | height %.0f..%.0f (median %.0f) | image-down %s | %s" % (name, np.round(e).astype(int).tolist(),
          np.degrees(t[-1] - t[0]), el.min(), el.max(), np.median(el), np.round(u, 2).tolist(), steps(R)))
    return np.abs(e).max()
R0, Rs = first[:, :3, :3], S[:, :3, :3]
print("frames", len(S), "| gaps in %s: %d" % (src, int(np.isnan(S).any((1, 2)).sum())))
show("first guess", R0); show("raw " + src, Rs)
G = np.einsum("nji,njk->nik", Rs, R0)
best = max(range(len(G)), key=lambda i: (ang(G, G[i][None]) < 30).sum()); inl = ang(G, G[best][None]) < 30
def proj(M):
    U, _, Vt = np.linalg.svd(M); return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
Ga = proj(G[inl].sum(0)); print("most-agreed turn: %d of %d first-guess frames within 30 deg" % (inl.sum(), len(G))); show(src + " @ agreed", Rs @ Ga)
# labels: the wanted rotation at each label = level camera there, tipped down by 15 deg (the phone looked slightly down)
def want(az, tip=15.0):
    a, t = np.radians(az), np.radians(tip); p = np.array([np.sin(a) * np.cos(t), -np.sin(t), np.cos(a) * np.cos(t)]); z = -p
    x = np.cross([0, 1.0, 0], z); x /= np.linalg.norm(x); return np.stack([x, np.cross(z, x), z])
Gl = proj(sum(Rs[i].T @ want(a) for i, (_, a) in zip(at, LAB))); show(src + " @ labels", Rs @ Gl)
if "--write" in sys.argv:
    k = sys.argv[sys.argv.index("--write") + 1]; new = first.copy(); new[:, :3, :3] = Rs @ (Gl if k == "labels" else Ga)
    if not os.path.exists(o):
        os.rename(d + "01-canonical.npy", o)
    np.save(d + "01-canonical.npy", new.astype(np.load(o).dtype)); print("written with the turn from:", k)
