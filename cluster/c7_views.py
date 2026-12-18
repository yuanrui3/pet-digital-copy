"""Check pictures of the page cat in a coat (PROTOCOL_CAT.md, "Creator 7's cat, walking on the page cat's body").
CPU only. Private.

usage: python c7_views.py WHOLE_NPZ BODY_TEX HEAD_TEX OUT
  WHOLE_NPZ: c7_coat.py's page_cat_whole.npz (the page cat at rest, body and head piece as one mesh, the two textures
  side by side in its uv). BODY_TEX, HEAD_TEX: the coat to draw (any pair in the page cat's layouts).
env: N (views round the cat, default 16; view 0 is from the front, then towards the cat's left side), SIZE (default
  512), ELEV (camera this many degrees above level, default 20), SHADE=1 (darken slanted faces as home_coat.render
  does; default 0: the coat's own colours, as the copy's own renders are), JOBS (default 4)
Writes OUT/view_KK.png and mask_KK.png (the cat on black; mask = where it is drawn), views.jpg (all views), head.jpg
(the head from the front and from 45 degrees to either side, ELEV 5; HEAD_AZ="a,b,c" sets other directions, in
degrees towards the cat's left of straight ahead). CLOSE="name:az,elev,cx,cy,cz,r;..." adds close-ups (640 px) framed on
the surface within r metres of a point of the page cat's rest pose, written as close_NAME.png and close.jpg; N=0
skips the views round the cat.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from home2_coat import sample  # noqa: E402


def view(X, deg, elev):
    """the cat turned deg about the vertical and seen from elev degrees above level: x right, y down, z depth"""
    a, e = np.radians(deg), np.radians(elev)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return X @ Ry.T @ Rx.T


def draw(V, F, UV, tex, size, frame=None, shade=False):
    """z-buffered, orthographic, textured; V in view axes. frame: vertex mask to fit the picture to. -> image, mask"""
    sel = V if frame is None else V[frame]
    lo, hi = sel[:, :2].min(0), sel[:, :2].max(0)
    sc = (size - 20) / (hi - lo).max()
    off = (size - (hi - lo) * sc) / 2
    S = np.c_[(V[:, :2] - lo) * sc + off, V[:, 2]]
    img = np.zeros((size, size, 3))
    zb = np.full((size, size), np.inf)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    sh = 0.35 + 0.65 * np.abs(n[:, 2]) if shade else np.ones(len(F))
    for f in range(len(F)):
        a, b, c = S[F[f]]
        x0, x1 = int(max(np.floor(min(a[0], b[0], c[0])), 0)), int(min(np.ceil(max(a[0], b[0], c[0])), size - 1))
        y0, y1 = int(max(np.floor(min(a[1], b[1], c[1])), 0)), int(min(np.ceil(max(a[1], b[1], c[1])), size - 1))
        if x1 < x0 or y1 < y0:
            continue
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        l1 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / d
        l2 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / d
        l3 = 1 - l1 - l2
        ok = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        if not ok.any():
            continue
        z = l1 * a[2] + l2 * b[2] + l3 * c[2]
        yy, xx = (ys[ok] - 0.5).astype(int), (xs[ok] - 0.5).astype(int)
        nearer = z[ok] < zb[yy, xx]
        if not nearer.any():
            continue
        yy, xx = yy[nearer], xx[nearer]
        L = np.stack([l1[ok][nearer], l2[ok][nearer], l3[ok][nearer]], 1)
        zb[yy, xx] = z[ok][nearer]
        img[yy, xx] = sample(tex, L @ UV[F[f]]) * sh[f]
    return (img * 255).clip(0, 255).astype(np.uint8), np.isfinite(zb)


def one(job):
    deg, elev, size, frame, shade = job
    return draw(view(G["X"], deg, elev), G["F"], G["UV"], G["tex"], size, frame, shade)


G = {}


def main():
    whole, body_tex, head_tex, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    n, size = int(os.environ.get("N", 16)), int(os.environ.get("SIZE", 512))
    elev, shade = float(os.environ.get("ELEV", 20)), os.environ.get("SHADE") == "1"
    w = np.load(whole)
    G["X"], G["F"], G["UV"] = w["X"], w["F"], w["UV"]
    load = lambda p: np.asarray(Image.open(p).convert("RGB").resize((2048, 2048), Image.BILINEAR), dtype=np.float32) / 255.0  # noqa: E731
    G["tex"] = np.concatenate([load(body_tex), load(head_tex)], 1)
    nb = int(w["n_body"]) if "n_body" in w.files else 15695
    head = np.arange(len(G["X"])) >= nb
    jobs = [(360.0 * k / n, elev, size, None, shade) for k in range(n)] + [(d, 5.0, 640, head, shade) for d in [float(v) for v in os.environ.get("HEAD_AZ", "45,0,-45").split(",")]]
    closes = []
    for item in [c for c in os.environ.get("CLOSE", "").split(";") if c]:
        name, nums = item.split(":")
        az, el, cx, cy, cz, r = [float(v) for v in nums.split(",")]
        closes.append(name)
        jobs.append((az, el, 640, np.linalg.norm(G["X"] - [cx, cy, cz], axis=1) < r, shade))
    with Pool(int(os.environ.get("JOBS", 4))) as pool:
        res = pool.map(one, jobs)
    if closes:
        k0 = len(jobs) - len(closes)
        for name, r in zip(closes, res[k0:]):
            Image.fromarray(r[0]).save(os.path.join(out, "close_%s.png" % name))
        Image.fromarray(np.concatenate([r[0] for r in res[k0:]], 1)).save(os.path.join(out, "close.jpg"), quality=93)
        res = res[:k0]
    if n == 0:
        Image.fromarray(np.concatenate([r[0] for r in res], 1)).save(os.path.join(out, "head.jpg"), quality=92)
        print("close-ups %s and the head close-ups in %s" % (closes, out), flush=True)
        return
    for k in range(n):
        Image.fromarray(res[k][0]).save(os.path.join(out, "view_%02d.png" % k))
        Image.fromarray((res[k][1] * 255).astype(np.uint8)).save(os.path.join(out, "mask_%02d.png" % k))
    cols = (n + 1) // 2
    tiles = [r[0] for r in res[:n]] + [np.zeros_like(res[0][0])] * (2 * cols - n)
    Image.fromarray(np.concatenate([np.concatenate(tiles[:cols], 1), np.concatenate(tiles[cols:], 1)], 0)).save(
        os.path.join(out, "views.jpg"), quality=90)
    Image.fromarray(np.concatenate([r[0] for r in res[n:]], 1)).save(os.path.join(out, "head.jpg"), quality=92)
    print("%d views (%d px, camera %g degrees up, shade %s) and the head close-ups in %s" % (n, size, elev, shade, out), flush=True)


if __name__ == "__main__":
    main()
