"""Creator 7's cat, the fitted ready-made model: pictures for checks T4 and T5 (PROTOCOL_CAT.md, "a ready-made cat
model fitted to the footage"). CPU only. Private.

usage: python c7_fit_show.py turn OUT BODY_TEX HEAD_TEX NAME=WHOLE_NPZ[:grey] ...
           per NAME: OUT/NAME_views.jpg (16 views, 2 rows of 8) and OUT/NAME_turn.mp4 (48 frames, black ground, for
           turntable_judge.py); ":grey" draws the shape with no coat
       python c7_fit_show.py frames OUT FIT_DIR BODY_TEX HEAD_TEX [N]
           OUT/frames.jpg: N (12) standing frames, the real frame above the coated fitted model drawn through the
           fitted camera on the same crop
env: JOBS (4), ELEV (15)
"""
import os
import sys
from multiprocessing import Pool

import cv2
import imageio
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c7_views import draw, view  # noqa: E402
from home2_coat import sample  # noqa: E402

G = {}


def load_tex(body_tex, head_tex):
    load = lambda p: np.asarray(Image.open(p).convert("RGB").resize((2048, 2048), Image.BILINEAR), dtype=np.float32) / 255.0  # noqa: E731
    return np.concatenate([load(body_tex), load(head_tex)], 1)


def one_view(job):
    name, deg, elev, size = job
    X, F, UV, tex = G[name]
    return draw(view(X, deg, elev), F, UV, tex, size, None, True)[0]


def turn(out, body_tex, head_tex, items):
    tex = load_tex(body_tex, head_tex)
    grey = np.full((4, 4, 3), 0.62, np.float32)
    elev = float(os.environ.get("ELEV", 15))
    jobs = []
    for it in items:
        name, path = it.split("=", 1)
        is_grey = path.endswith(":grey")
        w = np.load(path[:-5] if is_grey else path)
        X = w["X"] - (w["X"].max(0) + w["X"].min(0)) / 2
        G[name] = (X, w["F"], np.full_like(w["UV"], 0.5) if is_grey else w["UV"], grey if is_grey else tex)
        jobs += [(name, 360.0 * k / 16, elev, 420) for k in range(16)] + [(name, 360.0 * k / 48, elev, 384) for k in range(48)]
    with Pool(int(os.environ.get("JOBS", 4))) as pool:
        res = pool.map(one_view, jobs)
    for i, it in enumerate(items):
        name = it.split("=", 1)[0]
        r = res[i * 64:(i + 1) * 64]
        Image.fromarray(np.vstack([np.hstack(r[0:8]), np.hstack(r[8:16])])).save(os.path.join(out, name + "_views.jpg"), quality=90)
        imageio.mimsave(os.path.join(out, name + "_turn.mp4"), r[16:], fps=12, quality=8, macro_block_size=None)
        print("%s: 16 views and a 48-frame turntable" % name, flush=True)


def draw_pix(S, F, UV, tex, size):
    """z-buffered textured draw of points already in picture pixels (x, y, depth); shaded by the facing of each triangle"""
    img = np.zeros((size, size, 3))
    zb = np.full((size, size), np.inf)
    n = np.cross(S[F[:, 1]] - S[F[:, 0]], S[F[:, 2]] - S[F[:, 0]])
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
        img[yy, xx] = sample(tex, L @ UV[F[f]])
    return (img * 255).clip(0, 255).astype(np.uint8)


def one_frame(job):
    S, size = job
    return draw_pix(S, G["F"], G["UV"], G["tex"], size)


def frames(out, fit_dir, body_tex, head_tex, n):
    import c7_fit as cf
    z = np.load(os.path.join(fit_dir, "fit.npz"))
    tpl = cf.Template()
    raws = np.array([int(str(s).split()[-1]) for s in z["label"]])
    pick = np.round(np.linspace(0, len(raws) - 1, n)).astype(int)
    free = torch.zeros(cf.NB, 1)
    free[z["free"].tolist()] = 1
    with torch.no_grad():
        Xs, Js = tpl.shaped(torch.tensor(z["logs"]))
        V = tpl.pose(Xs, Js, (torch.tensor(z["stand"])[None] + torch.tensor(z["delta"][pick])) * free)
        uv, depth = cf.project(V, torch.tensor(z["rc"][pick]), torch.tensor(z["tc"][pick]), cf.FOCAL0 * float(np.exp(z["logf"][0])),
                               tpl.t["centre"], (1920, 1080))
    uv, depth = uv.numpy(), depth.numpy()
    w = np.load(cf.WHOLE)
    G["F"], G["UV"], G["tex"] = w["F"], w["UV"], load_tex(body_tex, head_tex)
    size, jobs, reals = 400, [], []
    for k, i in enumerate(pick):
        m = np.load(os.path.join(cf.ANNOT, "%05d.npy" % raws[i]), allow_pickle=True) > 0
        ys, xs = np.nonzero(m)
        c = max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.62
        cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
        sc = size / (2 * c)
        jobs.append((np.c_[(uv[k, :, 0] - (cx - c)) * sc, (uv[k, :, 1] - (cy - c)) * sc, depth[k]], size))
        im = cv2.imread(os.path.join(cf.JPEG, "%05d.jpg" % raws[i]))[:, :, ::-1]
        M = np.array([[sc, 0, -(cx - c) * sc], [0, sc, -(cy - c) * sc]])
        t = cv2.warpAffine(np.ascontiguousarray(im), M, (size, size), flags=cv2.INTER_AREA)
        cv2.putText(t, "raw %d%s" % (raws[i], "  (left out)" if i in z["test"] else ""), (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        reals.append(t)
    with Pool(int(os.environ.get("JOBS", 4))) as pool:
        drawn = pool.map(one_frame, jobs)
    cols = 6
    rows = []
    for a in range(0, n, cols):
        rows += [np.hstack(reals[a:a + cols]), np.hstack(drawn[a:a + cols])]
    wmax = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0))) for r in rows]
    Image.fromarray(np.vstack(rows)).save(os.path.join(out, "frames.jpg"), quality=90)
    print("frames.jpg: %d frames, the real frame above the fitted model (raw %s)" % (n, raws[pick].tolist()), flush=True)


if __name__ == "__main__":
    os.makedirs(sys.argv[2], exist_ok=True)
    if sys.argv[1] == "turn":
        turn(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    else:
        frames(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 12)
