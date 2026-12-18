"""Numbers on the three small flaws of creator 7's coat on the page cat (PROTOCOL_CAT.md, "Creator 7's cat: the
small flaws"). CPU only, reads only.

usage: python c7_flaws.py WHOLE_NPZ BODY_TEX HEAD_TEX
Prints the coat's lightness spread, and for the left flank, the right front leg and the throat: how light the
texels are and how big the steps between neighbours 3 to 6 mm apart are.
"""
import os
import sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from home2_coat import rasterise  # noqa: E402
from home_coat import lightness  # noqa: E402

SIZE = 2048


def texels(whole, body_tex, head_tex):
    w = np.load(whole)
    X, F, UV, nb = w["X"], w["F"], w["UV"], int(w["n_body"])
    fb = (F < nb).all(1)
    Pb, Fb, UVb = X[:nb], F[fb], UV[:nb] * [2.0, 1.0]
    Ph, Fh, UVh = X[nb:], F[~fb] - nb, (UV[nb:] - [0.5, 0.0]) * [2.0, 1.0]
    tb, brc = rasterise(Pb, Fb, UVb, SIZE)
    th, hrc = rasterise(Ph, Fh, UVh, SIZE)
    load = lambda p: np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0  # noqa: E731
    cb, ch = load(body_tex)[brc[:, 0], brc[:, 1]], load(head_tex)[hrc[:, 0], hrc[:, 1]]
    return (Pb, Fb, UVb, tb, brc, cb), (Ph, Fh, UVh, th, hrc, ch)


def pct(v, q=(5, 25, 50, 75, 95)):
    return " ".join("%.0f" % x for x in np.percentile(v, q))


def steps(pos, L, lo=0.003, hi=0.006, n=40000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pos), min(n, len(pos)), replace=False)
    tree = cKDTree(pos)
    out = []
    for i in idx:
        nb = tree.query_ball_point(pos[i], hi)
        nb = [j for j in nb if np.linalg.norm(pos[j] - pos[i]) >= lo][:6]
        out += [abs(L[i] - L[j]) for j in nb]
    return np.array(out)


def main():
    (Pb, Fb, UVb, tb, brc, cb), (Ph, Fh, UVh, th, hrc, ch) = texels(*sys.argv[1:4])
    Lb, Lh = lightness(cb), lightness(ch)
    print("body texels %d, head texels %d" % (len(tb), len(th)))
    print("body lightness percentiles 5 25 50 75 95: %s; head: %s" % (pct(Lb), pct(Lh)))
    hist, _ = np.histogram(Lb, bins=np.arange(0, 101, 5))
    print("body lightness histogram, 5-wide bins from 0: %s" % " ".join("%.1f" % (100 * h / len(Lb)) for h in hist))
    regions = {"left flank": ((0.08, -0.09, -0.02), 0.11, lambda p: p[:, 0] > 0.03),
               "right front leg": ((-0.05, 0.08, -0.22), 0.09, lambda p: p[:, 0] < 0.0),
               "throat": ((0.0, -0.06, -0.30), 0.05, lambda p: p[:, 0] > -1)}
    hd_tree = cKDTree(Ph)
    for name, (c, r, side) in regions.items():
        m = (np.linalg.norm(tb - c, axis=1) < r) & side(tb)
        L = Lb[m]
        st = steps(tb[m], L)
        rgb = cb[m]
        print("%s: %d body texels; lightness 5 25 50 75 95: %s; steps between texels 3-6 mm apart: median %.1f, 90th %.1f, 99th %.1f; share of steps over 8: %.1f%%" % (
            name, m.sum(), pct(L), np.median(st), np.percentile(st, 90), np.percentile(st, 99), 100 * (st > 8).mean()))
        for lab, sel in (("lightest fifth", L >= np.percentile(L, 80)), ("middle", (L >= np.percentile(L, 40)) & (L <= np.percentile(L, 60))),
                         ("darkest fifth", L <= np.percentile(L, 20))):
            print("   %s mean rgb %s, L %.0f" % (lab, np.round(255 * rgb[sel].mean(0)).astype(int), L[sel].mean()))
        if name == "throat":
            dk = m & (Lb < 50)
            d = hd_tree.query(tb[dk])[0] if dk.any() else np.zeros(0)
            print("   dark (L under 50): %d texels; box %s to %s; distance to the head piece's vertices: median %.1f mm, max %.1f mm" % (
                dk.sum(), np.round(tb[dk].min(0), 3) if dk.any() else "-", np.round(tb[dk].max(0), 3) if dk.any() else "-",
                1000 * np.median(d) if dk.any() else 0, 1000 * d.max() if dk.any() else 0))
            mh = np.linalg.norm(th - c, axis=1) < r
            print("   head piece texels there: %d, lightness 5 25 50 75 95: %s, under 50: %d" % (mh.sum(), pct(Lh[mh]), (Lh[mh] < 50).sum()))


if __name__ == "__main__":
    main()
