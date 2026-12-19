"""Where the white fur of creator 7's coat on the page cat's body is how light: a read-only measurement, by body
region, of the repaired coat (PROTOCOL_CAT.md, "Creator 7's cat: one white"). CPU only. Private.

usage: python c7_whites.py TEXELS_NPZ CLEAN_NPZ
  TEXELS_NPZ: c7_coat.py's texels.npz (DUMP=1); CLEAN_NPZ: c7_clean.py's clean_texels.npz (DUMP=1).
Prints, for the cat's left and right side, a table over length (nose to tail) and height of: texels, the share that
is grey, the white's median lightness and colour cast, the share of the white that was trusted paint and its
lightness; then the white by which way the surface faces; then the head piece's white and the step to the body
across the neck, by direction round the neck.
"""
import sys

import numpy as np
from scipy.spatial import cKDTree

from c7_clean import GB, grow, local_median, pc, srgb2lab

MID = -0.008  # the body's midline in x


def main():
    t, c = np.load(sys.argv[1]), np.load(sys.argv[2])
    pos, nrm, hidden = t["tb0"].astype(float), t["n0"].astype(float), t["hidden"]
    N = len(pos)
    rel = np.zeros(N)
    rel[~hidden] = t["rel"]
    lab = srgb2lab(c["body_rgb"].astype(np.float64))
    lab0 = srgb2lab(t["body_rgb"].astype(np.float64))
    sh = np.where(~hidden)[0]
    p, nr, lb, rl = pos[sh], nrm[sh], lab[sh], rel[sh]
    L = lb[:, 0]
    Lm4 = local_median(L, p, nr, 0.004)
    grey = grow(p, Lm4 < 40, Lm4 < GB)
    white = ~grey
    print("shown texels %d; grey support %d (%.0f%%); white %d" % (len(sh), grey.sum(), 100 * grey.mean(), white.sum()))
    print("white lightness 1 5 25 50 75 95 99: %s" % " ".join("%.0f" % pc(L[white], q) for q in (1, 5, 25, 50, 75, 95, 99)))
    print("white a, b medians: %.1f %.1f; trusted paint among white: %.0f%%" % (np.median(lb[white, 1]), np.median(lb[white, 2]), 100 * (rl[white] >= 0.9).mean()))
    print("white 4 mm medians: histogram in steps of 4 from 36:", np.histogram(Lm4[white], bins=np.arange(36, 100, 4))[0].tolist())
    ze = np.array([-0.33, -0.27, -0.21, -0.15, -0.09, -0.03, 0.03, 0.09, 0.15, 0.195])
    ye = np.array([-0.41, -0.25, -0.19, -0.13, -0.07, -0.01, 0.05, 0.10, 0.155])
    for side, m in (("LEFT (x > midline)", p[:, 0] > MID), ("RIGHT (x < midline)", p[:, 0] <= MID)):
        print("\n%s: rows = height (top first), columns = length (head end first)" % side)
        print("   cell: texels in thousands / grey %% / white L / white a,b / trusted %% of white / trusted white L")
        print("   z:      " + "".join("%-30s" % ("%.2f..%.2f" % (ze[i], ze[i + 1])) for i in range(len(ze) - 1)))
        for j in range(len(ye) - 1):
            row = "y %.2f..%.2f " % (ye[j], ye[j + 1])
            for i in range(len(ze) - 1):
                k = m & (p[:, 2] >= ze[i]) & (p[:, 2] < ze[i + 1]) & (p[:, 1] >= ye[j]) & (p[:, 1] < ye[j + 1])
                w = k & white
                if k.sum() < 300:
                    row += "%-30s" % "."
                    continue
                if w.sum() < 100:
                    row += "%-30s" % ("%dk g%.0f" % (k.sum() / 1000, 100 * grey[k].mean()))
                    continue
                tr = w & (rl >= 0.9)
                row += "%-30s" % ("%dk g%.0f L%.0f %+.0f%+.0f t%.0f %s" % (
                    k.sum() / 1000, 100 * grey[k].mean(), np.median(L[w]), np.median(lb[w, 1]), np.median(lb[w, 2]),
                    100 * tr.sum() / w.sum(), ("L%.0f" % np.median(L[tr])) if tr.sum() > 100 else "-"))
            print(row)
    print("\nwhite by which way the surface faces (up = towards the back), trunk only (z -0.20..0.10, y under -0.02):")
    trunk = white & (p[:, 2] > -0.20) & (p[:, 2] < 0.10) & (p[:, 1] < -0.02)
    for lo, hi in ((-1, -0.6), (-0.6, -0.2), (-0.2, 0.2), (0.2, 0.6), (0.6, 1.01)):
        k = trunk & (-nr[:, 1] >= lo) & (-nr[:, 1] < hi)
        if k.sum() > 100:
            print("  up %+.1f..%+.1f: %7d texels, L %.0f (10..90: %.0f..%.0f), trusted %.0f%%, before the flank repair L %.0f" % (
                lo, hi, k.sum(), np.median(L[k]), pc(L[k], 10), pc(L[k], 90), 100 * (rl[k] >= 0.9).mean(), np.median(lab0[sh][k, 0])))
    # the head piece and the neck
    th = t["th0"].astype(float)
    hl = srgb2lab((c["head_rgb"] if "head_rgb" in c.files else t["head_rgb"]).astype(np.float64))
    print("\nhead piece: %d texels, box %s to %s" % (len(th), np.round(th.min(0), 3), np.round(th.max(0), 3)))
    print("head lightness 5 25 50 75 95: %s" % " ".join("%.0f" % pc(hl[:, 0], q) for q in (5, 25, 50, 75, 95)))
    hw = hl[:, 0] > 60
    print("head white (over 60): %d texels, L %.0f (10..90: %.0f..%.0f), a %.1f, b %.1f" % (
        hw.sum(), np.median(hl[hw, 0]), pc(hl[hw, 0], 10), pc(hl[hw, 0], 90), np.median(hl[hw, 1]), np.median(hl[hw, 2])))
    tb = cKDTree(p)
    d, j = tb.query(th, distance_upper_bound=0.012, workers=-1)
    near = np.isfinite(d)
    print("head texels within 12 mm of shown body texels: %d; within 5 mm: %d" % (near.sum(), (d < 0.005).sum()))
    cen = th[near].mean(0)
    print("the neck's centre (mean of those): %s" % np.round(cen, 3))
    ang = np.degrees(np.arctan2(th[:, 0] - cen[0], -(th[:, 1] - cen[1])))  # 0 = top, +90 = the cat's left, 180 = under
    print("round the neck (0 = top of the neck, +90 = the cat's left, 180 = under the chin):")
    print("   sector: head texels within 5 mm / head L (all, white only) / the body texel's L there (all, white only) / body a,b")
    for a0 in range(-180, 180, 30):
        k = (d < 0.005) & (ang >= a0) & (ang < a0 + 30)
        if k.sum() < 50:
            print("  %+4d..%+4d: %d texels" % (a0, a0 + 30, k.sum()))
            continue
        bj = j[k]
        bw = white[bj]
        hwk = hl[k, 0] > 60
        print("  %+4d..%+4d: %6d  head L %.0f (white %s)  body L %.0f (white %s, %.0f%% white)  body a,b %+.1f %+.1f  head a,b %+.1f %+.1f" % (
            a0, a0 + 30, k.sum(), np.median(hl[k, 0]), ("%.0f" % np.median(hl[k][hwk, 0])) if hwk.sum() > 20 else "-",
            np.median(L[bj]), ("%.0f" % np.median(L[bj][bw])) if bw.sum() > 20 else "-", 100 * bw.mean(),
            np.median(lb[bj, 1]), np.median(lb[bj, 2]), np.median(hl[k, 1]), np.median(hl[k, 2])))
    # how far back from the neck the body's white changes: by distance from the head piece
    dh, _ = cKDTree(th).query(p, distance_upper_bound=0.12, workers=-1)
    print("\nbody white by distance from the head piece:")
    for lo, hi in ((0, 0.01), (0.01, 0.02), (0.02, 0.04), (0.04, 0.06), (0.06, 0.09), (0.09, 0.12)):
        k = white & (dh >= lo) & (dh < hi)
        if k.sum() > 100:
            print("  %3.0f..%3.0f mm: %7d texels, L %.0f (10..90: %.0f..%.0f), a %+.1f b %+.1f, trusted %.0f%%" % (
                lo * 1000, hi * 1000, k.sum(), np.median(L[k]), pc(L[k], 10), pc(L[k], 90), np.median(lb[k, 1]), np.median(lb[k, 2]), 100 * (rl[k] >= 0.9).mean()))


if __name__ == "__main__":
    main()
