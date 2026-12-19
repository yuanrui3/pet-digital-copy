"""One white for creator 7's coat on the page cat's body: the dull, beige white of the chest, legs, throat, belly and
painted face is lifted to the bright, neutral white of the flanks (PROTOCOL_CAT.md, "Creator 7's cat: one white";
this is the tool as of rerun 2). CPU only. Private.

usage: python c7_even.py TEXELS_NPZ CLEAN_NPZ FACE_WEIGHT_JPG LM_JSON OUT
  TEXELS_NPZ: c7_coat.py's texels.npz (DUMP=1); CLEAN_NPZ: c7_clean.py's clean_texels.npz (DUMP=1: the repaired body
  and head colours before any picture file); FACE_WEIGHT_JPG: c7_face.py's face_weight.jpg (red = how much of each
  head texel is the painted face); LM_JSON: c7_face.py's landmarks (the head's eyes and nose).
Body (shown texels) and head piece are one set of points.
  - Marks: 4 mm median lightness under 40, grown through under 47, plus dark wisps joined within 3 mm. Taken out of
    them again, as white in shade: on the underside and lower sides ahead of the hind legs (y over -0.02, z under
    0.07; and the hind feet, y over 0.07), whatever is more than 5 mm from a dark neutral core (lightness under 40,
    cast b under 6). Its lift fades from full at z 0.03 to none at 0.07 (hind feet: none at y 0.07, full from 0.10).
    Everything that is not a mark is white fur.
  - W, the local white level: a 4 mm wide average of white fur at least 5 mm from a mark (2 mm inside the painted
    face), counting neighbours by how like the cell they are (6 points wide), so it does not blur across a sharp
    step; inside the painting 8 mm wide, 4 mm near its edge. Other white cells take the W near them.
  - R, the reference white: the median W of trusted, bright, neutral white (W at least 72, b at most 6) on the cat's
    left and on its right, averaged. T, the target: R plus a small local allowance (2.5 / 0.75 / 1.0, 60 mm wide).
  - The change of a white level, from W and T: none while W is within 1.5 of T; below that W is lifted to about 3
    under T plus a share r of how far down it was; the cast is pulled to within 0.75 + s of T's.
  - Coat (body, and the head outside the painting): each texel moves by the change times how white it is. Away
    from marks that is 1. Within 5 mm of a mark, and in a mark's outer 2.5 mm, it is the texel's place between the
    mark's inside level G and W (where G and W are under 12 apart: plain distance from the mark); from 5 to 8 mm it
    goes to 1. Mark insides never move.
  - Painted face: every texel is re-lit, on its 2 mm median colour, with its own difference from that median added
    back unchanged. The colour is balanced by what turns the local white into its new value;
    its brightness is multiplied by (white's gain) to the power 1 + c ln(Y / Y white), c set so that at the full
    lift the curve is a power of 1.15; no lift, no change.
    Colour strength is capped at 1.15 times what it was. In the painting's fade the coat's result and the
    face's are mixed by the painting's weight.
Two versions are written: the first (r 0.04, s 0.5) and a softer one, tag _soft (r 0.08, s 1.0).
Writes OUT/a2s_cat_tex_c7even[_soft].jpg, a2s_graft_tex_c7even[_soft].jpg, even_dL_body/head[_soft].jpg (how far each
texel's lightness moved: white = 40 points), even_class_body.jpg (shaded white magenta, mark rims orange),
even_texels[_soft].npz, even.json (the checks on regions and pairs fixed before the change).
"""
import json
import os
import sys
import time

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from c7_clean import (COS, GB, M_RGB2XYZ, WHITE, cell_mean, cells_of, dist_to, first_run_pairs, grow, pairs_between, pc,
                      read_field, save, srgb2lab, sstep, step_stats)

MID = -0.008  # the body's midline in x
HL, SL, HC = 1.5, 1.5, 0.75
LIM = np.array([2.5, 0.75, 1.0])
VARIANTS = (("", 0.04, 0.5), ("_soft", 0.08, 1.0))
CELL = 0.0015
GAMMA = 1.15  # the face curve at the full lift
KFULL = np.log(0.467 / 0.2015)  # the full lift in log brightness (white 52 -> 74)
ZY, Z0, Z1 = -0.02, 0.03, 0.07  # the shaded-white zone: below y, in full up to z0, none from z1
FY0, FY1 = 0.07, 0.10  # and the hind feet: none above fy0, in full from fy1 down
YROW = M_RGB2XYZ[1]
T0 = time.time()


def med_rows(a, ok):
    """the median of each row's valid entries, all rows at once (the same values as numpy's nanmedian, far faster)"""
    s = np.sort(np.where(ok, a, np.inf), 1)
    c, r = ok.sum(1), np.arange(len(a))
    m = 0.5 * (s[r, np.maximum((c - 1) // 2, 0)] + s[r, np.maximum(c // 2, 0)])
    return np.where(c > 0, m, np.nan)


def local_median(vals, pos, nrm, r, h=0.001):
    """c7_clean.local_median (the median within r on the surface, over 1 mm cells' means, same facing only)"""
    uniq, inv = cells_of(pos, h)
    n = len(uniq)
    cv, cc, cn = cell_mean(inv, n, vals), cell_mean(inv, n, pos), cell_mean(inv, n, nrm)
    cn /= np.maximum(np.linalg.norm(cn, axis=1, keepdims=True), 1e-12)
    out = np.zeros(n)
    k = int(min(n, max(16, 2.2 * np.pi * (r / h) ** 2)))
    tree = cKDTree(cc)
    for s in range(0, n, 60000):
        d, j = tree.query(cc[s:s + 60000], k=k, distance_upper_bound=r, workers=-1)
        ok = np.isfinite(d)
        jj = np.where(ok, j, 0)
        ok &= (cn[jj] * cn[s:s + 60000, None]).sum(-1) >= COS
        out[s:s + 60000] = med_rows(cv[jj], ok)
    return out[inv]


def texel_median(vals, pos, r, k=12):
    """c7_clean.texel_median (the median over the texels within r, at most k)"""
    out, tree = np.zeros(len(pos)), cKDTree(pos)
    for s in range(0, len(pos), 400000):
        d, j = tree.query(pos[s:s + 400000], k=k, distance_upper_bound=r, workers=-1)
        ok = np.isfinite(d)
        out[s:s + 400000] = med_rows(vals[np.where(ok, j, 0)], ok)
    return out


def say(*a):
    print("[%4.0f s]" % (time.time() - T0), *a, flush=True)


def lab2lin(lab):
    fy = (lab[:, 0] + 16) / 116
    f = np.stack([fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200], 1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * WHITE
    return xyz @ np.linalg.inv(M_RGB2XYZ).T


def lin2srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def de00(c1, c2):
    """CIEDE2000 between two Lab colours"""
    L1, a1, b1 = (float(v) for v in c1)
    L2, a2, b2 = (float(v) for v in c2)
    Cb = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p, h2p = np.degrees(np.arctan2(b1, a1p)) % 360, np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    if C1p * C2p == 0:
        dh = 0.0
    elif dh > 180:
        dh -= 360
    elif dh < -180:
        dh += 360
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lbp, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    if C1p * C2p == 0:
        hbp = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hbp = (h1p + h2p) / 2
    elif h1p + h2p < 360:
        hbp = (h1p + h2p + 360) / 2
    else:
        hbp = (h1p + h2p - 360) / 2
    Tt = (1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp))
          + 0.32 * np.cos(np.radians(3 * hbp + 6)) - 0.20 * np.cos(np.radians(4 * hbp - 63)))
    dth = 30 * np.exp(-((hbp - 275) / 25) ** 2)
    Rc = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lbp - 50) ** 2 / np.sqrt(20 + (Lbp - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * Tt
    Rt = -np.sin(np.radians(2 * dth)) * Rc
    return float(np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh)))


def pca_normals(p, h=0.002, k=12):
    """outward normals for points without a mesh (the head piece): the flattest direction of each 2 mm cell's
    neighbourhood, turned away from the middle of the piece"""
    uniq, inv = cells_of(p, h)
    cc = cell_mean(inv, len(uniq), p)
    _, j = cKDTree(cc).query(cc, k=k, workers=-1)
    q = cc[j] - cc[j].mean(1, keepdims=True)
    _, v = np.linalg.eigh(np.einsum("nki,nkj->nij", q, q))
    n = v[:, :, 0]
    n *= np.where((n * (cc - p.mean(0))).sum(1, keepdims=True) < 0, -1.0, 1.0)
    return n[inv]


def spread(src_c, src_n, src_w, src_v, dst_c, dst_n, sigma, cut, chunk=6000, like=None):
    """the average of src_v round each dst point (Gaussian, weights src_w), from sources facing the same way when
    there are any, else from any -> values, reached. like = (src_g, dst_g, s): sources also count by how like the
    point they are in g (Gaussian of width s), so the average does not run across a step in g"""
    ts = cKDTree(src_c)
    out, got = np.zeros((len(dst_c), src_v.shape[1])), np.zeros(len(dst_c), bool)
    for s in range(0, len(dst_c), chunk):
        e = min(len(dst_c), s + chunk)
        sp = cKDTree(dst_c[s:e]).sparse_distance_matrix(ts, cut, output_type="coo_matrix")
        if not sp.nnz:
            continue
        w = np.exp(-sp.data ** 2 / (2 * sigma ** 2)) * src_w[sp.col]
        if like is not None:
            w = w * np.exp(-(like[1][s:e][sp.row] - like[0][sp.col]) ** 2 / (2 * like[2] ** 2))
        face = (dst_n[s:e][sp.row] * src_n[sp.col]).sum(1) >= COS
        A = coo_matrix((w * face, (sp.row, sp.col)), shape=(e - s, len(src_c))).tocsr()
        B = coo_matrix((w, (sp.row, sp.col)), shape=(e - s, len(src_c))).tocsr()
        sa, sb = np.asarray(A.sum(1)).ravel(), np.asarray(B.sum(1)).ravel()
        va, vb = (A @ src_v) / np.maximum(sa, 1e-30)[:, None], (B @ src_v) / np.maximum(sb, 1e-30)[:, None]
        out[s:e] = np.where((sa > 1e-9)[:, None], va, vb)
        got[s:e] = sb > 1e-12
    return out, got


def change(W, T, r, sc):
    """how far a white level W moves towards its target T (Lab): see the header"""
    u = np.maximum(T[:, 0] - W[:, 0] - HL, 0)
    dL = (1 - r) * (u - SL * np.tanh(u / SL))
    v = W[:, 1:] - T[:, 1:]
    q = np.linalg.norm(v, axis=1)
    uc = np.maximum(q - HC, 0)
    return np.c_[dL, -v / np.maximum(q, 1e-12)[:, None] * (uc - sc * np.tanh(uc / sc))[:, None]]


def srgb2lin(s):
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def med3(lab, m):
    return [float(v) for v in np.median(lab[m], 0)] if m.any() else None


def relight(lab0, Wm, Wp):
    """colours lab0 of the painted face under the coat's light: white balance by what turns the local white Wm into
    Wp, brightness by the curve of the header -> new Lab, share out of range before clipping"""
    lin = np.clip(lab2lin(lab0), 0, 1)
    lw, lwp = np.maximum(lab2lin(Wm), 1e-4), np.maximum(lab2lin(Wp), 1e-4)
    Y, Yw, Ywp = np.maximum(lin @ YROW, 1e-6), lw @ YROW, lwp @ YROW
    k = np.log(np.maximum(Ywp / Yw, 1.0))
    e = np.clip(1 + (GAMMA - 1) / KFULL * np.log(Y / Yw), 0.0, 1.1)
    Yn = np.maximum(Y * np.exp(k * e), Y)
    Yn = np.where(Yn > 0.8, 0.8 + 0.2 * np.tanh((Yn - 0.8) / 0.2), Yn)
    cb = lin * (lwp / lw)
    cm = cb * (Yn / np.maximum(cb @ YROW, 1e-6))[:, None]
    oog = float(((cm < 0) | (cm > 1)).any(1).mean()) if len(cm) else 0.0
    return srgb2lab(lin2srgb(cm)), oog


def main():
    tex, clean, face_w, lm_json, out = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    t, c = np.load(tex), np.load(clean)
    pos, nrm, rc, hidden = t["tb0"].astype(float), t["n0"].astype(float), t["trc"], t["hidden"]
    th, hrc = t["th0"].astype(float), t["hrc"]
    rgbB0, rgbH0 = c["body_rgb"].astype(np.float64), c["head_rgb"].astype(np.float64)
    N, M = len(pos), len(th)
    relB = np.zeros(N)
    relB[~hidden] = t["rel"]
    pH = (np.asarray(Image.open(face_w).convert("RGB"), dtype=np.float64) / 255.0)[hrc[:, 0], hrc[:, 1], 0]
    lm = json.load(open(lm_json))["head"]
    nose, eyes = np.array(lm["nose"]), [np.array(lm["eye +x"]), np.array(lm["eye -x"])]
    labB, labH = srgb2lab(rgbB0), srgb2lab(rgbH0)
    sh = np.where(~hidden)[0]
    nb = len(sh)
    P = np.r_[pos[sh], th]
    NR = np.r_[nrm[sh], pca_normals(th)]
    LAB = np.r_[labB[sh], labH]
    isH = np.arange(len(P)) >= nb
    body = ~isH
    pS = np.r_[np.zeros(nb), pH]
    pw = np.clip((pS - 0.05) / 0.90, 0, 1)  # how much of a texel is the painting, for the mixing
    relS = np.r_[relB[sh], np.zeros(M)]
    L = LAB[:, 0]
    x, y, z, ny = P[:, 0], P[:, 1], P[:, 2], NR[:, 1]
    say("points: %d shown body texels, %d head texels (%d painted over half); colours up to %.3f" % (nb, M, (pH > 0.5).sum(), rgbB0.max()))
    # marks, and the shaded white taken out of them
    Lm4 = local_median(L, P, NR, 0.004)
    bm4 = local_median(LAB[:, 2], P, NR, 0.004)
    q = texel_median(L, P, 0.0008)
    grey0 = grow(P, Lm4 < 40, Lm4 < GB)
    grey0 = grow(P, grey0, (q < GB) & (dist_to(P, grey0, 0.02) <= 0.003))
    core = grey0 & (Lm4 < 40) & (bm4 < 6)
    zone = body & (y > ZY) & ((z < Z1) | (y > FY0))
    shaded = grey0 & zone & (dist_to(P, core, 0.02) > 0.005)
    opac = np.ones(len(P))
    opac[shaded] = np.maximum(1 - sstep(Z0, Z1, z[shaded]), sstep(FY0, FY1, y[shaded]))
    grey = grey0 & ~shaded
    white = ~grey
    dg, dw = dist_to(P, grey, 0.02), dist_to(P, white, 0.02)
    # a mark's mixed part: its outer 2.5 mm; and, in the zone, whatever of it is not dark neutral core (the band between
    # a core and the shaded white beside it). The rest is the mark's inside and never moves.
    rim = grey & ((dw < 0.0025) | (zone & ~core))
    inner = grey & ~rim
    int0 = white & (dg >= 0.005)
    src_t = (int0 & (pS < 0.1)) | (white & isH & (pS >= 0.1) & (dg >= 0.002))
    say("marks %d (were %d: %d taken out as white in shade, %d of them ahead of z %.2f); white %d, of it %d at least 5 mm from a mark" % (
        grey.sum(), grey0.sum(), shaded.sum(), (shaded & (z < Z0)).sum(), Z0, white.sum(), int0.sum()))
    say("of the shaded white, on the hind legs behind z %.2f: %d (%d of them in full, below y %.2f)" % (Z1, (shaded & (z >= Z1)).sum(), (shaded & (z >= Z1) & (y > FY1)).sum(), FY1))
    # white cells and their local white level W
    wi = np.where(white)[0]
    uniq, inv = cells_of(P[wi], CELL)
    n = len(uniq)
    cc, cn = cell_mean(inv, n, P[wi]), cell_mean(inv, n, NR[wi])
    cn /= np.maximum(np.linalg.norm(cn, axis=1, keepdims=True), 1e-12)
    cint = np.bincount(inv, weights=src_t[wi].astype(float), minlength=n)
    cval = cell_mean(inv, n, LAB[wi], src_t[wi].astype(float))
    call = cell_mean(inv, n, LAB[wi])
    chead = cell_mean(inv, n, isH[wi].astype(float)) > 0.5
    cpS = cell_mean(inv, n, pS[wi])
    ctr = cell_mean(inv, n, (relS[wi] >= 0.9).astype(float), src_t[wi].astype(float))
    src = cint > 0
    Wall = np.zeros((n, 3))
    g = cval[src, 0]
    Wall[src], _ = spread(cc[src], cn[src], cint[src], cval[src], cc[src], cn[src], 0.004, 0.010, like=(g, g, 6.0))
    pin = np.where(src & chead & (cpS >= 0.05))[0]  # in the painting: 8 mm wide inside, 4 mm near its edge
    if len(pin):
        outside = isH & (pS < 0.05)
        beta = sstep(0.0, 0.012, cKDTree(P[outside]).query(cc[pin], workers=-1)[0])
        W8, _ = spread(cc[src], cn[src], cint[src], cval[src], cc[pin], cn[pin], 0.008, 0.020)
        Wall[pin] = (1 - beta[:, None]) * Wall[pin] + beta[:, None] * W8
    rest = np.where(~src)[0]
    ext, got = spread(cc[src], cn[src], cint[src], Wall[src], cc[rest], cn[rest], 0.005, 0.020)
    Wall[rest[got]] = ext[got]
    left = rest[~got]
    if len(left):  # no clear white near: the lighter end of the cell's own neighbourhood
        d, j = cKDTree(cc).query(cc[left], k=40, distance_upper_bound=0.006, workers=-1)
        ok = np.isfinite(d)
        jj = np.where(ok, j, 0)
        nl = np.where(ok, call[jj, 0], np.nan)
        top = ok & (nl >= np.nanmedian(nl, 1)[:, None])
        Wall[left, 0] = np.nanpercentile(nl, 80, axis=1)
        Wall[left, 1:] = (top[..., None] * call[jj, 1:]).sum(1) / np.maximum(top.sum(1), 1)[:, None]
    say("white cells %d: %d with clear white in them, %d given the white beside them, %d on their own" % (n, src.sum(), got.sum(), len(left)))
    # the reference white R and the target T
    anchor = src & ~chead & (ctr >= 0.8) & (Wall[:, 0] >= 72) & (Wall[:, 2] <= 6)
    aL, aR = anchor & (cc[:, 0] > MID), anchor & (cc[:, 0] <= MID)
    R = 0.5 * (np.median(Wall[aL], 0) + np.median(Wall[aR], 0))
    dev = LIM * np.tanh((Wall[anchor] - R) / LIM)
    _, kinv = cells_of(cc[anchor], 0.006)
    m = kinv.max() + 1
    kc, kcnt = cell_mean(kinv, m, cc[anchor], cint[anchor]), np.bincount(kinv, weights=cint[anchor], minlength=m)
    kdev = cell_mean(kinv, m, dev, cint[anchor])
    mass = np.array([(np.exp(-((kc[i] - kc) ** 2).sum(1) / (2 * 0.06 ** 2)) * kcnt).sum() for i in range(m)])
    lam = 0.05 * float(np.median(mass))

    def target(pts):
        o = np.zeros((len(pts), 3))
        for s in range(0, len(pts), 1000):
            ww = np.exp(-((pts[s:s + 1000, None] - kc[None]) ** 2).sum(2) / (2 * 0.06 ** 2)) * kcnt[None]
            o[s:s + 1000] = (ww @ kdev) / (ww.sum(1, keepdims=True) + lam)
        return R + o

    T = target(cc)
    say("bright white: %d cells (left %d: Lab %s; right %d: Lab %s); R = %s" % (
        anchor.sum(), aL.sum(), np.round(np.median(Wall[aL], 0), 1), aR.sum(), np.round(np.median(Wall[aR], 0), 1), np.round(R, 2)))
    # per texel: W and T; G, the level of the nearest mark's inside; how white the texel is
    Wp_, Tp_ = np.zeros((len(P), 3)), np.zeros((len(P), 3))
    Wp_[wi], _ = read_field((cc, Wall, CELL), P[wi])
    Tp_[wi], _ = read_field((cc, T, CELL), P[wi])
    ri = np.where(rim)[0]
    ru, rinv = cells_of(P[ri], CELL)
    rcc, rcn = cell_mean(rinv, len(ru), P[ri]), cell_mean(rinv, len(ru), NR[ri])
    rcn /= np.maximum(np.linalg.norm(rcn, axis=1, keepdims=True), 1e-12)
    rv, rg = spread(cc, cn, np.ones(n), Wall, rcc, rcn, 0.003, 0.012)
    Wp_[ri], Tp_[ri], okr = rv[rinv], target(rcc)[rinv], rg[rinv]
    wtree = cKDTree(P[wi])
    opac[ri] = opac[wi[wtree.query(P[ri], workers=-1)[1]]]  # a mark's mixed part fades as the white beside it does
    Lb2 = local_median(L, P, NR, 0.002)
    near = (white & (dg < 0.008)) | rim
    ni = np.where(near)[0]
    gi_ = np.where(inner)[0]
    Gp = np.full(len(P), np.nan)
    if len(gi_) and len(ni):
        gu, ginv = cells_of(P[gi_], CELL)
        gc, gn = cell_mean(ginv, len(gu), P[gi_]), cell_mean(ginv, len(gu), NR[gi_])
        gn /= np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-12)
        gl, gcnt = cell_mean(ginv, len(gu), L[gi_])[:, None], np.bincount(ginv, minlength=len(gu)).astype(float)
        nu, ninv = cells_of(P[ni], CELL)
        ncc, ncn = cell_mean(ninv, len(nu), P[ni]), cell_mean(ninv, len(nu), NR[ni])
        ncn /= np.maximum(np.linalg.norm(ncn, axis=1, keepdims=True), 1e-12)
        gv, gg = spread(gc, gn, gcnt, gl, ncc, ncn, 0.004, 0.012)
        Gp[ni] = np.where(gg, gv[:, 0], np.nan)[ninv]
    noG = near & ~np.isfinite(Gp)  # a wisp or thin mark with no inside: the darker end of the mark texels beside it
    if noG.any():
        tk = cKDTree(P[grey])
        d, j = tk.query(P[noG], k=24, distance_upper_bound=0.010, workers=-1)
        ok = np.isfinite(d)
        lg = np.sort(np.where(ok, L[grey][np.where(ok, j, 0)], np.inf), 1)
        cnt = ok.sum(1)
        Gp[noG] = np.where(cnt > 0, lg[np.arange(len(lg)), np.maximum((cnt - 1) // 4, 0)], GB - 12)
    den = Wp_[:, 0] - Gp
    fu = np.clip((Lb2 - Gp) / np.maximum(den, 6.0), 0, 1)
    conf = sstep(6.0, 12.0, den)
    fmix = np.where(white, conf * fu + (1 - conf) * sstep(0.0, 0.004, dg), conf * fu)
    full = np.maximum(sstep(0.005, 0.008, dg), sstep(0.85, 1.0, fmix))
    factor = np.zeros(len(P))
    factor[white] = 1.0
    wn = near & white
    factor[wn] = ((1 - full) * fmix + full)[wn]
    factor[ri] = np.where(okr, fmix[ri], 0.0)
    factor[white] *= opac[white]
    factor[ri] *= opac[ri]
    okr_all = np.zeros(len(P), bool)
    okr_all[ri] = okr
    in_range = white & (Tp_[:, 0] - Wp_[:, 0] <= HL) & (np.linalg.norm(Wp_[:, 1:] - Tp_[:, 1:], axis=1) <= HC)
    say("near marks: %d white texels within 8 mm, %d mark-rim texels; G from a mark's inside for %d, from the mark beside for %d; mark and white under 12 apart for %.1f%%" % (
        wn.sum(), len(ri), (near & ~noG).sum(), noG.sum(), 100 * (den[near] < 12).mean()))
    # the painted face: the white level and target at every painted texel (white or not)
    hm = np.where(isH & (pw > 0))[0]
    Wm, Tm = Wp_[hm].copy(), Tp_[hm].copy()
    nw = ~white[hm] | (Wm[:, 0] <= 0)
    hs = src & chead
    if nw.any():
        fu_, finv = cells_of(P[hm[nw]], CELL)
        fc, fn = cell_mean(finv, len(fu_), P[hm[nw]]), cell_mean(finv, len(fu_), NR[hm[nw]])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        fv, fg = spread(cc[hs], cn[hs], cint[hs], Wall[hs], fc, fn, 0.010, 0.040)
        if (~fg).any():
            fv2, fg2 = spread(cc[hs], cn[hs], cint[hs], Wall[hs], fc[~fg], fn[~fg], 0.030, 0.150)
            fv[~fg] = np.where(fg2[:, None], fv2, np.median(Wall[hs], 0))
        Wm[nw] = fv[finv]
        Tm[nw] = target(fc)[finv]
    say("painted face: %d texels, %d of them not white (their white level spread from the face's white)" % (len(hm), nw.sum()))
    base = np.zeros((len(P), 3))  # the 2 mm median colour, for the painted texels
    hx = np.where(isH & (pS > 0.02))[0]
    for ci in range(3):
        base[hx, ci] = Lb2[hx] if ci == 0 else local_median(LAB[hx, ci], P[hx], NR[hx], 0.002)
    # the body texels the head piece hides: they follow the white cells beside them
    hb = np.where(hidden)[0]
    tcw = cKDTree(cc)
    d, j = tcw.query(pos[hb], k=8, distance_upper_bound=0.015, workers=-1)
    ok = np.isfinite(d)
    wj = np.where(ok, np.exp(-np.where(ok, d, 0) ** 2 / (2 * 0.003 ** 2)), 0) + 1e-30 * ok
    jj = np.where(ok, j, 0)
    dn = np.maximum(wj.sum(1), 1e-300)[:, None]
    Wh, Th = (wj[..., None] * Wall[jj]).sum(1) / dn, (wj[..., None] * T[jj]).sum(1) / dn
    fh = np.clip((texel_median(labB[hb, 0], pos[hb], 0.0008) - GB) / np.maximum(Wh[:, 0] - GB, 6.0), 0, 1) * ok.any(1)
    # what the checks need, fixed before the change
    dh = np.full(len(P), 1.0)
    dh[:nb] = np.minimum(cKDTree(th).query(P[:nb], distance_upper_bound=0.05, workers=-1)[0], 1.0)
    regions = {
        "chest": body & (z < -0.25) & (y > -0.12) & (y < 0.03) & (dh >= 0.03),
        "throat": body & (dh < 0.03) & (y > -0.13),
        "left front leg": body & (x > MID + 0.01) & (y > 0.04) & (z < -0.15),
        "right front leg": body & (x < MID - 0.01) & (y > 0.04) & (z < -0.15),
        "belly": body & (y > 0.0) & (z > -0.12) & (z < 0.03) & (ny > 0.5),
        "left lower flank": body & (x > MID + 0.03) & (y > -0.02) & (y < 0.06) & (z > -0.15) & (z < 0.05) & (ny <= 0.5),
        "right lower flank": body & (x < MID - 0.03) & (y > -0.02) & (y < 0.06) & (z > -0.15) & (z < 0.05) & (ny <= 0.5),
        "hind paws": body & (y > 0.10) & (z > 0.03),
        "head rim": isH & (pS < 0.05)}
    refs = {
        "left flank": body & (x > MID + 0.03) & (y > -0.13) & (y < -0.01) & (z > -0.09) & (z < 0.09),
        "right flank": body & (x < MID - 0.03) & (y > -0.19) & (y < -0.07) & (z > -0.03) & (z < 0.09)}
    regions = {k: v & int0 for k, v in regions.items()}
    refs = {k: v & int0 for k, v in refs.items()}
    regions["painted face's white"] = isH & (pS >= 0.9) & white & (dg >= 0.002)
    regions["shaded white ahead of the hind legs"] = shaded & (z < Z0)
    regions["shaded white on the hind feet"] = shaded & (z >= Z1) & (y > FY1)
    pop = int0 & (body | (pS < 0.05))  # the shown white well off the marks, outside the painting
    clear = int0 & (dg >= 0.008) & (pS < 0.05)
    hd, hj = cKDTree(P[:nb]).query(th, distance_upper_bound=0.005, workers=-1)
    hi = np.where(np.isfinite(hd))[0]  # the join: head texels with a shown body texel within 5 mm, and that texel
    hj = hj[hi]
    pr_old = first_run_pairs(pos, nrm, srgb2lab(t["body_rgb"].astype(np.float64))[:, 0], hidden)
    say("regions (texels): " + ", ".join("%s %d" % (k, v.sum()) for k, v in {**regions, **refs}.items()))
    say("before: %.1f%% of the clear white has a 4 mm median under 65, %.1f%% has b over 7" % (
        100 * (Lm4[pop] < 65).mean(), 100 * (bm4[pop] > 7).mean()))
    rep = {"R": [float(v) for v in R], "anchors": int(anchor.sum()), "anchors_left_Lab": med3(Wall, aL), "anchors_right_Lab": med3(Wall, aR),
           "white_cells": int(n), "marks": int(grey.sum()), "marks_before_the_shaded_white_came_out": int(grey0.sum()),
           "shaded_white": int(shaded.sum()), "white": int(white.sum()), "clear_white": int(pop.sum()),
           "before": {"regions": {k: {"texels": int(v.sum()), "Lab": med3(LAB, v)} for k, v in {**regions, **refs}.items()},
                      "share_under_L65": float((Lm4[pop] < 65).mean()), "share_b_over_7": float((bm4[pop] > 7).mean())}}
    cls = rgbB0.copy()
    cls[sh[shaded[:nb]]] = 0.45 * cls[sh[shaded[:nb]]] + 0.55 * np.array([1.0, 0.0, 1.0])
    cls[sh[rim[:nb]]] = 0.45 * cls[sh[rim[:nb]]] + 0.55 * np.array([1.0, 0.6, 0.0])
    cls[sh[(inner & zone)[:nb]]] = 0.6 * cls[sh[(inner & zone)[:nb]]] + 0.4 * np.array([0.0, 0.9, 1.0])
    save(cls, rc, os.path.join(out, "even_class_body.jpg"))
    spread0 = {k: [pc(L[v], 10), pc(L[v], 90)] for k, v in {**regions, **refs}.items() if v.any()}
    h0 = L - Lm4
    eye_m = [isH & (np.linalg.norm(P - e, axis=1) < 0.006) for e in eyes]
    nose_m = isH & (np.linalg.norm(P - nose, axis=1) < 0.006)
    pmarks = isH & (pS >= 0.9) & grey & (dw >= 0.003)
    cmarks = isH & (pS < 0.05) & grey & (dw >= 0.003)
    fadew = isH & white & (pS > 0.05) & (pS < 0.95) & (dg >= 0.002)
    edge = near & (pw == 0) & (opac == 1) & (den >= 12) & ((rim & okr_all) | (white & (dg < 0.005)))
    sd = np.where(grey, -dw, dg)  # signed distance from a mark's edge
    only = [s for s in os.environ.get("ONLY", "").split(",") if s]
    for tag, r, sc in VARIANTS:
        if only and (tag[1:] or "first") not in only:
            continue
        ch = change(Wp_, Tp_, r, sc)
        candA = LAB + factor[:, None] * ch  # the coat's rule
        newS = candA.copy()
        labm, oog_f = relight(base[hm], Wm, Wm + change(Wm, Tm, r, sc))
        labm = labm + (LAB[hm] - base[hm])  # the texel's own fine detail, unchanged
        labm[:, 0] = np.clip(labm[:, 0], 0, 100)
        c0, c1 = np.hypot(LAB[hm, 1], LAB[hm, 2]), np.hypot(labm[:, 1], labm[:, 2])
        labm[:, 1:] *= np.minimum(1.0, np.maximum(1.15 * c0, 2.0) / np.maximum(c1, 1e-9))[:, None]
        a_lin, m_lin = lab2lin(candA[hm]), lab2lin(labm)
        mix = np.clip((1 - pw[hm])[:, None] * a_lin + pw[hm][:, None] * m_lin, 0, 1)
        newS[hm] = srgb2lab(lin2srgb(mix))
        newB, newH = labB.copy(), newS[nb:]
        newB[sh] = newS[:nb]
        newB[hb] = labB[hb] + fh[:, None] * change(Wh, Th, r, sc)
        rgbB1, rgbH1 = rgbB0.copy(), rgbH0.copy()
        chB, chH = np.abs(newB - labB).max(1) > 0, np.abs(newH - labH).max(1) > 0
        linB, linH = lab2lin(newB[chB]), lab2lin(newH[chH])
        oog = float(np.r_[((linB < -1e-9) | (linB > 1 + 1e-9)).any(1), ((linH < -1e-9) | (linH > 1 + 1e-9)).any(1)].mean())
        rgbB1[chB], rgbH1[chH] = lin2srgb(linB), lin2srgb(linH)
        dS = newS - LAB
        nL, nb_ = newS[:, 0], newS[:, 2]
        Lm4n, bm4n = local_median(nL, P, NR, 0.004), local_median(nb_, P, NR, 0.004)
        h1 = nL - Lm4n
        v = {"r": r, "cast_residual": HC + sc}
        # W2
        v["regions"], ok2 = {}, True
        for k, msk in {**regions, **refs}.items():
            a = med3(newS, msk)
            e = {"texels": int(msk.sum()), "Lab_before": med3(LAB, msk), "Lab_after": a,
                 "b_90th_after": pc(nb_[msk], 90), "L_10_90_before": spread0.get(k), "L_10_90_after": [pc(nL[msk], 10), pc(nL[msk], 90)]}
            if k in regions and msk.sum() >= 2000:
                if k.startswith("shaded"):
                    e["pass"] = bool(R[0] - 8 <= a[0] <= R[0])
                else:
                    e["pass"] = bool(R[0] - 8 <= a[0] <= R[0] and a[2] <= R[2] + 3 and (k.startswith("painted") or e["b_90th_after"] <= R[2] + 4))
                ok2 &= e["pass"]
            v["regions"][k] = e
        med = {k: np.median(newS[msk], 0) for k, msk in regions.items() if msk.sum() >= 2000}
        legs = [med[k] for k in ("left front leg", "right front leg") if k in med]
        flanks = [med[k] for k in ("left lower flank", "right lower flank") if k in med]
        v["between"] = {}
        for name, a, b, lim in (("chest and front legs", med.get("chest"), np.mean(legs, 0) if legs else None, 2.0),
                                ("chest and lower flanks", med.get("chest"), np.mean(flanks, 0) if flanks else None, 3.0),
                                ("throat and chest", med.get("throat"), med.get("chest"), 2.5),
                                ("belly and chest", med.get("belly"), med.get("chest"), 3.0),
                                ("left and right front leg", med.get("left front leg"), med.get("right front leg"), 2.5),
                                ("head rim and throat", med.get("head rim"), med.get("throat"), 2.5),
                                ("painted face's white and throat", med.get("painted face's white"), med.get("throat"), 3.0)):
            if a is not None and b is not None:
                dE = de00(a, b)
                v["between"][name] = {"dE00": dE, "limit": lim, "pass": bool(dE <= lim)}
                ok2 &= dE <= lim
        v["W2_pass"] = bool(ok2)
        # W3
        v["W3"] = {"share_under_L65": float((Lm4n[pop] < 65).mean()), "share_b_over_7": float((bm4n[pop] > 7).mean())}
        v["W3"]["pass"] = bool(v["W3"]["share_under_L65"] < 0.05 and v["W3"]["share_b_over_7"] < 0.05)
        # W4: no new steps
        moved = np.abs(dS[:, 0]) > 1

        def steps(a_mask, b_mask, seed):
            pr = pairs_between(P, a_mask, b_mask, 0.0035, 0.0045, 30000, seed)
            if not len(pr):
                return {"pairs": 0}
            d0, d1 = np.abs(Lm4[pr[:, 0]] - Lm4[pr[:, 1]]), np.abs(Lm4n[pr[:, 0]] - Lm4n[pr[:, 1]])
            sm = d0 <= 1.5
            return {"pairs": int(len(pr)), "step_95th_before": pc(d0, 95), "step_95th_after": pc(d1, 95),
                    "growth_95th": pc(np.maximum(d1 - d0, 0), 95), "growth_99th": pc(np.maximum(d1 - d0, 0), 99),
                    "smooth_pairs": int(sm.sum()), "smooth_pairs_step_95th_after": pc(d1[sm], 95)}

        v["W4"] = steps(moved & clear, clear, 11)
        v["W4"]["pass"] = bool(v["W4"]["pairs"] and v["W4"]["growth_95th"] <= 0.5 and v["W4"]["smooth_pairs_step_95th_after"] <= 1.8)
        v["W4"]["apart"] = {"5 to 8 mm from a mark": steps(moved & int0 & (dg < 0.008) & (pS < 0.05), int0 & (pS < 0.05), 12),
                            "the painting's fade": steps(moved & int0 & (pS >= 0.05) & (pS < 0.95), int0, 13),
                            "the shaded white": steps(moved & shaded & int0, int0, 14)}
        # W5
        still = in_range & (pw == 0)
        f1 = step_stats(labB[:, 0], newB[:, 0], pr_old)
        keep = inner & (pw == 0)
        eye_up = [pc(dS[m_, 0], 50) for m_ in eye_m]
        v["W5"] = {"mark_insides_texels": int(keep.sum()), "mark_insides_largest_change": float(np.abs(dS[keep]).max()) if keep.any() else 0.0,
                   "white_within_range_texels": int(still.sum()), "white_within_range_largest_change": float(np.abs(dS[still]).max()) if still.any() else 0.0,
                   "largest_darkening": float(dS[:, 0].min()), "flank_fixed_pairs": f1,
                   "left_flank_lift_5_50_95": [pc(dS[refs["left flank"], 0], q_) for q_ in (5, 50, 95)],
                   "right_flank_lift_5_50_95": [pc(dS[refs["right flank"], 0], q_) for q_ in (5, 50, 95)],
                   "eyes_lift_median": eye_up, "eyes_L_before_after": [[pc(L[m_], 50), pc(nL[m_], 50)] for m_ in eye_m],
                   "nose_lift_median": pc(dS[nose_m, 0], 50), "nose_Lab_before_after": [med3(LAB, nose_m), med3(newS, nose_m)],
                   "painting_marks_L_before_after": [pc(L[pmarks], 50), pc(nL[pmarks], 50)], "coat_marks_on_the_head_L": pc(L[cmarks], 50)}
        v["W5"]["pass"] = bool(v["W5"]["mark_insides_largest_change"] == 0 and v["W5"]["white_within_range_largest_change"] == 0
                               and v["W5"]["largest_darkening"] >= -0.5 and f1["step_99th_after"] < 5 and max(eye_up) <= 3
                               and v["W5"]["nose_lift_median"] <= 12 and 19 <= v["W5"]["painting_marks_L_before_after"][1] <= 27)
        # W6
        mb, ma = np.abs(LAB[nb + hi, 0] - LAB[hj, 0]), np.abs(newS[nb + hi, 0] - newS[hj, 0])
        v["W6"] = {"pairs": int(len(hi)), "mismatch_median_before": pc(mb, 50), "mismatch_median_after": pc(ma, 50),
                   "mismatch_95th_before": pc(mb, 95), "mismatch_95th_after": pc(ma, 95), "growth_95th": pc(ma - mb, 95)}
        v["W6"]["pass"] = bool(v["W6"]["growth_95th"] <= 1.0)
        # W7
        mc = moved & clear
        _, kinv2 = cells_of(P[mc], 0.006)
        cnt = np.bincount(kinv2)
        s0 = np.sqrt(np.maximum(cell_mean(kinv2, len(cnt), h0[mc] ** 2) - cell_mean(kinv2, len(cnt), h0[mc]) ** 2, 0))
        s1 = np.sqrt(np.maximum(cell_mean(kinv2, len(cnt), h1[mc] ** 2) - cell_mean(kinv2, len(cnt), h1[mc]) ** 2, 0))
        tx = (cnt >= 30) & (s0 >= 1.0)
        pf = isH & (pS >= 0.9)
        v["W7"] = {"texels": int(mc.sum()), "detail_size_before": float(h0[mc].std()), "difference_size": float((h1 - h0)[mc].std()),
                   "textured_patches": int(tx.sum()), "textured_size_ratio_median": float(np.median(s1[tx] / s0[tx])) if tx.any() else None,
                   "textured_size_ratio_10_90": [pc(s1[tx] / s0[tx], 10), pc(s1[tx] / s0[tx], 90)] if tx.any() else None,
                   "painting_correlation": float(np.corrcoef(h0[pf], h1[pf])[0, 1]), "painting_size_ratio": float(h1[pf].std() / max(h0[pf].std(), 1e-9)),
                   "out_of_range_before_clipping": oog, "painting_out_of_range": oog_f}
        v["W7"]["pass"] = bool(v["W7"]["difference_size"] <= 0.5 and (not tx.any() or 0.9 <= v["W7"]["textured_size_ratio_median"] <= 1.1)
                               and v["W7"]["painting_correlation"] >= 0.95 and oog < 0.001 and oog_f < 0.001)
        # W10: mark edges
        Wn = Wp_[:, 0] + ch[:, 0]
        q0, q1 = (L[edge] - Gp[edge]) / den[edge], (nL[edge] - Gp[edge]) / np.maximum(Wn[edge] - Gp[edge], 1e-6)
        big = near & (pw == 0) & (opac == 1) & (ch[:, 0] >= 10)
        v["W10"] = {"texels": int(edge.sum()), "place_shift_50_90_99": [pc(np.abs(q1 - q0), q_) for q_ in (50, 90, 99)],
                    "lift_by_distance_from_the_edge_mm": {"%g to %g" % (1000 * a, 1000 * b): {
                        "texels": int((big & (sd >= a) & (sd < b)).sum()), "lift_median": pc(dS[big & (sd >= a) & (sd < b), 0], 50),
                        "full_lift_median": pc(ch[big & (sd >= a) & (sd < b), 0], 50)}
                        for a, b in ((-0.0025, -0.001), (-0.001, 0), (0, 0.001), (0.001, 0.0025), (0.0025, 0.005), (0.005, 0.008))}}
        v["W10"]["pass"] = bool(v["W10"]["place_shift_50_90_99"][1] <= 0.10)
        # W11: the fade
        fi = np.where(fadew[hm])[0]
        dis = np.abs(candA[hm][fi, 0] - labm[fi, 0])
        v["W11"] = {"texels": int(len(fi)), "disagreement_median": pc(dis, 50), "disagreement_95th": pc(dis, 95)}
        v["W11"]["pass"] = bool(len(fi) == 0 or (v["W11"]["disagreement_median"] <= 1.0 and v["W11"]["disagreement_95th"] <= 2.0))
        v["changed"] = {"body_texels": int(chB.sum()), "of_them_hidden": int(chB[hidden].sum()), "head_texels": int(chH.sum()),
                        "share_of_shown_body": float(chB[~hidden].mean()), "lift_of_changed_5_50_95": [pc(dS[np.abs(dS[:, 0]) > 0, 0], q_) for q_ in (5, 50, 95)],
                        "shaded_white_lift_5_50_95": [pc(dS[shaded, 0], q_) for q_ in (5, 50, 95)]}
        v["all_number_checks_pass"] = bool(all(v[k]["pass"] for k in ("W3", "W4", "W5", "W6", "W7", "W10", "W11")) and v["W2_pass"])
        rep["first" if not tag else tag[1:]] = v
        save(rgbB1, rc, os.path.join(out, "a2s_cat_tex_c7even%s.jpg" % tag))
        save(rgbH1, hrc, os.path.join(out, "a2s_graft_tex_c7even%s.jpg" % tag))
        save(np.repeat(np.clip((newB[:, :1] - labB[:, :1]) / 40.0, 0, 1), 3, 1), rc, os.path.join(out, "even_dL_body%s.jpg" % tag))
        save(np.repeat(np.clip((newH[:, :1] - labH[:, :1]) / 40.0, 0, 1), 3, 1), hrc, os.path.join(out, "even_dL_head%s.jpg" % tag))
        np.savez_compressed(os.path.join(out, "even_texels%s.npz" % tag), body_rgb=rgbB1, head_rgb=rgbH1)
        say("version %r: %s" % (tag or "first", json.dumps(v)))
    json.dump(rep, open(os.path.join(out, "even.json"), "w"), indent=1)
    say("done")


if __name__ == "__main__":
    main()
