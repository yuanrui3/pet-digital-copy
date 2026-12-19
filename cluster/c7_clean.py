"""Local repairs of creator 7's coat on the page cat's body: three places, everything else left exactly as it is
(PROTOCOL_CAT.md, "Creator 7's cat: the three small flaws"). CPU only. Private.

usage: python c7_clean.py TEXELS_NPZ OUT [HEAD_TEX]
  TEXELS_NPZ: c7_coat.py's texels.npz (DUMP=1): every body texel's rest position, normal, colour before any picture
  file was written, what was painted and what was filled, and which texels the head piece hides.
  HEAD_TEX: the head piece's texture as judged (with the painted face); needed only for place H.
env: PLACES (default "A,B,B2,C,H"; a place left out keeps its colours), TAG
  A  left flank: inside white fur, a patchwork of exposures (a bright white against a cream white along a torn edge,
     and against a duller white lower down along a ragged line). A grey support is built first (median lightness
     under 40, grown through under 47, plus dark wisps joined to it within 3 mm) and keeps its colour exactly;
     everything else in the place is white fur. Its lightness is split into a base that follows exposure steps
     (bilateral: 6 mm, 3.5 points; read at each texel from the cells round it, weighted by likeness of lightness
     too) and a small detail; the base is replaced by one smooth white (a 55 mm wide average, pulled 40% to the
     place's median), the detail is kept through a soft limit of 2 points, the colour cast is replaced. Fur within
     8 mm of the grey support is moved in proportion to how white it is (0 at the support's own lightness, all the
     way at the local white level), so a soft edge keeps its width and shape. Full strength within 13 cm, fading
     out at 17.5 cm.
  B  low on the right front leg (B2: the same on the left front leg), C the throat under the chin: all white on the
     cat. Bad texels: 14 points darker than the part's white, grown through 6 (B: plus everything filled before; C:
     plus the texels the head piece hides), widened by 6 mm. All of it is kept out of the donors (B: donors are
     trusted paint only, since the earlier fill is the grey sock; C: any clean shown texel, since the earlier fill
     is the clean cream round the fleck). Refilled by a smooth (harmonic) fill from clean white outside, with a
     weak pull to the local white; blended only in a 5 mm band outside the bad area; no detail added. Each place
     fades out towards its edge.
  H  the head piece's lower rim under the chin, where a few mm of the fleck sit on the head piece's own texture: dark
     head texels within 6 mm of the shown throat and below the mouth take the throat's filled colour (2 to 5 mm
     blend). Every other head texel keeps its colour exactly.
Texels are about 7 per square mm, so medians and fills work on 1 to 2 mm cells of the surface, not on single texels.
Writes OUT/a2s_cat_tex_c7clean.jpg (quality 97, no colour subsampling, gutter filled from the nearest painted texel),
a2s_cat_tex_c7same.jpg (the untouched colours through the same encoder: the control), clean.json (the numbers of
checks F1 to F4, on texel pairs fixed before the repair), clean_changed.jpg (where colours moved, by place) and, if
place H changed anything, a2s_graft_tex_c7clean.jpg.
"""
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

SIZE = 2048
COS = np.cos(np.radians(55.0))  # neighbours must face the same way within 55 degrees
A_C, A_CORE, A_OUT = np.array([0.07, -0.11, -0.02]), 0.13, 0.175
A_CORE1, A_OUT1 = 0.10, 0.13  # the first run's sizes: only to re-create its fixed pairs
GB = 47.0  # the lightness at the grey support's edge
B_C, B_CORE, B_OUT = np.array([-0.05, 0.08, -0.22]), 0.08, 0.11
B2_C = np.array([0.035, 0.08, -0.22])  # the left front leg, same sizes as B
C_C, C_CORE, C_OUT = np.array([0.0, -0.06, -0.30]), 0.05, 0.08
M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
WHITE = np.array([0.95047, 1.0, 1.08883])


def srgb2lab(rgb):
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = lin @ M_RGB2XYZ.T / WHITE
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(np.maximum(xyz, 1e-9)), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def lab2srgb(lab):
    fy = (lab[:, 0] + 16) / 116
    f = np.stack([fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200], 1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * WHITE
    lin = np.clip(xyz @ np.linalg.inv(M_RGB2XYZ).T, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def sstep(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def otsu(v, bins=128):
    """the lightness that best splits v in two classes"""
    hist, edges = np.histogram(v, bins=bins)
    pr, c = hist / hist.sum(), (edges[:-1] + edges[1:]) / 2
    w0, m = np.cumsum(pr), np.cumsum(pr * c)
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (m[-1] * w0 - m) ** 2 / (w0 * (1 - w0))
    return float(c[np.nanargmax(var)])


def cells_of(pos, h):
    """the cell of side h each point falls in -> the cells' integer coordinates, and each point's cell"""
    ijk = np.floor(pos / h).astype(np.int64) + (1 << 20)
    uk, inv = np.unique((ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2], return_inverse=True)
    m = (1 << 21) - 1
    return np.stack([uk >> 42, (uk >> 21) & m, uk & m], 1) - (1 << 20), inv.ravel()


def cell_mean(inv, n, vals, w=None):
    w = np.ones(len(inv)) if w is None else w
    den = np.maximum(np.bincount(inv, weights=w, minlength=n), 1e-12)
    if vals.ndim == 1:
        return np.bincount(inv, weights=vals * w, minlength=n) / den
    return np.stack([np.bincount(inv, weights=vals[:, c] * w, minlength=n) for c in range(vals.shape[1])], 1) / den[:, None]


def local_median(vals, pos, nrm, r, h=0.001, gate=True, field=False):
    """the median of vals within r on the surface. Texels are far denser than r (about 7 per square mm), so the
    median is taken over 1 mm cells' means and each texel gets its cell's value"""
    uniq, inv = cells_of(pos, h)
    n = len(uniq)
    cv, cc, cn = cell_mean(inv, n, vals), cell_mean(inv, n, pos), cell_mean(inv, n, nrm)
    cn /= np.maximum(np.linalg.norm(cn, axis=1, keepdims=True), 1e-12)
    k = int(min(n, max(16, 2.2 * np.pi * (r / h) ** 2)))
    d, j = cKDTree(cc).query(cc, k=k, distance_upper_bound=r, workers=-1)
    ok = np.isfinite(d)
    jj = np.where(ok, j, 0)
    if gate:
        ok &= (cn[jj] * cn[:, None]).sum(-1) >= COS
    med = np.nanmedian(np.where(ok, cv[jj], np.nan), 1)
    return (med[inv], (cc, med[:, None], h)) if field else med[inv]


def grow(pos, seed, allowed, link=0.0025, k=12):
    """seed texels plus every allowed texel joined to a seed through allowed texels no more than link apart"""
    use = allowed | seed
    idx = np.where(use)[0]
    if not len(idx) or not seed.any():
        return np.zeros(len(pos), bool)
    d, j = cKDTree(pos[idx]).query(pos[idx], k=k + 1, distance_upper_bound=link, workers=-1)
    ok = np.isfinite(d).ravel()
    rows = np.repeat(np.arange(len(idx)), k + 1)[ok]
    g = coo_matrix((np.ones(ok.sum()), (rows, j.ravel()[ok])), shape=(len(idx), len(idx)))
    _, lab = connected_components(g, directed=False)
    keep = np.zeros(lab.max() + 1, bool)
    keep[lab[seed[idx]]] = True
    out = np.zeros(len(pos), bool)
    out[idx] = keep[lab]
    return out


def dist_to(pos, mask, cap):
    """distance from every texel to the nearest texel of mask (cap where farther)"""
    if not mask.any():
        return np.full(len(pos), cap)
    d, _ = cKDTree(pos[mask]).query(pos, distance_upper_bound=cap, workers=-1)
    return np.minimum(d, cap)


def harmonic_fill(pos, lab, unknown, donor, ref, h=0.002, ell=(0.030, 0.020, 0.020)):
    """a smooth fill of the unknown texels from the donors round them: on 2 mm cells, each unknown cell is the mean of
    its neighbours, with a weak pull to ref (screening lengths ell, metres, for L, a, b). -> Lab for every texel given
    (meaningful where unknown or donor)"""
    use = unknown | donor
    p = pos[use]
    uniq, inv = cells_of(p, h)
    n = len(uniq)
    cu = np.bincount(inv, weights=unknown[use].astype(float), minlength=n)
    cd = np.bincount(inv, weights=donor[use].astype(float), minlength=n)
    unk = cu > 0
    centre = cell_mean(inv, n, p)
    val = cell_mean(inv, n, lab[use], donor[use].astype(float))
    kn = np.where(~unk)[0]
    # the donors' own colours, smoothed over 3 mm (donor cells only, weighted by how many donors each holds)
    tk = cKDTree(centre[kn])
    sp = tk.sparse_distance_matrix(tk, 0.009, output_type="coo_matrix")
    w = np.exp(-sp.data ** 2 / (2 * 0.003 ** 2)) * cd[kn][sp.col]
    Wk = coo_matrix((w, (sp.row, sp.col)), shape=(len(kn), len(kn))).tocsr() + diags(cd[kn])
    sm = (Wk @ val[kn]) / np.asarray(Wk.sum(1))
    x = np.zeros((n, 3))
    x[kn] = sm
    # neighbours: cells touching by a face, an edge or a corner; weight 1 / squared distance in cells
    pr = cKDTree(uniq.astype(float)).query_pairs(1.75, output_type="ndarray")
    d2 = ((uniq[pr[:, 0]] - uniq[pr[:, 1]]) ** 2).sum(1).astype(float)
    W = coo_matrix((1.0 / d2, (pr[:, 0], pr[:, 1])), shape=(n, n))
    W = (W + W.T).tocsr()
    deg = np.asarray(W.sum(1)).ravel()
    nn = np.asarray((W > 0).sum(1)).ravel()
    u = np.where(unk)[0]
    Wuu, Wuk = W[u][:, u], W[u][:, kn]
    for c in range(3):
        lam = (np.maximum(nn[u], 1) / 4.0) * (h / ell[c]) ** 2
        A = diags(deg[u] + lam) - Wuu
        x[u, c] = spsolve(A.tocsc(), Wuk @ x[kn, c] + lam * ref[c])
    out, _ = read_field((centre, x, h), pos)
    return out, (centre, x, h), {"cells": int(n), "cells_solved": int(len(u)), "cells_donor": int(len(kn))}


def read_field(field, pos):
    """the filled colour at any points: the cells round each point, weighted by distance (sigma h) -> Lab, reached"""
    centre, x, h = field
    d, j = cKDTree(centre).query(pos, k=8, distance_upper_bound=3 * h, workers=-1)
    ok = np.isfinite(d)
    wj = np.where(ok, np.exp(-np.where(ok, d, 0) ** 2 / (2 * h ** 2)), 0)
    return (wj[..., None] * x[np.where(ok, j, 0)]).sum(1) / np.maximum(wj.sum(1), 1e-12)[:, None], ok.any(1)


def pairs_between(pos, a_mask, b_mask, lo, hi, n, seed, per=20):
    """up to n texel pairs lo..hi apart, the first of a_mask and the second of b_mask; fixed by seed. The partners are
    thinned first so that about `per` of them lie within hi of a point (texels are far denser than that)"""
    rng = np.random.default_rng(seed)
    ia, ib = np.where(a_mask)[0], np.where(b_mask)[0]
    if not len(ia) or len(ib) < 60:
        return np.zeros((0, 2), int)
    ia = rng.choice(ia, min(n, len(ia)), replace=False)
    tb = cKDTree(pos[ib])
    r50 = np.median(tb.query(pos[rng.choice(ib, min(300, len(ib)), replace=False)], k=50)[0][:, -1])
    frac = min(1.0, per / (50.0 * (hi / max(r50, 1e-6)) ** 2))
    ib = np.sort(rng.choice(ib, max(60, int(len(ib) * frac)), replace=False))
    d, j = cKDTree(pos[ib]).query(pos[ia], k=min(64, len(ib)), distance_upper_bound=hi, workers=-1)
    ok = np.isfinite(d) & (d >= lo)
    pick = np.array([rng.choice(np.where(r)[0]) if r.any() else -1 for r in ok])
    keep = pick >= 0
    return np.stack([ia[keep], ib[j[np.where(keep)[0], pick[keep]]]], 1)


def pc(v, q):
    return float(np.percentile(v, q)) if len(v) else float("nan")


def repair_dark(name, centre, core, outer, pos, nrm, lab, rel, shadow, hidden, side, fade, gate, filled_too, rep):
    """places B and C. filled_too: also treat as bad everything that was filled before, and take donors only from
    paint that was trusted (B: the earlier fill is the grey sock). Without it (C: the earlier fill is the clean cream
    round the fleck) only dark texels and the ones under the head piece are bad, and any clean shown texel may give.
    -> texel indices changed, their new Lab, the blend weight, the part's white, the filled field"""
    d0 = np.linalg.norm(pos - centre, axis=1)
    reg = np.where((d0 < outer) & side)[0]
    p, nr, lb = pos[reg], nrm[reg], lab[reg]
    L = lb[:, 0]
    shown = ~hidden[reg]
    trusted = shown & (rel[reg] >= 0.9) & (shadow[reg] < 0.02)
    Q = float(np.percentile(L[trusted if (filled_too and trusted.sum() > 500) else shown], 75))
    F = Q - local_median(L, p, nr, 0.003, gate=gate)
    seed = (F > 14) | (shadow[reg] > 0.02) | ~shown
    if filled_too:
        seed |= rel[reg] < 0.5
    U0 = grow(p, seed, F > 6)
    dU = dist_to(p, U0, 0.03)
    U = dU <= 0.006
    band = (dU > 0.006) & (dU <= 0.011)
    donor = shown & ~U & ~band & (F <= 6)
    if filled_too and (donor & trusted).sum() > 500:
        donor &= trusted
        which = "trusted paint only"
    else:
        which = "any clean shown texel"
    ann = donor & (dU >= 0.008) & (dU <= 0.025)
    ref = np.median(lb[ann if ann.sum() > 200 else donor], 0)
    fill, field, info = harmonic_fill(p, lb, U | band, donor, ref)
    a_reg = (1 - sstep(core, outer, d0[reg])) * fade[reg]
    w = np.where(U, 1.0, np.where(band, 1 - sstep(0.006, 0.011, dU), 0.0)) * a_reg
    new = lb + w[:, None] * (fill - lb)
    # numbers, at full strength only: fixed pairs across the old edge of the bad area, and the repaired area against
    # the clean white round it
    strong = a_reg >= 0.99
    pr = pairs_between(p, U0 & shown & strong, ~U0 & shown & strong, 0.002, 0.004, 20000, 1)
    step_b = np.abs(L[pr[:, 0]] - L[pr[:, 1]])
    step_a = np.abs(new[pr[:, 0], 0] - new[pr[:, 1], 0])
    inner = U0 & shown & strong
    rep[name] = {"texels_in_place": int(len(reg)), "white_L_75th": Q, "trusted_paint": int(trusted.sum()),
                 "bad_before_widening": int(U0.sum()), "bad_shown": int((U0 & shown).sum()),
                 "bad_hidden": int((U0 & ~shown).sum()), "refilled": int(U.sum()), "blend_band": int(band.sum()),
                 "donors": int(donor.sum()), "donors_are": which, "ring_donors_8_to_25mm": int(ann.sum()),
                 "clean_white_Lab": [float(v) for v in ref], **info,
                 "repaired_at_full_strength": int(inner.sum()),
                 "repaired_median_L_before": float(np.median(L[inner])) if inner.any() else None,
                 "repaired_median_L_after": float(np.median(new[inner, 0])) if inner.any() else None,
                 "repaired_share_over_6_darker_before": float((ref[0] - L[inner] > 6).mean()) if inner.any() else None,
                 "repaired_share_over_6_darker_after": float((ref[0] - new[inner, 0] > 6).mean()) if inner.any() else None,
                 "edge_pairs": int(len(pr)), "edge_step_95th_before": pc(step_b, 95), "edge_step_95th_after": pc(step_a, 95)}
    ch = w > 0
    return reg[ch], new[ch], w[ch], Q, field


def texel_median(vals, pos, r, k=12):
    """a light denoise at texel scale: the median over the texels within r (at most k)"""
    d, j = cKDTree(pos).query(pos, k=k, distance_upper_bound=r, workers=-1)
    ok = np.isfinite(d)
    return np.nanmedian(np.where(ok, vals[np.where(ok, j, 0)], np.nan), 1)


def step_stats(L, new, pr):
    sb, sa = np.abs(L[pr[:, 0]] - L[pr[:, 1]]), np.abs(new[pr[:, 0]] - new[pr[:, 1]])
    bad = sb > 9
    return {"pairs": int(len(pr)), "share_step_over_8_before": float((sb > 8).mean()) if len(pr) else None,
            "share_step_over_8_after": float((sa > 8).mean()) if len(pr) else None,
            "step_95th_before": pc(sb, 95), "step_95th_after": pc(sa, 95), "step_99th_before": pc(sb, 99),
            "step_99th_after": pc(sa, 99), "pairs_over_9_before": int(bad.sum()),
            "of_those_now_under_5": float((sa[bad] < 5).mean()) if bad.any() else None}


def first_run_pairs(pos, nrm, L, hidden):
    """the first run's 30,000 fixed pairs, re-created by its rule and sizes (white within 18 of the bright white,
    2 to 7 mm fade, full strength within 10 cm) -> texel indices (n, 2)"""
    d0 = np.linalg.norm(pos - A_C, axis=1)
    reg = np.where((d0 < A_OUT1 + 0.03) & ~hidden & (pos[:, 0] > -0.04))[0]
    p, nr, l, dr = pos[reg], nrm[reg], L[reg], d0[reg]
    Lm4 = local_median(l, p, nr, 0.004)
    W = float(np.median(Lm4[Lm4 > otsu(Lm4)]))
    a_reg = (1 - sstep(A_CORE1, A_OUT1, dr)) * sstep(-0.01, 0.03, p[:, 0])
    w_old = grow(p, Lm4 >= W - 8, Lm4 >= W - 18)
    full_old = (w_old * sstep(0.002, 0.007, dist_to(p, ~w_old, 0.007)) * sstep(W - 18, W - 8, Lm4) * a_reg) >= 0.99
    return reg[pairs_between(p, full_old, full_old, 0.003, 0.006, 30000, 0)]


def repair_flank(pos, nrm, lab, rel, hidden, rep):
    """place A. -> texel indices changed, their new Lab, the blend weight"""
    pr_old = first_run_pairs(pos, nrm, lab[:, 0], hidden)
    d0 = np.linalg.norm(pos - A_C, axis=1)
    reg = np.where((d0 < A_OUT + 0.03) & ~hidden & (pos[:, 0] > -0.04))[0]
    p, nr, lb, dr, rl = pos[reg], nrm[reg], lab[reg], d0[reg], rel[reg]
    L = lb[:, 0]
    Lm4 = local_median(L, p, nr, 0.004)
    thr = otsu(Lm4)
    W = float(np.median(Lm4[Lm4 > thr]))
    a_reg = (1 - sstep(A_CORE, A_OUT, dr)) * sstep(-0.01, 0.03, p[:, 0])
    print("A: %d texels, lightness splits at %.1f, white at %.1f, grey at %.1f" % (len(reg), thr, W, np.median(Lm4[Lm4 <= thr])), flush=True)
    # the grey support: dark cores, grown through the mid greys, plus dark wisps joined to them within 3 mm
    q = texel_median(L, p, 0.0008)
    grey = grow(p, Lm4 < 40, Lm4 < GB)
    grey = grow(p, grey, (q < GB) & (dist_to(p, grey, 0.02) <= 0.003))
    dg = dist_to(p, grey, 0.02)
    white = ~grey
    good = rl >= 0.5
    interior = white & (dg >= 0.005) & (Lm4 >= 49) & good
    # 1.5 mm cells of white texels: the base that follows exposure steps (bilateral: 6 mm, 3.5 points, cut at 15 mm)
    wi = np.where(white)[0]
    uniq, inv = cells_of(p[wi], 0.0015)
    n = len(uniq)
    cnt = np.bincount(inv, weights=good[wi].astype(float), minlength=n)
    cint = np.bincount(inv, weights=interior[wi].astype(float), minlength=n)
    cc, cL, cn = cell_mean(inv, n, p[wi]), cell_mean(inv, n, L[wi]), cell_mean(inv, n, nr[wi])
    cn /= np.maximum(np.linalg.norm(cn, axis=1, keepdims=True), 1e-12)
    cab = cell_mean(inv, n, lb[wi, 1:])
    tc = cKDTree(cc)
    sp = tc.sparse_distance_matrix(tc, 0.015, output_type="coo_matrix")
    print("A: grey support %d texels, white %d (%d well inside); %d white cells, %d neighbour pairs" % (
        grey.sum(), white.sum(), interior.sum(), n, sp.nnz), flush=True)
    facing = (cn[sp.row] * cn[sp.col]).sum(1) >= COS
    w = np.exp(-sp.data ** 2 / (2 * 0.006 ** 2)) * np.exp(-(cL[sp.row] - cL[sp.col]) ** 2 / (2 * 3.5 ** 2)) * cnt[sp.col] * facing
    Wb = coo_matrix((w, (sp.row, sp.col)), shape=(n, n)).tocsr() + diags(cnt + 1e-6)
    base = (Wb @ cL) / np.asarray(Wb.sum(1)).ravel()
    # the local white level for the fur next to the marks: the base of the white fur well inside, 5 mm average
    w = np.exp(-sp.data ** 2 / (2 * 0.005 ** 2)) * cint[sp.col] * facing
    Ws = coo_matrix((w, (sp.row, sp.col)), shape=(n, n)).tocsr() + diags(cint)
    wsum = np.asarray(Ws.sum(1)).ravel()
    Wc = np.where(wsum > 0.5, (Ws @ base) / np.maximum(wsum, 1e-12), base)
    del sp, w, Wb, Ws, facing
    # the base at each texel: the cells within 5 mm, weighted by distance (1.8 mm) and by likeness of lightness (4)
    Bup, sup = np.zeros(len(wi)), np.zeros(len(wi))
    for s in range(0, len(wi), 100000):
        t = wi[s:s + 100000]
        d, j = tc.query(p[t], k=48, distance_upper_bound=0.005, workers=-1)
        ok = np.isfinite(d)
        jj = np.where(ok, j, 0)
        ww = (np.exp(-np.where(ok, d, 0) ** 2 / (2 * 0.0018 ** 2)) * np.exp(-(q[t][:, None] - cL[jj]) ** 2 / (2 * 4.0 ** 2))
              * cnt[jj] * ok * ((cn[jj] * nr[t][:, None]).sum(-1) >= COS))
        sup[s:s + 100000] = ww.sum(1)
        Bup[s:s + 100000] = (ww * base[jj]).sum(1) / np.maximum(ww.sum(1), 1e-12)
    # one smooth white over all the white fur: a 55 mm wide average of the fur well inside (extremes cut), pulled 40%
    # towards the place's median; read at each texel from the cells round it
    don = cint > 0
    M = np.median(lb[interior & (dr < A_OUT)], 0)
    lo, hi = np.percentile(cL[don], 10), np.percentile(cL[don], 90)
    _, cinv = cells_of(cc[don], 0.006)
    m = cinv.max() + 1
    kc, kcnt = cell_mean(cinv, m, cc[don], cint[don]), np.bincount(cinv, weights=cint[don], minlength=m)
    kL, kab = cell_mean(cinv, m, np.clip(cL[don], lo, hi), cint[don]), cell_mean(cinv, m, cab[don], cint[don])
    G = np.zeros((n, 3))
    for s in range(0, n, 2000):
        dd = np.linalg.norm(cc[s:s + 2000, None] - kc[None], axis=2)
        ww = np.exp(-dd ** 2 / (2 * 0.055 ** 2)) * kcnt[None]
        G[s:s + 2000, 0] = (ww @ kL) / ww.sum(1)
        G[s:s + 2000, 1:] = (ww @ kab) / ww.sum(1, keepdims=True)
    Rc = np.c_[M[0] + 0.60 * (G[:, 0] - M[0]), M[1:] + 0.30 * (G[:, 1:] - M[1:])]
    R, _ = read_field((cc, Rc, 0.0015), p[wi])
    detail = 2.0 * np.tanh(0.85 * (L[wi] - Bup) / 2.0) * good[wi] * (sup > 1e-9)
    # fur next to the marks (within 8 mm of the grey support): moved in proportion to how white it is. f runs from 0
    # at the support's own lightness to 1 at the local white level; only the white end moves, the edge keeps its shape
    Wloc = read_field((cc, Wc[:, None], 0.0015), p[wi])[0][:, 0]
    _, ls_field = local_median(L, p, nr, 0.002, field=True)
    Ls = read_field(ls_field, p[wi])[0][:, 0]
    fr = (Ls - GB) / np.maximum(Wloc - GB, 6.0)
    f = np.clip(fr, 0, 1)
    g = np.maximum(sstep(0.005, 0.008, dg[wi]), sstep(0.85, 1.0, fr))
    cand_L = (1 - g) * (L[wi] + f * (R[:, 0] - Wloc)) + g * (R[:, 0] + detail)
    cand_ab = lb[wi, 1:] + ((1 - g) * f + g)[:, None] * (R[:, 1:] - lb[wi, 1:])
    alpha = white * a_reg
    new = lb.copy()
    new[wi] = lb[wi] + alpha[wi, None] * (np.c_[cand_L, cand_ab] - lb[wi])
    # numbers: the first run's fixed pairs; then new pairs over the duller white now treated, over the fading edge,
    # and over the fur next to the marks
    newL = lab[:, 0].copy()
    newL[reg] = new[:, 0]
    gfull = np.ones(len(reg))
    gfull[wi] = g
    full = (alpha >= 0.99) & (gfull >= 0.99)
    dull = full & (Lm4 < 60)
    edge = white & (a_reg > 0.05) & (a_reg < 0.95) & (dg > 0.008)
    beside = white & (a_reg >= 0.99) & (dg < 0.008)
    inplace = dr < A_OUT
    rep["A"] = {"texels_in_place": int(inplace.sum()), "lightness_split": thr, "white_L": W,
                "grey_support": int((grey & inplace).sum()), "white": int((white & inplace).sum()),
                "full_strength": int(full.sum()), "beside_the_marks": int(beside.sum()),
                "changed": int((np.abs(new - lb).max(1) > 0).sum()), "cells": int(n),
                "white_median_Lab": [float(v) for v in M], "cut_at": [float(lo), float(hi)],
                "base_L_10_50_90": [pc(base, 10), pc(base, 50), pc(base, 90)],
                "smooth_white_L_10_50_90": [pc(R[:, 0], 10), pc(R[:, 0], 50), pc(R[:, 0], 90)],
                "local_white_beside_marks_10_50_90": [pc(Wloc[beside[wi]], 10), pc(Wloc[beside[wi]], 50), pc(Wloc[beside[wi]], 90)],
                "share_beside_marks_fully_white": float((fr[beside[wi]] >= 1).mean()),
                "texels_without_a_base": int((sup <= 1e-9).sum()),
                "mean_change_dull_white": float((new[dull, 0] - L[dull]).mean()) if dull.any() else None,
                "mean_change_bright_white": float((new[full & (Lm4 >= 64), 0] - L[full & (Lm4 >= 64)]).mean()),
                "fixed_pairs_of_the_first_run": step_stats(lab[:, 0], newL, pr_old),
                "pairs_in_the_duller_white": step_stats(L, new[:, 0], pairs_between(p, dull, full, 0.003, 0.006, 20000, 2)),
                "pairs_on_the_fading_edge": step_stats(L, new[:, 0], pairs_between(p, edge, edge, 0.003, 0.006, 20000, 3)),
                "pairs_beside_the_marks": step_stats(L, new[:, 0], pairs_between(p, beside, beside, 0.003, 0.006, 20000, 4)),
                "grey_support_largest_change": float(np.abs(new[grey] - lb[grey]).max()) if grey.any() else 0.0}
    ch = np.abs(new - lb).max(1) > 0
    return reg[ch], new[ch], np.maximum(alpha[ch], 0.15)


def repair_rim(pos_b, hidden, th, hlab, Q, field, rep):
    """place H: the head piece's lower rim under the chin, where a few mm of the fleck sit on the head piece's own
    texture. Dark head texels within 6 mm of the shown throat and below the mouth take the throat's filled colour.
    -> head texel indices changed, their new Lab, the blend weight"""
    d0 = np.linalg.norm(th - C_C, axis=1)
    reg = np.where(d0 < C_OUT)[0]
    p, lb = th[reg], hlab[reg]
    low = p[:, 1] > -0.095  # below the mouth: only there may dark texels be picked; the fade round them is free
    shown_b = ~hidden & (np.linalg.norm(pos_b - C_C, axis=1) < C_OUT + 0.01)
    near = cKDTree(pos_b[shown_b]).query(p, distance_upper_bound=0.02, workers=-1)[0]
    F = Q - local_median(lb[:, 0], p, p, 0.002, gate=False)
    rim = (near < 0.006) & low
    U0 = grow(p, rim & (F > 14), rim & (F > 6))
    dU = dist_to(p, U0, 0.02)
    fill, reached = read_field(field, p)
    w = (1 - sstep(0.002, 0.005, dU)) * (1 - sstep(C_CORE, C_OUT, d0[reg])) * reached
    new = lb + w[:, None] * (fill - lb)
    rep["H"] = {"head_texels_in_place": int(len(reg)), "within_6mm_of_the_throat": int(rim.sum()), "dark_there": int(U0.sum()),
                "changed": int((w > 0).sum()), "dark_median_L_before": float(np.median(lb[U0, 0])) if U0.any() else None,
                "dark_median_L_after": float(np.median(new[U0, 0])) if U0.any() else None, "throat_white_L": Q}
    ch = w > 0
    return reg[ch], new[ch], w[ch]


def save(rgb, rc, path):
    img = np.zeros((SIZE, SIZE, 3), np.float32)
    have = np.zeros((SIZE, SIZE), bool)
    img[rc[:, 0], rc[:, 1]] = rgb
    have[rc[:, 0], rc[:, 1]] = True
    _, (ir, ic) = distance_transform_edt(~have, return_indices=True)  # the gutter: the nearest painted texel's colour
    img = img[ir, ic]
    Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8)).save(path, quality=97, subsampling=0)


def main():
    tex, out = sys.argv[1:3]
    head_tex = sys.argv[3] if len(sys.argv) > 3 else None
    os.makedirs(out, exist_ok=True)
    tag = os.environ.get("TAG", "")
    places = [s for s in os.environ.get("PLACES", "A,B,B2,C,H").split(",") if s]
    t = np.load(tex)
    pos, nrm, rc, hidden = t["tb0"].astype(float), t["n0"].astype(float), t["trc"], t["hidden"]
    rgb0 = t["body_rgb"].astype(np.float64)
    N = len(pos)
    rel, shadow = np.zeros(N), np.zeros(N)
    rel[~hidden], shadow[~hidden] = t["rel"], t["shadow"]
    lab = srgb2lab(rgb0)
    print("body texels %d (%d under the head piece); places %s" % (N, hidden.sum(), places), flush=True)
    print("body box %s to %s; lightness 5 25 50 75 95: %s" % (np.round(pos.min(0), 3), np.round(pos.max(0), 3),
          " ".join("%.0f" % v for v in np.percentile(lab[~hidden, 0], (5, 25, 50, 75, 95)))), flush=True)
    rep = {"places": places}
    new_lab, moved, place_of = lab.copy(), np.zeros(N), np.zeros(N, int)
    if "A" in places:
        idx, nl, w = repair_flank(pos, nrm, lab, rel, hidden, rep)
        new_lab[idx], moved[idx], place_of[idx] = nl, w, 1
        print("A", json.dumps(rep["A"]), flush=True)
    fields = {}
    for k, name, c, core, outer, side, fade, gate, filled_too in (
            (2, "B", B_C, B_CORE, B_OUT, pos[:, 0] < 0.0, 1 - sstep(-0.025, -0.005, pos[:, 0]), True, True),
            (4, "B2", B2_C, B_CORE, B_OUT, pos[:, 0] > -0.005, sstep(-0.005, 0.009, pos[:, 0]), True, True),
            (3, "C", C_C, C_CORE, C_OUT, np.ones(N, bool), np.ones(N), False, False)):
        if name in places:
            idx, nl, w, Q, field = repair_dark(name, c, core, outer, pos, nrm, lab, rel, shadow, hidden, side, fade, gate, filled_too, rep)
            new_lab[idx], moved[idx], place_of[idx] = nl, w, k
            fields[name] = (Q, field)
            print(name, json.dumps(rep[name]), flush=True)
    ch = moved > 0
    rgb1 = rgb0.copy()
    rgb1[ch] = lab2srgb(new_lab[ch])
    # check F4: nothing else moved (before encoding)
    dA, dB, dC, dB2 = (np.linalg.norm(pos - c, axis=1) for c in (A_C, B_C, C_C, B2_C))
    outside = ~((dA < A_OUT) | (dB < B_OUT) | (dC < C_OUT) | (dB2 < B_OUT))
    diff = np.abs(rgb1 - rgb0).max(1)
    rep["F4"] = {"texels_changed": int(ch.sum()), "share_of_body_texels_changed": float(ch.mean()),
                 "largest_difference_outside_the_three_places": float(diff[outside].max()),
                 "largest_difference_where_not_marked_changed": float(diff[~ch].max()),
                 "changed_by_place": {n_: int((place_of == k_).sum()) for k_, n_ in ((1, "A"), (2, "B"), (3, "C"), (4, "B2"))},
                 "largest_lightness_change": float(np.abs(new_lab[:, 0] - lab[:, 0]).max()),
                 "out_of_range_after": float(((rgb1 <= 0) | (rgb1 >= 1)).any(1)[ch].mean()) if ch.any() else 0.0}
    save(rgb1, rc, os.path.join(out, "a2s_cat_tex_c7clean%s.jpg" % tag))
    save(rgb0, rc, os.path.join(out, "a2s_cat_tex_c7same%s.jpg" % tag))
    col = np.array([[0.12, 0.12, 0.12], [1.0, 0.75, 0.1], [0.2, 0.8, 1.0], [1.0, 0.3, 0.8], [0.3, 1.0, 0.5]])[place_of] * np.maximum(moved, 0.15)[:, None]
    save(col, rc, os.path.join(out, "clean_changed%s.jpg" % tag))
    if "H" in places and "C" in fields and head_tex:
        th, hrc = t["th0"].astype(float), t["hrc"]
        himg = np.asarray(Image.open(head_tex).convert("RGB"), dtype=np.float64) / 255.0
        hrgb0 = himg[hrc[:, 0], hrc[:, 1]]
        idx, nl, w = repair_rim(pos, hidden, th, srgb2lab(hrgb0), fields["C"][0], fields["C"][1], rep)
        hrgb1 = hrgb0.copy()
        hrgb1[idx] = lab2srgb(nl)
        dh = np.abs(hrgb1 - hrgb0).max(1)
        unch = np.ones(len(th), bool)
        unch[idx] = False
        rep["H"]["largest_difference_where_not_marked_changed"] = float(dh[unch].max())
        rep["H"]["head_box"] = [[float(v) for v in th.min(0)], [float(v) for v in th.max(0)]]
        print("H", json.dumps(rep["H"]), flush=True)
        if len(idx):
            save(hrgb1, hrc, os.path.join(out, "a2s_graft_tex_c7clean%s.jpg" % tag))
    if os.environ.get("DUMP") == "1":  # the repaired colours before any picture file, for a later step (c7_even.py)
        d = {"body_rgb": rgb1, "moved": moved.astype(np.float32), "place_of": place_of.astype(np.uint8)}
        if "H" in places and "C" in fields and head_tex:
            d["head_rgb"] = hrgb1
        np.savez_compressed(os.path.join(out, "clean_texels%s.npz" % tag), **d)
    json.dump(rep, open(os.path.join(out, "clean%s.json" % tag), "w"), indent=1)
    print("F4", json.dumps(rep["F4"]), flush=True)


if __name__ == "__main__":
    main()
