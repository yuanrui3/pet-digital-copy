"""Creator 7's cat's coat on the page cat's body (PROTOCOL_CAT.md, "Creator 7's cat, walking on the page cat's body").
CPU only. Private: nothing made here goes on the page.

The page cat (a2s_cat: the body, and a2s_graft: the head piece the page puts on it) is bent onto one standing pose of
another cat's copy (run_cat_c7coat.sbatch's output), and every texel of its two textures takes that copy's coat at the
closest point. home_coat.py did this for the same cat; here the two cats differ, so:
  - landmarks are given, not searched: LM (json) holds named points on the copy, read off c7_shapes.py's pictures in
    the page cat's rest frame; the page cat's own come from its mesh (paws, nose, tail tip, ear tips) unless LM gives
    them too ("page" entries);
  - the head is first moved as one piece (scale, turn, shift from the head landmarks: nose and ear tips, plus any
    landmark whose name starts with "head "), blended out over the neck, and only then bent: the copy's head is lowered,
    the page cat's looks ahead;
  - copy vertices inside any "avoid" ball of LM (centre, radius) take no part: nothing is pulled onto them and texels
    whose closest point lies there count as unseen;
  - unreliable texels (unseen by the copy's frames, far from its surface, on an avoided part) take a smooth fill from
    the reliable fur around them (home_coat.voxel_fill). There is no darkness test: this cat's coat has dark marks on
    white, which that test would erase. DARK=1 puts it back. Unreliable too (a fix inside round 1, 2026-12-18): a texel
    whose closest point on the copy faces another way than the texel does (a crease: the closest surface is another
    body part's);
  - body texels the head piece covers (the tucked old head, the neck under its rim) are left out of the fill and the
    counts.

usage: python c7_coat.py PAGE_DIR COPY_DIR FIT_NPZ OUT
  PAGE_DIR: a2s_cat.bin/.json and a2s_graft.bin/.json; COPY_DIR: viewer/, uv.npz, photo/; FIT_NPZ: c7_shapes.py's
  fit_RAW.npz (the copy's posed frame in the page cat's rest frame)
env: TEX (the copy's coat, default photo/cat_tex_photo_detail.jpg), COVER (default photo/photo_cover.jpg), LM (json),
  ALIGN (landmark names, comma-separated: the copy is first laid on the page cat by these: one scale, a turn about
  the vertical and a shift, its named paws on the page cat's floor; ALIGN_MODE=free allows any turn),
  NEAR, FAR (metres: closest point this far -> painted in full / not at all; default 0.008, 0.02), BEND_SMOOTH (rounds,
  default 10), LM_ONLY=1 (draw the landmarks on both cats and stop), VIEWS (turn views to render, default 8; 0: none),
  WHITE_FRONT=0 (leave dark texels on the lower front legs and the chest between them as they are),
  SEEN_FROM, SEEN_FULL (photo_cover value, how head-on the best frame saw a texel: unseen below / seen above; default
  0.02, 0.10), FACE_FROM, FACE_FULL (default 0, 0.35), TAG
Writes OUT/a2s_cat_tex_c7.jpg, a2s_graft_tex_c7.jpg, c7_coat.json, weights_*.jpg, turn_*.jpg (the rest pose, new coat),
landmarks.jpg.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates, uniform_filter
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c7_shapes import load_copy  # noqa: E402
from home_coat import DARK_FROM, DARK_FULL, VOX, closest_on_mesh, lightness, load_page, render, voxel_fill  # noqa: E402
from home2_coat import fill_and_save, rasterise, sample  # noqa: E402
from home2_retarget import landmarks  # noqa: E402
from home2_stand import weld  # noqa: E402
from home2_transfer import edges_of, umeyama  # noqa: E402

SIZE = 2048
HEAD_BACK, HEAD_BELOW, HEAD_BLEND = 0.10, 0.07, 0.06  # the head: this far behind / below the nose, blended out over
RIM_BLEND = 0.04  # the head piece follows the body's bend at its open edge and its own move this far in
WHITE_UP, WHITE_BACK = 0.10, 0.09  # the white front part: within this height of the front paws, no further back than this


def sm(x):
    return x * x * (3 - 2 * x)


def ear_tips(Pw):
    """the page cat's ear tips: the highest point of the head on each side (y down, z towards the tail)"""
    back = Pw[:, 2] - Pw[:, 2].min()
    out = {}
    for name, side in (("ear -x", Pw[:, 0] < -0.012), ("ear +x", Pw[:, 0] > 0.012)):
        v = np.where(side & (back < HEAD_BACK + 0.02))[0]
        out[name] = Pw[v[np.argsort(Pw[v, 1])[:8]]].mean(0)
    return out


def bend(Q0, faces, T, tree_t, lams, lq, lt, lm_w=20.0, lm_r=0.025):
    """home2_retarget.nonrigid with the landmarks given: Q0 (the page cat, welded) is bent smoothly onto the copy's
    points T; vertices within lm_r of a landmark of lq are pinned onto the same-named landmark of lt"""
    e = edges_of(faces)
    n = len(Q0)
    Lw = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    L = diags(np.asarray(Lw.sum(1)).ravel()) - Lw
    wd = np.ones(n)
    pin = np.full(n, -1)
    names = [k for k in lq if k in lt]
    for k, name in enumerate(names):
        near = np.linalg.norm(Q0 - lq[name], axis=1) < lm_r
        wd[near], pin[near] = lm_w, k
        print("  landmark %-14s page %s -> copy %s (%d vertices pinned, %.0f mm apart)" % (
            name, np.round(lq[name], 3), np.round(lt[name], 3), near.sum(),
            1000 * np.linalg.norm(lq[name] - lt[name])), flush=True)
    shift = np.array([lt[name] - lq[name] for name in names])
    X = Q0.copy()
    for lam in lams:
        solve = factorized((diags(wd) + lam * L).tocsc())
        for _ in range(8):
            _, fi = tree_t.query(X)
            tgt, cnt = T[fi].copy(), np.ones(n)
            _, ri = cKDTree(X).query(T)
            np.add.at(tgt, ri, T)
            np.add.at(cnt, ri, 1)
            tgt /= cnt[:, None]
            tgt[pin >= 0] = Q0[pin >= 0] + shift[pin[pin >= 0]]
            X = Q0 + np.stack([solve(wd * (tgt[:, k] - Q0[:, k])) for k in range(3)], 1)
        print("  bend, smoothness %g: mean distance to the copy %.1f mm" % (lam, 1000 * tree_t.query(X)[0].mean()), flush=True)
    return X


def outward(X, Fx):
    """face normals (unnormalised: twice the area), pointing out of the mesh"""
    n = np.cross(X[Fx[:, 1]] - X[Fx[:, 0]], X[Fx[:, 2]] - X[Fx[:, 0]])
    return n if (n * (X[Fx].mean(1) - X.mean(0))).sum() > 0 else -n


def vertex_normals(X, Fx, ids):
    """unit normals per vertex; ids: the welded vertex each one belongs to (so uv seams do not split them)"""
    fn = outward(X, Fx)
    acc = np.zeros((int(ids.max()) + 1, 3))
    for k in range(3):
        np.add.at(acc, ids[Fx[:, k]], fn)
    vn = acc[ids]
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def turned(X, deg):
    """the cat turned about the vertical, so render(..., 'front') sees it from deg round (0 = from the front)"""
    a = np.radians(deg)
    return X @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]).T


def dots(img, X, pts, view_fn, size, colour):
    """draw landmark dots on a render made by render(view_fn(X), ..., 'front', size)"""
    V = view_fn(X)
    lo, hi = V[:, :2].min(0), V[:, :2].max(0)
    sc = (size - 20) / (hi - lo).max()
    d = ImageDraw.Draw(img)
    for name, p in pts.items():
        q = view_fn(np.asarray(p)[None])[0]
        x, y = (q[:2] - lo) * sc + 10
        d.ellipse([x - 5, y - 5, x + 5, y + 5], outline=colour, width=2)
        d.text((x + 7, y - 6), name, fill=colour)
    return img


def main():
    page_dir, copy_dir, fit_npz, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    tag = os.environ.get("TAG", "")
    near_m, far_m = float(os.environ.get("NEAR", 0.008)), float(os.environ.get("FAR", 0.02))
    lmj = json.load(open(os.environ["LM"])) if os.environ.get("LM") else {}

    # ---- the page cat: body (as shown: the neck fitted to the head piece, the old head tucked in) and head piece
    am, A = load_page(page_dir, "a2s_cat")
    gm, G = load_page(page_dir, "a2s_graft")
    P = A["pos"].reshape(-1, 3).astype(np.float64)
    F = A["faces"].reshape(-1, 3).astype(np.int64)
    UV = A["uv"].reshape(-1, 2).astype(np.float64)
    Poff = P.copy()
    Poff[G["body_idx"].astype(np.int64)] += G["body_off"].reshape(-1, 3)
    Hp = G["pos"].reshape(-1, 3).astype(np.float64)
    Hf = G["faces"].reshape(-1, 3).astype(np.int64)
    Huv = G["uv"].reshape(-1, 2).astype(np.float64)

    # ---- the copy: its coat, and its posed frame in the page cat's rest frame
    cm, Qc, Fc, UVc, frames = load_copy(copy_dir)
    Xc = np.load(fit_npz)["X"].astype(np.float64)
    assert len(Xc) == len(Qc)
    tex = np.asarray(Image.open(os.path.join(copy_dir, os.environ.get("TEX", "photo/cat_tex_photo_detail.jpg"))).convert("RGB"), dtype=np.float32) / 255.0
    cover = np.asarray(Image.open(os.path.join(copy_dir, os.environ.get("COVER", "photo/photo_cover.jpg"))).convert("L"), dtype=np.float32)[..., None] / 255.0
    # ---- landmarks
    wid, Pw, _ = weld(P, F)
    Fw = wid[F]
    keep = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])
    lq = landmarks(Pw, Fw[keep])
    lq.update(ear_tips(Pw))
    lq.update({k: np.array(v) for k, v in lmj.get("page", {}).items()})
    lt = {k: np.array(v) for k, v in lmj.get("copy", {}).items()}
    names = [k for k in lq if k in lt]
    avoid = [np.array(c, float) for c in lmj.get("avoid", [])]
    # the copy laid on the page cat by its body landmarks (scale, turn, shift), before anything is bent
    al = [k for k in os.environ.get("ALIGN", "").split(",") if k]
    if al:
        src, dst = np.array([lt[k] for k in al]), np.array([lq[k] for k in al])
        if os.environ.get("ALIGN_MODE", "level") == "level":
            # a turn about the vertical only, one scale, a shift; the paws named in ALIGN end on the page cat's floor.
            # (A free turn pitched this cat nose-down again: its back is arched and its tail level, the page cat's not.)
            a2, b2 = src[:, [0, 2]] - src[:, [0, 2]].mean(0), dst[:, [0, 2]] - dst[:, [0, 2]].mean(0)
            U, S2, Vt = np.linalg.svd(b2.T @ a2)
            d = np.sign(np.linalg.det(U @ Vt))
            R2 = U @ np.diag([1.0, d]) @ Vt
            s_a = float((S2 * [1.0, d]).sum() / (a2 ** 2).sum())
            R_a = np.array([[R2[0, 0], 0, R2[0, 1]], [0, 1, 0], [R2[1, 0], 0, R2[1, 1]]])
            t_a = dst.mean(0) - s_a * R_a @ src.mean(0)
            paws = [i for i, k in enumerate(al) if k.startswith("paw")]
            if paws:
                t_a[1] = dst[paws, 1].mean() - s_a * src[paws, 1].mean()
        else:
            s_a, R_a, t_a = umeyama(src, dst)
        lay = lambda X: s_a * X @ R_a.T + t_a  # noqa: E731
        res = [1000 * np.linalg.norm(lay(lt[k]) - lq[k]) for k in al]
        print("copy laid on the page cat by %d landmarks: scale %.3f, turn %.1f deg; they then sit %.0f mm apart (median), %.0f (worst: %s)" % (
            len(al), s_a, np.degrees(np.arccos(np.clip((np.trace(R_a) - 1) / 2, -1, 1))), np.median(res), max(res), al[int(np.argmax(res))]), flush=True)
        Xc = lay(Xc)
        lt = {k: lay(v) for k, v in lt.items()}
        avoid = [np.r_[lay(c[:3]), s_a * c[3]] for c in avoid]
    widc, Xcw, _ = weld(Xc, Fc)
    avoid_v = np.zeros(len(Xc), bool)
    for c in avoid:
        avoid_v |= np.linalg.norm(Xc - c[:3], axis=1) < c[3]
    ok_w = np.ones(len(Xcw), bool)
    ok_w[widc[avoid_v]] = False
    print("page cat: body %d vertices, head piece %d; copy: %d vertices (%d avoided)" % (len(P), len(Hp), len(Xc), avoid_v.sum()), flush=True)
    print("landmarks on both: %s" % ", ".join(names), flush=True)
    for k in lq:
        print("  page %-14s %s%s" % (k, np.round(lq[k], 3), "" if k in lt else "   (no partner on the copy)"), flush=True)

    if os.environ.get("LM_ONLY") == "1" or not names:
        tex_home = np.asarray(Image.open(os.path.join(page_dir, am["texture"])).convert("RGB"), dtype=np.float32) / 255.0
        rows = []
        for deg in (90, 270, 0):
            vf = lambda X, d=deg: turned(X, d)  # noqa: E731
            a = Image.fromarray((render(vf(P), F, UV, tex_home, "front", size=640) * 255).clip(0, 255).astype(np.uint8))
            b = Image.fromarray((render(vf(Xc), Fc, UVc, tex, "front", size=640) * 255).clip(0, 255).astype(np.uint8))
            rows.append(np.concatenate([np.asarray(dots(a, P, lq, vf, 640, (255, 60, 60))),
                                        np.asarray(dots(b, Xc, lt, vf, 640, (60, 255, 255)))], 1))
        Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(out, "landmarks%s.jpg" % tag), quality=88)
        print("landmarks drawn; stopping (LM_ONLY or no shared landmarks)", flush=True)
        return

    # ---- the head moved as one piece first (the copy's head is lowered), blended out over the neck
    head_names = [k for k in names if k in ("nose", "ear -x", "ear +x") or k.startswith("head ")]
    Q0 = Pw.copy()
    nose = lq["nose"]  # the body mesh's front-most point: only used to say which part of the body is head
    # The head the page shows is the head piece, and it does not sit where the body mesh's own (hidden) head does: its
    # ear tips are 3 to 5 cm from that head's, and the body mesh's "nose" is its front-most point, a forehead. LM
    # "head piece" gives the shown head's own landmarks (c7_face.py where: nose from its texture, ear tips from its
    # shape); with them the head is moved by the shown head, and the body's hidden head landmarks pin nothing.
    lqh = {k: np.array(v) for k, v in lmj.get("head piece", {}).items() if k in head_names}
    if len(head_names) >= 3:
        s_h, R_h, t_h = umeyama(np.array([lqh.get(k, lq[k]) for k in head_names]), np.array([lt[k] for k in head_names]))
        move = lambda X: s_h * X @ R_h.T + t_h  # noqa: E731

        def head_w(X):
            back, below = X[:, 2] - Pw[:, 2].min(), X[:, 1] - nose[1]
            return sm(np.clip((HEAD_BACK + HEAD_BLEND - back) / HEAD_BLEND, 0, 1)) * sm(np.clip((HEAD_BELOW + HEAD_BLEND - below) / HEAD_BLEND, 0, 1))
        w = head_w(Pw)
        Q0 = Pw + w[:, None] * (move(Pw) - Pw)
        turn = float(np.degrees(np.arccos(np.clip((np.trace(R_h) - 1) / 2, -1, 1))))
        res = np.linalg.norm(move(np.array([lqh.get(k, lq[k]) for k in head_names])) - np.array([lt[k] for k in head_names]), axis=1)
        print("head moved as one piece (by %s): scale %.2f, turn %.0f deg; landmarks then %.0f mm apart (worst); %d vertices fully head" % (
            "the head piece's landmarks" if lqh else "the body mesh's", s_h, turn, 1000 * res.max(), (w > 0.99).sum()), flush=True)
        lq0 = {k: (lq[k] + head_w(lq[k][None])[0] * (move(lq[k][None])[0] - lq[k])) for k in lq if not (lqh and k in head_names)}
    else:
        head_w = lambda X: np.zeros(len(X))  # noqa: E731
        move = lambda X: X  # noqa: E731
        lq0 = dict(lq)
        print("fewer than 3 head landmarks: the head is not moved as a piece", flush=True)

    # ---- bend the page cat (welded) onto the copy's pose
    T = Xcw[ok_w]
    Xb_w = bend(Q0, Fw[keep], T, cKDTree(T), [30.0, 10.0, 3.0], lq0, lt)
    n_it = int(os.environ.get("BEND_SMOOTH", "10"))
    if n_it > 0:
        ew = edges_of(Fw[keep])
        Adj = coo_matrix((np.ones(2 * len(ew)), (np.r_[ew[:, 0], ew[:, 1]], np.r_[ew[:, 1], ew[:, 0]])), shape=(len(Pw),) * 2).tocsr()
        Mavg = diags(1 / np.maximum(np.asarray(Adj.sum(1)).ravel(), 1)) @ Adj
        Dw = Xb_w - Q0
        for _ in range(n_it):
            Dw = 0.5 * Dw + 0.5 * (Mavg @ Dw)
        Xb_w = Q0 + Dw
    Dw = Xb_w - Pw  # the whole move, rest -> on the copy
    d_fit = cKDTree(Xcw).query(Xb_w)[0]
    print("bent page cat to the copy: median %.1f mm, p90 %.1f mm" % (1000 * np.median(d_fit), 1000 * np.percentile(d_fit, 90)), flush=True)

    # the same move for points off the welded body mesh (the head piece, body vertices the graft moved)
    tree_w = cKDTree(Pw)

    def moved(X):
        d, i = tree_w.query(X, k=8)
        wgt = 1.0 / (d ** 2 + 1e-8)
        return X + (wgt[..., None] * Dw[i]).sum(1) / wgt.sum(1, keepdims=True)
    Pb = moved(Poff)
    same = np.linalg.norm(Poff - P, axis=1) < 1e-9
    Pb[same] = P[same] + Dw[wid[same]]
    Hb = moved(Hp)
    hid_h, Hw, _ = weld(Hp, Hf)
    if lqh and len(head_names) >= 3:
        # the head piece itself: moved as one piece by its own landmarks, blended into the body's bend towards its
        # open edge (RIM_BLEND from it), so the neck stays continuous with the body
        Fhw = np.sort(hid_h[Hf][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
        ue, cnt_e = np.unique(Fhw[Fhw[:, 0] != Fhw[:, 1]], axis=0, return_counts=True)
        rim_v = np.unique(ue[cnt_e == 1])
        d_rim = cKDTree(Hw[rim_v]).query(Hp)[0]
        wr = sm(np.clip(d_rim / RIM_BLEND, 0, 1))[:, None]
        Hb = wr * move(Hp) + (1 - wr) * Hb
        print("head piece: %d edge vertices; %.0f%% of its vertices moved fully as one piece" % (len(rim_v), 100 * (wr > 0.99).mean()), flush=True)

    # ---- texels: where each sits at rest (as shown) and bent onto the copy
    tb0, trc = rasterise(Poff, F, UV, SIZE)
    tbB, trc2 = rasterise(Pb, F, UV, SIZE)
    th0, hrc = rasterise(Hp, Hf, Huv, SIZE)
    thB, hrc2 = rasterise(Hb, Hf, Huv, SIZE)
    assert np.array_equal(trc, trc2) and np.array_equal(hrc, hrc2)
    nb = len(tb0)
    # body texels the head piece covers: beneath its surface (closest point inside the piece, not on its edge)
    hn = np.cross(Hp[Hf[:, 1]] - Hp[Hf[:, 0]], Hp[Hf[:, 2]] - Hp[Hf[:, 0]])
    hn /= np.maximum(np.linalg.norm(hn, axis=1, keepdims=True), 1e-12)
    if (hn * (Hp[Hf].mean(1) - Hp.mean(0))).sum() < 0:
        hn = -hn
    cand = np.where(cKDTree(Hp).query(tb0)[0] < 0.08)[0]
    fi_h, bc_h, dist_h = closest_on_mesh(tb0[cand], Hp, Hf)
    cp = (bc_h[:, :, None] * Hp[Hf[fi_h]]).sum(1)
    off = tb0[cand] - cp
    along = (off * hn[fi_h]).sum(1)
    hidden = np.zeros(nb, bool)
    hidden[cand] = (along < -0.0005) & (np.abs(along) > 0.8 * np.linalg.norm(off, axis=1))
    print("texels: body %d (%.1f%% under the head piece), head %d" % (nb, 100 * hidden.mean(), len(th0)), flush=True)

    pos0 = np.concatenate([tb0[~hidden], th0])
    posB = np.concatenate([tbB[~hidden], thB])
    fi, bc, dist = closest_on_mesh(posB, Xc, Fc)
    uvq = (bc[:, :, None] * UVc[Fc[fi]]).sum(1)
    photo = sample(tex, uvq)
    s0, s1 = float(os.environ.get("SEEN_FROM", 0.02)), float(os.environ.get("SEEN_FULL", 0.10))
    seen = np.clip((sample(cover, uvq)[:, 0] - s0) / (s1 - s0), 0, 1)
    seen[avoid_v[Fc[fi]].any(1)] = 0
    near = np.clip((far_m - dist) / (far_m - near_m), 0, 1)
    # the closest point must face roughly the way the texel does. In a crease (a leg against the belly, the lowered head
    # against the chest and front legs) the closest surface can be another body part's, facing the other way: its
    # colour is not this texel's. FACE_FROM / FACE_FULL: cosine between the two normals, unreliable below / full above.
    nB, _ = rasterise(vertex_normals(Pb, F, wid), F, UV, SIZE)
    nH, _ = rasterise(vertex_normals(Hb, Hf, hid_h), Hf, Huv, SIZE)
    ntex = np.concatenate([nB[~hidden], nH])
    ntex /= np.maximum(np.linalg.norm(ntex, axis=1, keepdims=True), 1e-12)
    fnc = outward(Xc, Fc)
    fnc /= np.maximum(np.linalg.norm(fnc, axis=1, keepdims=True), 1e-12)
    agree = (ntex * fnc[fi]).sum(1)
    f0, f1 = float(os.environ.get("FACE_FROM", 0.0)), float(os.environ.get("FACE_FULL", 0.35))
    facing = np.clip((agree - f0) / (f1 - f0), 0, 1)
    print("closest point faces another way (cosine below %.2f): %.1f%% of texels" % (f0, 100 * (agree < f0).mean()), flush=True)
    seen_all, seen = seen, seen * facing
    # the seen weight faded inward over about 2 cm of surface (home_coat's fourth try), so unseen colours never leak in
    lo3 = pos0.min(0) - 2 * VOX
    ijk = np.floor((pos0 - lo3) / VOX).astype(int)
    shape = tuple(ijk.max(0) + 3)
    acc, cnt = np.zeros(shape), np.zeros(shape)
    np.add.at(acc, tuple(ijk.T), seen)
    np.add.at(cnt, tuple(ijk.T), 1)
    acc, cnt = uniform_filter(acc, 3), uniform_filter(cnt, 3)
    grid = np.where(cnt > 1e-9, acc / np.maximum(cnt, 1e-9), 0)
    ramp = np.clip(2 * map_coordinates(grid, ((pos0 - lo3) / VOX - 0.5).T, order=1, mode="nearest") - 1, 0, 1)
    rel = seen * sm(ramp) * near
    dark = np.zeros(len(pos0))
    if os.environ.get("DARK") == "1":
        Lp = lightness(photo)
        accL, cntL = np.zeros(shape), np.zeros(shape)
        np.add.at(accL, tuple(ijk.T), rel * Lp)
        np.add.at(cntL, tuple(ijk.T), rel)
        accL, cntL = uniform_filter(accL, 5), uniform_filter(cntL, 5)
        loc = map_coordinates(np.where(cntL > 1e-9, accL / np.maximum(cntL, 1e-9), 0), ((pos0 - lo3) / VOX - 0.5).T, order=1, mode="nearest")
        dark = np.clip((loc - Lp - DARK_FROM) / (DARK_FULL - DARK_FROM), 0, 1)
        dark[pos0[:, 2] - Pw[:, 2].min() < 0.03] = 0
        rel = rel * (1 - dark)
    shadow = np.zeros(len(pos0))
    if os.environ.get("WHITE_FRONT", "1") == "1":
        # the front legs below the body line and the chest between them are white on this cat (markings list, real
        # frames). Dark texels there come from the copy's own coat: the lowered head's shadow and the head's cap painted
        # onto the legs behind it. In that part only: a texel much darker than the part's white fur is unreliable.
        Lp = lightness(photo)
        part_w = (pos0[:, 1] > lq["paw -x front"][1] - WHITE_UP) & (pos0[:, 2] < lq["paw -x front"][2] + WHITE_BACK)
        ok_w = part_w & (rel > 0.5)
        if ok_w.sum() > 1000:
            L_white = float(np.percentile(Lp[ok_w], 75))
            shadow[part_w] = np.clip((L_white - Lp[part_w] - 12.0) / 10.0, 0, 1)
            print("white front part: %d texels, white fur at L %.1f, %.1f%% of them too dark and filled" % (
                part_w.sum(), L_white, 100 * (shadow[part_w] > 0.5).mean()), flush=True)
            rel = rel * (1 - shadow)
    fill = voxel_fill(photo, pos0, rel)
    rgb = rel[:, None] * photo + (1 - rel[:, None]) * fill

    nvb = int((~hidden).sum())
    # body texels under the head piece: the colour of the shown surface next to them (the body pokes through along
    # the piece's cut edge here and there; one median colour showed there as a dashed line on the white neck)
    body_rgb = np.zeros((nb, 3))
    body_rgb[~hidden] = rgb[:nvb]
    _, nn = cKDTree(pos0).query(tb0[hidden], k=8)
    body_rgb[hidden] = rgb[nn].mean(1)
    fill_and_save(body_rgb, trc, SIZE, os.path.join(out, "a2s_cat_tex_c7%s.jpg" % tag))
    fill_and_save(rgb[nvb:], hrc, SIZE, os.path.join(out, "a2s_graft_tex_c7%s.jpg" % tag))
    wb = np.zeros((nb, 3))
    wb[~hidden] = np.stack([near[:nvb], seen[:nvb], rel[:nvb]], 1)
    fill_and_save(wb, trc, SIZE, os.path.join(out, "weights_body%s.jpg" % tag))
    fill_and_save(np.stack([near[nvb:], seen[nvb:], rel[nvb:]], 1), hrc, SIZE, os.path.join(out, "weights_head%s.jpg" % tag))
    np.savez(os.path.join(out, "bent%s.npz" % tag), Pb=Pb, Hb=Hb, Poff=Poff)
    if os.environ.get("DUMP") == "1":
        # the working values per texel, before any picture file is written: for c7_clean.py (local repairs need the
        # colours as painted, what was filled and why, and which body texels the head piece covers)
        n0, _ = rasterise(vertex_normals(Poff, F, wid), F, UV, SIZE)
        n0 /= np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-12)
        np.savez_compressed(os.path.join(out, "texels%s.npz" % tag), tb0=tb0.astype(np.float32), n0=n0.astype(np.float32),
                            trc=trc.astype(np.int32), hidden=hidden, body_rgb=body_rgb.astype(np.float32),
                            photo=photo[:nvb].astype(np.float32), rel=rel[:nvb].astype(np.float32),
                            seen=seen_all[:nvb].astype(np.float32), facing=facing[:nvb].astype(np.float32),
                            near=near[:nvb].astype(np.float32), shadow=shadow[:nvb].astype(np.float32),
                            th0=th0.astype(np.float32), hrc=hrc.astype(np.int32), head_rgb=rgb[nvb:].astype(np.float32),
                            lm_page=json.dumps({k: [float(x) for x in v] for k, v in lq.items()}))

    part = lambda m: {"painted_rel_over_half": float((rel[m] >= 0.5).mean()), "unseen": float((seen_all[m] < 0.01).mean()),  # noqa: E731
                      "faces_another_way": float((facing[m] < 0.01).mean()),
                      "too_far": float((near[m] < 0.01).mean()), "closest_mm_median": 1000 * float(np.median(dist[m]))}
    is_head = np.arange(len(pos0)) >= nvb
    info = {"raw_fit": os.path.basename(fit_npz), "tex": os.environ.get("TEX", "photo/cat_tex_photo_detail.jpg"),
            "landmarks": names, "near_far_m": [near_m, far_m], "seen_from_full": [s0, s1], "face_from_full": [f0, f1], "texels_body_shown": nvb, "texels_head": int(len(th0)),
            "texels_body_under_head": int(hidden.sum()), "all": part(np.ones(len(pos0), bool)), "body": part(~is_head),
            "head": part(is_head), "bend_fit_mm_median": 1000 * float(np.median(d_fit)),
            "bend_fit_mm_p90": 1000 * float(np.percentile(d_fit, 90)), "dark_test": os.environ.get("DARK") == "1",
            "white_front_filled_share_of_all": float((shadow > 0.5).mean()),
            "lightness_L_mean": float(lightness(rgb).mean())}
    json.dump(info, open(os.path.join(out, "c7_coat%s.json" % tag), "w"), indent=1)
    print(json.dumps(info, indent=1), flush=True)

    # ---- the rest pose in its new coat: body and head piece as one mesh with the two textures side by side
    tb = np.asarray(Image.open(os.path.join(out, "a2s_cat_tex_c7%s.jpg" % tag)).convert("RGB"), dtype=np.float32) / 255.0
    thd = np.asarray(Image.open(os.path.join(out, "a2s_graft_tex_c7%s.jpg" % tag)).convert("RGB"), dtype=np.float32) / 255.0
    both = np.concatenate([tb, thd], 1)
    Xall = np.concatenate([Poff, Hp])
    Fall = np.concatenate([F, Hf + len(Poff)])
    UVall = np.concatenate([UV * [0.5, 1.0], Huv * [0.5, 1.0] + [0.5, 0.0]])
    np.savez(os.path.join(out, "page_cat_whole.npz"), X=Xall, F=Fall, UV=UVall, n_body=len(Poff))
    if os.environ.get("VIEWS") == "0":
        return
    nv = int(os.environ.get("VIEWS", "8"))
    tiles = [render(turned(Xall, 360.0 * k / nv), Fall, UVall, both, "front", size=440) for k in range(nv)]
    tiles.append(render(Xall, Fall, UVall, both, "top", size=440))
    cols = (len(tiles) + 1) // 2
    while len(tiles) < 2 * cols:
        tiles.append(np.full_like(tiles[0], 0.12))
    sheet = np.concatenate([np.concatenate(tiles[:cols], 1), np.concatenate(tiles[cols:], 1)], 0)
    Image.fromarray((sheet * 255).clip(0, 255).astype(np.uint8)).save(os.path.join(out, "turn%s.jpg" % tag), quality=90)
    print("renders done", flush=True)


if __name__ == "__main__":
    main()
