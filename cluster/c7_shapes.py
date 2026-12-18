"""Creator 7's cat on the page cat's body, a look before the transfer (PROTOCOL_CAT.md, "Creator 7's cat, walking on
the page cat's body"): the copy's posed frames fitted rigidly to the page cat's rest pose, drawn with the copy's own
coat, so one standing pose can be chosen and its landmarks read off. CPU only. Private.

usage: python c7_shapes.py PAGE_DIR COPY_DIR OUT RAW[,RAW...] [TEX]
  PAGE_DIR: a2s_cat.bin/.json; COPY_DIR: run_cat_c7coat.sbatch's output (viewer/, uv.npz, photo/)
  RAW: raw frame ids to draw ("all" lists every exported frame's fit and stops); TEX: a texture in the copy's UV
  layout (default viewer/cat_tex_fixed.jpg); env FRONT=1 or -1 (which end of the copy's long axis is the head), TAG
       python c7_shapes.py pick FIT_NPZ NAME:VIEW:COL:ROW ...   (a point of a view's 520 px tile -> its place in 3D)
Writes OUT/shape_RAW.jpg (side, other side, top, front, from below) and shapes.json; also OUT/fit_RAW.npz with the
copy's fitted vertices.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from home_coat import load_page, render  # noqa: E402
from home2_retarget import paw_tips  # noqa: E402
from home2_stand import weld  # noqa: E402
from home2_transfer import edges_of, icp, read_blobs  # noqa: E402


def load_copy(copy_dir):
    cm = json.load(open(os.path.join(copy_dir, "viewer", "viewer_meta.json")))
    C = read_blobs(os.path.join(copy_dir, "viewer", "viewer_data.bin"), cm)
    z = np.load(os.path.join(copy_dir, "uv.npz"))
    Qc, Fc, UVc = z["pos"].astype(np.float64), z["faces"].astype(np.int64), z["uv"].astype(np.float64)
    nfr = cm["frames"]
    lo, hi = np.array(cm["lo"]), np.array(cm["hi"])
    frames = lo + C["pos"].reshape(nfr, -1, 3).astype(np.float64) / 65535.0 * (hi - lo)
    assert frames.shape[1] == len(Qc), "posed frames and UV mesh differ"
    return cm, Qc, Fc, UVc, frames


def below(X):
    """seen from under the cat: x across, z along, nearer = lower (y down)"""
    return np.stack([X[:, 0], -X[:, 2], -X[:, 1]], 1)


VIEWS = ("side", "other_side", "top", "front", "below")
TILE = 520


def project(X, view, size=TILE):
    """where render() draws each vertex in a view's tile: column, row, depth (smaller = nearer)"""
    if view == "below":
        X, view = below(X), "front"
    if view == "other_side":
        X, view = X * np.array([-1.0, 1.0, -1.0]), "side"
    axes = {"front": (0, 1, 2, 1), "side": (2, 1, 0, -1), "top": (0, 2, 1, 1)}[view]
    V = np.stack([X[:, axes[0]], X[:, axes[1]], axes[3] * X[:, axes[2]]], 1)
    lo, hi = V[:, :2].min(0), V[:, :2].max(0)
    sc = (size - 20) / (hi - lo).max()
    return np.c_[(V[:, :2] - lo) * sc + 10, V[:, 2]]


def draw(X, F, UV, tex, view):
    img = render(below(X), F, UV, tex, "front", size=TILE) if view == "below" else render(X, F, UV, tex, view, size=TILE)
    im = Image.fromarray((img * 255).clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for g in range(100, TILE, 100):  # a faint grid, so points can be read off the picture
        d.line([(g, 0), (g, TILE)], fill=(70, 70, 70))
        d.line([(0, g), (TILE, g)], fill=(70, 70, 70))
        d.text((g + 2, 2), str(g), fill=(200, 200, 90))
        d.text((2, g + 2), str(g), fill=(200, 200, 90))
    d.text((6, TILE - 14), view, fill=(255, 255, 255))
    return np.asarray(im)


def pick(fit_npz, specs):
    """VIEW:col:row -> the nearest-to-the-eye vertex drawn within 6 px of that point of the view's tile"""
    X = np.load(fit_npz)["X"]
    out = {}
    for spec in specs:
        name, view, cx, cy = spec.split(":")
        S = project(X, view)
        d = np.hypot(S[:, 0] - float(cx), S[:, 1] - float(cy))
        v = np.where(d < 6)[0]
        if len(v) == 0:
            print("%s: nothing drawn within 6 px of %s %s,%s" % (name, view, cx, cy))
            continue
        front = v[S[v, 2] < S[v, 2].min() + 0.01]  # within 1 cm of the nearest
        p = X[front[np.argsort(d[front])[:5]]].mean(0)
        out[name] = [round(float(c), 4) for c in p]
        print("%s: %s (%d vertices near, from %s %s,%s)" % (name, out[name], len(v), view, cx, cy))
    print(json.dumps(out))


def upright_fit(X, P, down, front, tree_p):
    """the copy's pose in the page cat's rest frame (y down, z towards the tail): the copy's own down (the cameras'
    mean image-down, viewer_meta's "down") goes to +y and its long level axis to z, with FRONT=1 or -1 saying which end
    is the head; then scale, turn and shift are refined by closest points (icp). rigid_fit's four principal-axis
    starts could not tell this cat upright from upside down."""
    down = down / np.linalg.norm(down)
    c = X - X.mean(0)
    flat = c - np.outer(c @ down, down)
    a = np.linalg.eigh(np.cov(flat.T))[1][:, -1]  # the long level axis
    zc = -front * a                               # towards the tail
    zc -= (zc @ down) * down
    zc /= np.linalg.norm(zc)
    R0 = np.stack([np.cross(down, zc), down, zc])  # rows: the copy's directions that become x, y, z
    s0 = np.sqrt(((P - P.mean(0)) ** 2).sum(1).mean() / (c ** 2).sum(1).mean())
    t0 = P.mean(0) - s0 * R0 @ X.mean(0)
    if os.environ.get("REFINE", "1") == "0":  # the closest-point refinement pitched this cat nose-down (its head is
        # lowered, the page cat's is not): keep the upright start; only the size and place are matched
        Xa = s0 * X @ R0.T
        lo_p, hi_p = P.min(0), P.max(0)
        s0 *= (hi_p[1] - lo_p[1]) / (Xa[:, 1].max() - Xa[:, 1].min()) if os.environ.get("SIZE_BY") == "height" else 1.0
        Xa = s0 * X @ R0.T
        t0 = np.array([0.0, hi_p[1] - Xa[:, 1].max(), (lo_p[2] + hi_p[2]) / 2 - (Xa[:, 2].min() + Xa[:, 2].max()) / 2])
        t0[0] = -np.median(Xa[:, 0])
        return s0, R0, t0, float(tree_p.query((s0 * X @ R0.T + t0)[::6])[0].mean())
    s, R, t, fd = icp(X[::6], P[::3], s0, R0, t0, tree_p)[:4]
    drift = float(np.degrees(np.arccos(np.clip((np.trace(R @ R0.T) - 1) / 2, -1, 1))))
    assert drift < 60, "the closest-point refinement turned the cat by %.0f degrees: not trusted" % drift
    return s, R, t, fd


def page(page_dir, out):
    """the page cat itself, drawn the same way, so the same points can be read off it"""
    from home2_retarget import landmarks
    am, A = load_page(page_dir, "a2s_cat")
    P, F, UV = A["pos"].astype(np.float64), A["faces"].astype(np.int64), A["uv"].astype(np.float64)
    tex = np.asarray(Image.open(os.path.join(page_dir, am["texture"])).convert("RGB"), dtype=np.float32) / 255.0
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "fit_page.npz"), X=P)
    Image.fromarray(np.concatenate([draw(P, F, UV, tex, v) for v in VIEWS], 1)).save(os.path.join(out, "shape_page.jpg"), quality=90)
    wid, Pw, _ = weld(P, F)
    Fw = wid[F]
    keep = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])
    lm = landmarks(Pw, Fw[keep])
    print(json.dumps({k: [round(float(c), 4) for c in v] for k, v in lm.items()}))
    for k, v in lm.items():
        print("  page %-14s %s  tiles: %s" % (k, np.round(v, 3), "; ".join(
            "%s %d,%d" % (vw, *project(np.vstack([P, v]), vw)[-1, :2]) for vw in VIEWS)))


def main():
    if sys.argv[1] == "pick":
        return pick(sys.argv[2], sys.argv[3:])
    if sys.argv[1] == "page":
        return page(sys.argv[2], sys.argv[3])
    page_dir, copy_dir, out, raws = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    tex_path = sys.argv[5] if len(sys.argv) > 5 else os.path.join(copy_dir, "viewer", "cat_tex_fixed.jpg")
    am, A = load_page(page_dir, "a2s_cat")
    P = A["pos"].astype(np.float64)
    cm, Qc, Fc, UVc, frames = load_copy(copy_dir)
    raw_of = cm["raw_frames"]
    used = set(cm["used_raw_ids"])
    print("page cat: %d vertices, extent %s m; copy: %d vertices, %d posed frames (raw %d..%d), %d used frames" % (
        len(P), np.round(P.max(0) - P.min(0), 3), len(Qc), len(raw_of), raw_of[0], raw_of[-1], len(used)), flush=True)
    widc, _, _ = weld(Qc, Fc)
    firstc = np.zeros(widc.max() + 1, np.int64)
    firstc[widc] = np.arange(len(widc))
    ec = edges_of(widc[Fc])
    tree = cKDTree(P[::3])
    front = float(os.environ.get("FRONT", "1"))
    tagf = os.environ.get("TAG", "")
    rows = []
    want = None if raws == "all" else [int(r) for r in raws.split(",")]
    for k, raw in enumerate(raw_of):
        if want is not None and raw not in want:
            continue
        s, R, t, fd = upright_fit(frames[k], P, np.array(cm["down"]), front, tree)
        Xa = s * frames[k] @ R.T + t
        tips = paw_tips(Xa[firstc], ec)
        rows.append({"raw": raw, "used": raw in used, "scale": float(s), "fit_mm": 1000 * float(fd),
                     "four_paws": tips is not None,
                     "extent_m": [round(float(v), 3) for v in (Xa.max(0) - Xa.min(0))],
                     "lowest_minus_page_lowest_mm": 1000 * float(Xa[:, 1].max() - P[:, 1].max())})
        print("raw %4d%s scale %.3f fit %.1f mm, four paws %s, extent %s, lowest point %.0f mm below the page cat's paws" % (
            raw, " " if raw in used else "*", s, 1000 * fd, "yes" if tips is not None else "no", rows[-1]["extent_m"],
            rows[-1]["lowest_minus_page_lowest_mm"]), flush=True)
        if want is None:
            continue
        np.savez(os.path.join(out, "fit_%d%s.npz" % (raw, tagf)), X=Xa, s=s, R=R, t=t)
        if tips is not None:
            from home2_retarget import landmarks
            lm = landmarks(Xa[firstc], widc[Fc])
            print(json.dumps({k: [round(float(c), 4) for c in v] for k, v in lm.items()}))
            for kk, v in lm.items():
                print("  copy %-14s %s  tiles: %s" % (kk, np.round(v, 3), "; ".join(
                    "%s %d,%d" % (vw, *project(np.vstack([Xa, v]), vw)[-1, :2]) for vw in VIEWS)))
        tex = np.asarray(Image.open(tex_path).convert("RGB"), dtype=np.float32) / 255.0
        Image.fromarray(np.concatenate([draw(Xa, Fc, UVc, tex, v) for v in VIEWS], 1)).save(
            os.path.join(out, "shape_%d%s.jpg" % (raw, tagf)), quality=90)
    json.dump(rows, open(os.path.join(out, "shapes.json"), "w"), indent=1)
    if want is None:
        best = sorted(rows, key=lambda r: r["fit_mm"])[:12]
        print("best fits: " + ", ".join("%d (%.1f mm)" % (r["raw"], r["fit_mm"]) for r in best))


if __name__ == "__main__":
    main()
