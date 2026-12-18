"""The face of another cat painted from one real frame onto the page cat's head piece (PROTOCOL_CAT.md, "Creator 7's
cat, walking on the page cat's body", round 2's change of method). CPU only. Private.

The coat transfer (c7_coat.py) takes the head's colours from the copy, whose face is soft and, on this cat, lowered
and blank. Here one sharp real frame that shows the face is laid on the head piece by landmarks:
  - a camera for the frame is fitted to the landmarks (a pinhole with a phone's focal length: where it stands and how
    it is turned), then a smooth 2D warp (thin-plate) takes up what is left, so each landmark of the frame lands on
    the same landmark of the head;
  - every head texel that faces that camera, is not hidden behind another part of the head and falls inside the
    "paint" outline drawn on the frame takes the frame's colour, faded out where the surface turns away;
  - the frame's colours are scaled per channel so its fur matches the transferred coat's where the two overlap.
Everything else on the head keeps the transferred coat.

usage: python c7_face.py where PAGE_DIR 'NAME:COL,ROW' ...      (3D points of texture pixels of the page's own head
                                                                 texture, 2048 px, and the head's ear tips)
       python c7_face.py PAGE_DIR HEAD_TEX_IN FRAME LM_JSON OUT_DIR
  LM_JSON: {"frame": {name: [x, y]}, "head": {name: [x, y, z]}, "paint": [[x, y], ...], "feather": px,
            "weights": {name: w}, "warp_skip": [names], "camera": {"az_from_face_deg": [lo, hi], "elev_deg": [lo, hi]}}
            (weights: how much a mark steers the camera; warp_skip: marks the warp does not pin; camera: the range of
            directions the camera is looked for in, measured from where the head piece faces)
env: FACE_FROM, FACE_FULL (cosine to the camera: not painted below / in full above; default 0.15, 0.55), TAG
Writes OUT_DIR/a2s_graft_tex_c7face.jpg, face_weight.jpg, face_fit.jpg (the head's landmarks drawn on the frame),
face.json.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.interpolate import RBFInterpolator
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c7_coat import vertex_normals  # noqa: E402
from home_coat import lightness, load_page  # noqa: E402
from home2_coat import fill_and_save, rasterise, sample  # noqa: E402
from home2_stand import weld  # noqa: E402

SIZE = 2048


def head_piece(page_dir):
    gm, G = load_page(page_dir, "a2s_graft")
    Hp = G["pos"].reshape(-1, 3).astype(np.float64)
    Hf = G["faces"].reshape(-1, 3).astype(np.int64)
    Huv = G["uv"].reshape(-1, 2).astype(np.float64)
    return Hp, Hf, Huv


def ear_tips(Hp):
    out = {}
    for name, side in (("ear -x", Hp[:, 0] < -0.012), ("ear +x", Hp[:, 0] > 0.012)):
        v = np.where(side)[0]
        out[name] = Hp[v[np.argsort(Hp[v, 1])[:8]]].mean(0)
    return out


def where(page_dir, picks):
    Hp, Hf, Huv = head_piece(page_dir)
    th0, hrc = rasterise(Hp, Hf, Huv, SIZE)
    tree = cKDTree(hrc[:, ::-1].astype(float))  # (col, row)
    out = {}
    for a in picks:
        name, cr = a.split(":")
        c, r = [float(v) for v in cr.split(",")]
        d, i = tree.query([c, r], k=9)
        out[name] = np.round(th0[i[d <= d[0] + 1.5]].mean(0), 4).tolist()
        print("%-10s texture (%g, %g) -> %s (nearest texel %.1f px away)" % (name, c, r, out[name], d[0]), flush=True)
    for k, v in ear_tips(Hp).items():
        out[k] = np.round(v, 4).tolist()
        print("%-10s from the shape -> %s" % (k, out[k]), flush=True)
    print(json.dumps(out), flush=True)


def camera(p, mid, c_unused=None):
    """p = (az, el, roll, dist, rx, ry): the camera stands dist from the head's middle, az to the cat's left of straight
    ahead and el above level (the page frame: y down, nose at the least z, +x the cat's left), is rolled by roll and
    panned/tilted by (ry, rx) so that the head need not sit at the middle of the frame. Returns R, t: cam = R X + t."""
    az, el, roll, dist, rx, ry = p
    dirv = np.array([np.sin(az) * np.cos(el), -np.sin(el), -np.cos(az) * np.cos(el)])
    pos = mid + dist * dirv
    fwd = -dirv
    right = np.cross([0.0, 1.0, 0.0], fwd)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R0 = np.stack([right, down, fwd])
    R = (Rotation.from_euler("z", roll) * Rotation.from_euler("y", ry) * Rotation.from_euler("x", rx)).as_matrix() @ R0
    return R, -R @ pos


def fit_camera(X, x2, wt, f, c, mid, az_range, el_range):
    """a pinhole camera (focal length f px, centre c: both given) fitted to the marks INSIDE a range of directions.
    Why a range: five marks on a head of another cat's proportions do not fix the direction. Left free, the fit
    explained this cat's taller ears by standing 50 degrees round to the side (eyes foreshortened), and half the face
    then counted as turned away. The range is read off the frame (both eyes and both ears show; the nose sits a little
    nearer the cat's right eye) and written in the landmark file; the ears count for little in the fit."""
    wt = np.sqrt(wt)
    lo = np.r_[az_range[0], el_range[0], np.radians(-60), 0.12, -0.7, -0.7]
    hi = np.r_[az_range[1], el_range[1], np.radians(60), 2.50, 0.7, 0.7]
    u = (x2.mean(0) - c) / f

    def res(p):
        R, t = camera(p, mid)
        P = X @ R.T + t
        return ((f * P[:, :2] / np.maximum(P[:, 2:3], 1e-3) + c - x2) * wt[:, None]).ravel()
    best = None
    for az in np.linspace(az_range[0], az_range[1], 3):
        for el in np.linspace(el_range[0], el_range[1], 3):
            for roll in np.radians([-20.0, 0.0, 20.0]):
                for dist in (0.25, 0.7):
                    p0 = np.clip(np.r_[az, el, roll, dist, -np.arctan(u[1]), np.arctan(u[0])], lo + 1e-6, hi - 1e-6)
                    r = least_squares(res, p0, bounds=(lo, hi), x_scale=np.r_[0.2, 0.2, 0.2, 0.05, 0.1, 0.1])
                    if best is None or r.cost < best.cost - 1e-9:
                        best = r
    R, t = camera(best.x, mid)
    return R, t, float(np.sqrt(2 * best.cost / max(wt.sum(), 1e-9))), best.x


def main():
    if sys.argv[1] == "where":
        return where(sys.argv[2], sys.argv[3:])
    page_dir, tex_in, frame_path, lm_path, out = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    tag = os.environ.get("TAG", "")
    lm = json.load(open(lm_path))
    names = [k for k in lm["frame"] if k in lm["head"]]
    X = np.array([lm["head"][k] for k in names], float)
    x2 = np.array([lm["frame"][k] for k in names], float)
    frame = np.asarray(Image.open(frame_path).convert("RGB"), dtype=np.float32) / 255.0
    Hh, Ww = frame.shape[:2]

    Hp, Hf, Huv = head_piece(page_dir)
    th0, hrc = rasterise(Hp, Hf, Huv, SIZE)
    hid, _, _ = weld(Hp, Hf)
    nrm, _ = rasterise(vertex_normals(Hp, Hf, hid), Hf, Huv, SIZE)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    coat_img = np.asarray(Image.open(tex_in).convert("RGB"), dtype=np.float32) / 255.0
    coat = coat_img[hrc[:, 0], hrc[:, 1]]

    wts = np.array([float(lm.get("weights", {}).get(k, 1.0)) for k in names])  # how much each mark steers the camera
    f_px = float(os.environ.get("F_PX", lm.get("focal_px", 0.76 * Ww)))  # a phone's main camera: about 0.76 of the width
    c0 = np.array([Ww / 2.0, Hh / 2.0])
    # where the head piece faces: square to its eye line, level
    eye = np.array(lm["head"]["eye +x"]) - np.array(lm["head"]["eye -x"])
    face_az = float(np.arctan2(eye[2], eye[0]))  # 0 = straight ahead; positive = turned to the cat's left
    cr = lm.get("camera", {})
    az_rel = np.radians(cr.get("az_from_face_deg", [-40, 40]))
    el_rng = np.radians(cr.get("elev_deg", [-20, 60]))
    R, t, rms, cam_p = fit_camera(X, x2, wts, f_px, c0, Hp.mean(0), face_az + az_rel, el_rng)
    print("the head piece faces %.0f degrees to the cat's left; camera looked for %.0f to %.0f degrees beyond that, %.0f to %.0f above level" % (
        np.degrees(face_az), *np.degrees(az_rel), *np.degrees(el_rng)), flush=True)
    cam = lambda P: P @ R.T + t  # noqa: E731
    proj = lambda P: f_px * cam(P)[:, :2] / np.maximum(cam(P)[:, 2:3], 1e-3) + c0  # noqa: E731
    pos_c = -R.T @ t  # the camera, in the page cat's frame
    to_cam = pos_c - Hp.mean(0)
    dist_c = float(np.linalg.norm(to_cam))
    elev = float(np.degrees(np.arcsin(np.clip(-to_cam[1] / dist_c, -1, 1))))
    az = float(np.degrees(np.arctan2(to_cam[0], -to_cam[2])))
    s = f_px / float(cam(Hp.mean(0)[None])[0, 2])  # px per metre at the head's middle
    p_lm = proj(X)
    left = x2 - p_lm
    print("camera: %.0f mm from the head's middle, %.0f degrees above level, %.0f degrees towards the cat's left; %.0f px per metre there" % (
        1000 * dist_c, elev, az, s), flush=True)
    print("landmarks off by %.1f px rms (%.1f mm) before the warp; worst %s %.1f px" % (
        rms, 1000 * rms / s, names[int(np.argmax(np.linalg.norm(left, axis=1)))], np.linalg.norm(left, axis=1).max()), flush=True)
    for k, a, b in zip(names, p_lm, x2):
        print("  %-10s head -> frame (%.0f, %.0f), marked (%.0f, %.0f)" % (k, a[0], a[1], b[0], b[1]), flush=True)
    sure = np.array([k not in lm.get("warp_skip", []) for k in names])
    warp = RBFInterpolator(p_lm[sure], left[sure], kernel="thin_plate_spline", smoothing=float(os.environ.get("WARP_SMOOTH", 0)))
    q = proj(th0)
    dq = warp(q)
    cap = 2.0 * max(np.linalg.norm(left[sure], axis=1).max(), 1.0)
    n_dq = np.linalg.norm(dq, axis=1, keepdims=True)
    dq *= np.minimum(1.0, cap / np.maximum(n_dq, 1e-9))
    q = q + dq

    # hidden behind another part of the head (an ear over the forehead): a depth buffer from the texels themselves
    tc = cam(th0)
    depth = np.linalg.norm(tc, axis=1)
    cell = max(3.0, s * 0.0015)
    ij = np.floor(q / cell).astype(np.int64)
    key = ij[:, 0] * 100003 + ij[:, 1]
    order = np.argsort(key, kind="stable")
    uk, start = np.unique(key[order], return_index=True)
    zmin = np.minimum.reduceat(depth[order], start)
    front = np.empty(len(q))
    front[order] = np.repeat(zmin, np.diff(np.r_[start, len(q)]))
    visible = depth <= front + 0.008

    cosv = -((nrm @ R.T) * (tc / depth[:, None])).sum(1)
    f0, f1 = float(os.environ.get("FACE_FROM", 0.15)), float(os.environ.get("FACE_FULL", 0.55))
    facing = np.clip((cosv - f0) / (f1 - f0), 0, 1)
    facing = facing * facing * (3 - 2 * facing)
    mask_img = Image.new("L", (Ww // 4, Hh // 4), 0)
    ImageDraw.Draw(mask_img).polygon([(x / 4, y / 4) for x, y in lm["paint"]], fill=255)
    mask_img = mask_img.filter(ImageFilter.GaussianBlur(float(lm.get("feather", 40)) / 4))
    mask = np.asarray(mask_img, dtype=np.float32)[..., None] / 255.0
    inside = (q[:, 0] >= 0) & (q[:, 0] < Ww - 1) & (q[:, 1] >= 0) & (q[:, 1] < Hh - 1)
    uv = np.c_[q[:, 0] / Ww, 1 - q[:, 1] / Hh]
    m = sample(mask, uv)[:, 0] * inside
    w = facing * visible * np.clip((m - 0.5) / 0.5, 0, 1)
    col = sample(frame, uv)

    # the frame's fur brought to the transferred coat's level, per channel, on the lighter half of the overlap
    # (texels that are light in BOTH: a dark cap on one side of the pair and white fur on the other says nothing)
    ov = w > 0.7
    Lf, Lc = lightness(col), lightness(coat)
    lite = ov & (Lf >= np.median(Lf[ov])) & (Lc >= np.median(Lc[ov])) if ov.any() else ov
    gain = np.ones(3)
    if lite.sum() > 500:
        gain = np.clip(np.median(coat[lite], 0) / np.maximum(np.median(col[lite], 0), 1e-3), 0.6, 1.4)
    if os.environ.get("GAIN"):
        gain = np.array([float(v) for v in os.environ["GAIN"].split(",")])
    rgb = (1 - w[:, None]) * coat + w[:, None] * np.clip(col * gain, 0, 1)
    fill_and_save(rgb, hrc, SIZE, os.path.join(out, "a2s_graft_tex_c7face%s.jpg" % tag))
    fill_and_save(np.stack([w, facing, visible.astype(float)], 1), hrc, SIZE, os.path.join(out, "face_weight%s.jpg" % tag))

    small = Image.open(frame_path).convert("RGB")
    d = ImageDraw.Draw(small)
    d.line([tuple(p) for p in lm["paint"]] + [tuple(lm["paint"][0])], fill=(255, 255, 0), width=5)
    for k, a, b in zip(names, p_lm, x2):
        d.ellipse([b[0] - 14, b[1] - 14, b[0] + 14, b[1] + 14], outline=(0, 255, 255), width=5)
        d.line([a[0] - 16, a[1], a[0] + 16, a[1]], fill=(255, 60, 60), width=5)
        d.line([a[0], a[1] - 16, a[0], a[1] + 16], fill=(255, 60, 60), width=5)
    small.resize((Ww // 3, Hh // 3)).save(os.path.join(out, "face_fit%s.jpg" % tag), quality=88)
    info = {"frame": os.path.basename(frame_path), "landmarks": names, "focal_px": f_px, "px_per_metre_at_head": s,
            "fit_rms_px": rms, "fit_rms_mm": 1000 * rms / s, "camera_mm_from_head": 1000 * dist_c,
            "camera_above_level_deg": elev, "camera_towards_left_deg": az, "head_faces_left_deg": float(np.degrees(face_az)),
            "camera_range": {"az_from_face_deg": np.degrees(az_rel).tolist(), "elev_deg": np.degrees(el_rng).tolist()},
            "camera_roll_deg": float(np.degrees(cam_p[2])), "gain": gain.tolist(),
            "head_texels": int(len(th0)), "painted_from_frame_over_half": float((w > 0.5).mean()),
            "painted_from_frame_any": float((w > 0.02).mean())}
    json.dump(info, open(os.path.join(out, "face%s.json" % tag), "w"), indent=1)
    print(json.dumps(info, indent=1), flush=True)


if __name__ == "__main__":
    main()
