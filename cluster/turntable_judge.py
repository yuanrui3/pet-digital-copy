"""Turntable judge (work/pets/PROTOCOL_CAT.md, "Turntable judge"): check V3 by eye ("four separate legs, nothing torn
or fused, tail present") made automatic, from a copy's turntable video alone. CPU is enough.

Per frame (48 frames, black background):
  outline      pixels brighter than BRIGHT in any channel, holes filled
  loose piece  the outline's second-largest connected piece is at least LOOSE of the largest
  keypoints    SuperAnimal-Quadruped (sa_pose.py) on a square crop round the outline, MARGIN times its box, 256 px;
               a keypoint is seen at score CUT or more and only if it lies on the outline (SLACK px)
  legs         at least 3 of the 4 paws seen, their x spread at least LEG_SPREAD of the outline's width
  tail         tail end seen, at least TAIL_LEN of the outline's longer side from the tail base (wherever the model
               puts the tail base)
  face         nose and one eye seen (reported only: the written V3 rule does not name the face)
Verdict: pass only if legs in at least NEED_LEGS of the frames, tail in at least NEED_TAIL, and loose pieces in
fewer than MAX_LOOSE frames.

usage: python -I turntable_judge.py MODEL_PTH OUT_DIR NAME=VIDEO [NAME=VIDEO ...]
Writes OUT_DIR/results.json and OUT_DIR/NAME_keypoints.jpg (16 frames with the keypoints drawn: paws red, tail
blue, face green; filled when seen, hollow when not)."""
import json
import os
import sys

import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sa_pose import MARGIN, NAMES, SIZE, build, predict  # noqa: E402

BRIGHT, LOOSE, CUT, SLACK = 12, 0.02, 0.6, 3
LEG_SPREAD, TAIL_LEN = 0.25, 0.15
NEED_LEGS, NEED_TAIL, MAX_LOOSE = 0.20, 0.25, 4
PAWS = [NAMES.index(n) for n in ("front_left_paw", "front_right_paw", "back_left_paw", "back_right_paw")]
NOSE, EYES = NAMES.index("nose"), [NAMES.index("right_eye"), NAMES.index("left_eye")]
TB, TE = NAMES.index("tail_base"), NAMES.index("tail_end")


def outline(img):
    m = ndimage.binary_fill_holes(img.max(-1) > BRIGHT)
    lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    sizes = np.sort(np.bincount(lab.ravel())[1:])[::-1] if n else np.zeros(0)
    loose = n >= 2 and sizes[1] >= LOOSE * sizes[0]
    return m, bool(loose), (float(sizes[1] / sizes[0]) if n >= 2 else 0.0)


def crop(img, m):
    ys, xs = np.nonzero(m)
    cx, cy = (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2
    s = max(xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min()) * MARGIN
    x0, y0 = cx - s / 2, cy - s / 2
    im = Image.fromarray(img).transform((SIZE, SIZE), Image.EXTENT, (x0, y0, x0 + s, y0 + s), resample=Image.BILINEAR)
    return np.asarray(im, dtype=np.float32), (x0, y0, s)


def judge(net, W, b, video):
    frames = iio.imread(video)
    rows, crops, boxes, masks = [], [], [], []
    for img in frames:
        m, loose, ratio = outline(img)
        if not m.any():
            rows.append(dict(empty=True, loose=False, ratio=0.0))
            continue
        c, bx = crop(img, m)
        crops.append(c)
        boxes.append(bx)
        masks.append(m)
        rows.append(dict(empty=False, loose=loose, ratio=round(ratio, 4)))
    kp = predict(net, W, b, crops, "cpu") if crops else np.zeros((0, len(NAMES), 3))
    j = 0
    for r in rows:
        if r["empty"]:
            r.update(legs=False, tail=False, face=False, kp=None)
            continue
        x0, y0, s = boxes[j]
        m = masks[j]
        md = ndimage.binary_dilation(m, iterations=SLACK)
        p = kp[j].copy()
        p[:, 0] = x0 + p[:, 0] * s / SIZE
        p[:, 1] = y0 + p[:, 1] * s / SIZE
        xi, yi = np.round(p[:, 0]).astype(int), np.round(p[:, 1]).astype(int)
        inside = (xi >= 0) & (xi < m.shape[1]) & (yi >= 0) & (yi < m.shape[0])
        on = np.zeros(len(p), bool)
        on[inside] = md[yi[inside], xi[inside]]
        seen = (p[:, 2] >= CUT) & on
        ys, xs = np.nonzero(m)
        width, longer = xs.max() + 1 - xs.min(), max(xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min())
        paws = [k for k in PAWS if seen[k]]
        legs = len(paws) >= 3 and np.ptp(p[paws, 0]) >= LEG_SPREAD * width
        tail = bool(seen[TE]) and np.hypot(*(p[TE, :2] - p[TB, :2])) >= TAIL_LEN * longer
        face = bool(seen[NOSE]) and bool(seen[EYES].any())
        r.update(legs=bool(legs), tail=bool(tail), face=face, paws_seen=len(paws), kp=p.round(2).tolist(),
                 seen=seen.tolist(), box=[float(v) for v in boxes[j]])
        j += 1
    n = len(rows)
    share = {k: sum(r[k] for r in rows) / n for k in ("legs", "tail", "face")}
    nloose = sum(r["loose"] for r in rows)
    verdict = share["legs"] >= NEED_LEGS and share["tail"] >= NEED_TAIL and nloose < MAX_LOOSE
    return frames, rows, dict(frames=n, legs=round(share["legs"], 3), tail=round(share["tail"], 3),
                              face=round(share["face"], 3), loose_frames=nloose,
                              largest_loose=max(r["ratio"] for r in rows), verdict="pass" if verdict else "fail")


def sheet(frames, rows, path):
    tiles = []
    for i in range(0, len(frames), 3)[:16]:
        r = rows[i]
        im = Image.fromarray(frames[i])
        if r["kp"] is not None:
            x0, y0, s = r["box"]
            im = im.crop((int(x0), int(y0), int(x0 + s), int(y0 + s)))
            d = ImageDraw.Draw(im)
            rad = max(2, int(s / 60))
            for k, col in [(k, (255, 40, 40)) for k in PAWS] + [(TB, (80, 120, 255)), (TE, (80, 120, 255))] + \
                          [(NOSE, (40, 220, 40))] + [(k, (40, 220, 40)) for k in EYES]:
                x, y = r["kp"][k][0] - x0, r["kp"][k][1] - y0
                box = (x - rad, y - rad, x + rad, y + rad)
                d.ellipse(box, fill=col) if r["seen"][k] else d.ellipse(box, outline=col)
            d.text((4, 4), "%d %s%s%s%s" % (i, "L" if r["legs"] else "-", "T" if r["tail"] else "-",
                                            "F" if r["face"] else "-", " loose" if r["loose"] else ""),
                   fill=(255, 255, 0))
        tiles.append(im.resize((320, 320)))
    out = Image.new("RGB", (1280, 320 * ((len(tiles) + 3) // 4)))
    for t, im in enumerate(tiles):
        out.paste(im, ((t % 4) * 320, (t // 4) * 320))
    out.save(path, quality=90)


def main():
    model, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("THREADS", "8")))
    net, W, b, _ = build(model, "cpu")
    res = {}
    for arg in sys.argv[3:]:
        name, video = arg.split("=", 1)
        frames, rows, summary = judge(net, W, b, video)
        res[name] = summary
        sheet(frames, rows, os.path.join(out, "%s_keypoints.jpg" % name))
        print("%-12s legs %.2f  tail %.2f  face %.2f  loose frames %2d (largest %.3f)  -> %s" % (
            name, summary["legs"], summary["tail"], summary["face"], summary["loose_frames"],
            summary["largest_loose"], summary["verdict"].upper()), flush=True)
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
