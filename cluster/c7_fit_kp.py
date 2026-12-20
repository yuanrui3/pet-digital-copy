"""Creator 7's cat, a ready-made model fitted to the footage (PROTOCOL_CAT.md): 2D keypoints on the standing frames
with SuperAnimal-Quadruped (sa_pose.py's model, CPU), on a square crop round each frame's outline.
usage (env-judge): python c7_fit_kp.py MODEL_PTH JPEG_DIR ANNOT_DIR OUT_DIR RAW_LO RAW_HI
Writes OUT_DIR/kp.npz (raw: frame ids; kp: n x 39 x 3 in full-frame pixels with score; box) and kp_sheet.jpg."""
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/scratch/CLUSTER/USER/claude-pets/tools")
from sa_pose import MARGIN, NAMES, SIZE, build, predict  # noqa: E402

SHOW = ["nose", "left_earend", "right_earend", "left_eye", "right_eye", "neck_base", "back_base", "back_middle", "back_end", "tail_base", "tail_end",
        "front_left_paw", "front_right_paw", "back_left_paw", "back_right_paw", "front_left_knee", "front_right_knee",
        "back_left_knee", "back_right_knee", "front_left_thai", "front_right_thai", "back_left_thai", "back_right_thai", "belly_bottom"]
COL = {"left": (255, 60, 60), "right": (60, 120, 255)}


def main():
    model, jdir, adir, out, lo, hi = sys.argv[1:7]
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("THREADS", "8")))
    net, W, b, _ = build(model, "cpu")
    names = sorted(f for f in os.listdir(jdir) if f.endswith(".jpg") and int(lo) <= int(f[:-4]) <= int(hi))
    raws, crops, boxes, imgs = [], [], [], []
    for f in names:
        img = np.asarray(Image.open(os.path.join(jdir, f)).convert("RGB"))
        m = np.load(os.path.join(adir, f[:-4] + ".npy"), allow_pickle=True) > 0
        ys, xs = np.nonzero(m)
        cx, cy = (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2
        s = max(xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min()) * MARGIN
        x0, y0 = cx - s / 2, cy - s / 2
        im = Image.fromarray(img).transform((SIZE, SIZE), Image.EXTENT, (x0, y0, x0 + s, y0 + s), resample=Image.BILINEAR)
        crops.append(np.asarray(im, dtype=np.float32)); boxes.append((x0, y0, s)); raws.append(int(f[:-4])); imgs.append(im)
    kp = np.concatenate([predict(net, W, b, crops[i:i + 16], "cpu") for i in range(0, len(crops), 16)])
    full = kp.copy()
    for i, (x0, y0, s) in enumerate(boxes):
        full[i, :, 0] = x0 + (kp[i, :, 0] + 0.5) * s / SIZE - 0.5
        full[i, :, 1] = y0 + (kp[i, :, 1] + 0.5) * s / SIZE - 0.5
    np.savez(os.path.join(out, "kp.npz"), raw=np.array(raws), kp=full, box=np.array(boxes), names=np.array(NAMES))
    idx = [NAMES.index(n) for n in SHOW]
    print("frames %d; median score by keypoint:" % len(raws))
    for n, k in zip(SHOW, idx):
        print("  %-18s median %.2f  share over 0.5: %.2f" % (n, np.median(kp[:, k, 2]), (kp[:, k, 2] > 0.5).mean()))
    tiles = []
    for i in range(0, len(imgs), max(1, len(imgs) // 12)):
        im = imgs[i].copy().resize((384, 384)); d = ImageDraw.Draw(im)
        for n, k in zip(SHOW, idx):
            x, y, c = kp[i, k]
            if c < 0.3:
                continue
            col = COL["left"] if "left" in n else COL["right"] if "right" in n else (60, 255, 60)
            x, y = x * 1.5, y * 1.5
            d.ellipse([x - 4, y - 4, x + 4, y + 4], outline=col, width=2)
            d.text((x + 5, y - 5), n.replace("front_", "f").replace("back_", "b").replace("left", "L").replace("right", "R")[:9], fill=col)
        d.text((6, 6), "raw %d" % raws[i], fill=(255, 255, 0))
        tiles.append(np.asarray(im))
    tiles = tiles[:12]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    Image.fromarray(np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)])).save(os.path.join(out, "kp_sheet.jpg"), quality=85)


if __name__ == "__main__":
    main()
