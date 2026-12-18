"""Was the four-legged start turned the wrong way for creator 7's cameras? (work/pets/PROTOCOL_CAT.md, after the
stopped shape-prior run). CPU only. Projects a body through a sequence's prepared object cameras (01-canonical.npy,
the cameras Lab4D starts from) and compares the projected outline with the real outline of every 4th frame. The
comparison ignores size and position (both outlines are cropped to their box and fitted into a 96 x 96 square,
keeping their proportions), so it measures only how the body is turned. Rest pose, as at round 0.
The body is also tried turned about the vertical axis in 45-degree steps.
usage (from code/lab4d): python -I start_alignment.py OUT_JSON BODY_OBJ VIDEO [VIDEO ...]
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

from mesh_check import body

N = 96
CAM = "database/processed/Cameras/Full-Resolution/%s/01-canonical.npy"
MASK = "database/processed/Annotations/Full-Resolution/%s/*.npy"


def square(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
    h, w = crop.shape
    s = (N - 2) / max(h, w)
    img = Image.fromarray(crop).resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    out = np.zeros((N, N), bool)
    a = np.array(img) > 127
    y0, x0 = (N - a.shape[0]) // 2, (N - a.shape[1]) // 2
    out[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a
    return out


def projected(points, rt, size):
    x = points @ rt[:3, :3].T + rt[:3, 3]
    x = x[x[:, 2] > 1e-6]
    u, v = x[:, 0] / x[:, 2], x[:, 1] / x[:, 2]  # focal length and centre do not matter once cropped and fitted
    span = max(np.ptp(u), np.ptp(v))
    g = np.zeros((size, size), bool)
    iu = ((u - u.min()) / span * (size - 1)).astype(int)
    iv = ((v - v.min()) / span * (size - 1)).astype(int)
    g[iv, iu] = True
    g = ndimage.binary_closing(g, np.ones((5, 5)), iterations=2)
    return ndimage.binary_fill_holes(g)


def main():
    out, obj = sys.argv[1:3]
    videos = sys.argv[3:]
    mesh, _ = body(obj)
    pts = trimesh.sample.sample_surface(mesh, 40000, seed=0)[0]
    pts = pts - mesh.bounds.mean(0)
    res = {"body": obj, "videos": videos, "yaw": {}}
    frames = []
    for vid in videos:
        cams = np.load(CAM % vid)
        masks = sorted(glob.glob(MASK % vid))
        for i in range(0, min(len(cams), len(masks)), 4):
            m = np.load(masks[i])
            m = m > (m.min() + m.max()) / 2 if m.max() > m.min() else None
            sq = square(m) if m is not None else None
            if sq is not None:
                frames.append((cams[i], sq))
    for deg in range(0, 360, 45):
        a = np.deg2rad(deg)
        rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        p = pts @ rot.T
        ious = []
        for rt, sq in frames:
            pr = square(projected(p, rt, 160))
            if pr is None:
                continue
            ious.append((pr & sq).sum() / max(1, (pr | sq).sum()))
        res["yaw"][deg] = dict(median=round(float(np.median(ious)), 3), mean=round(float(np.mean(ious)), 3),
                               frames=len(ious))
        print("%-60s yaw %3d: outline match median %.3f (frames %d)" % (os.path.basename(os.path.dirname(obj)) + "/" +
              os.path.basename(obj), deg, np.median(ious), len(ious)), flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
