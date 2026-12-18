"""Numbers for the rendering-only checks (work/pets/PROTOCOL_CAT.md, "Rendering-only checks on cat-c73's trained
copy"). CPU. Reads the .npz files written by render_checks.py.
  step     change of rest-space position from a pixel to its neighbour inside the outline, in units of the step a
           flat surface facing the camera would give (body size / outline size in pixels). Median, 90th percentile,
           and the share of pixel pairs over 5 (jumps in the body-to-rest mapping).
  colour   mean absolute difference of the picture from the first setting's (the baseline), same views, 0..255.
Left-side views are 67.5 and 90 degrees, right-side views 225 to 292.5 degrees.
usage: python -I render_checks_stats.py DIR
"""
import json
import sys

import numpy as np
from scipy import ndimage

d = sys.argv[1]
info = json.load(open(d + "/settings.json"))
aabb = np.asarray(info["aabb"])
size = float((aabb[1] - aabb[0]).max())
V = info["views"]
left = [int(round(V * a / 360.0)) % V for a in (67.5, 90)]
right = [int(round(V * a / 360.0)) % V for a in (225, 247.5, 270, 292.5)]


def steps(z, views):
    out = []
    for i in views:
        m = ndimage.binary_erosion(z["mask"][i, ..., 0].astype(np.float32) > 0.9, iterations=3)
        if m.sum() < 200:
            continue
        ys, xs = np.nonzero(m)
        px = max(np.ptp(ys), np.ptp(xs)) + 1
        x = z["xyz"][i].astype(np.float32)
        unit = size / px
        for a, b, mm in ((x[:, 1:], x[:, :-1], m[:, 1:] & m[:, :-1]), (x[1:], x[:-1], m[1:] & m[:-1])):
            out.append(np.linalg.norm(a - b, axis=-1)[mm] / unit)
    s = np.concatenate(out) if out else np.zeros(1)
    return float(np.median(s)), float(np.percentile(s, 90)), float((s > 5).mean())


base = None
rows = {}
print("%-26s | %-24s | %-24s | colour diff from baseline" % ("setting", "left  step med p90 >5", "right step med p90 >5"))
for name, pose, colour, skin in info["settings"]:
    z = np.load("%s/%s.npz" % (d, name))
    l, r = steps(z, left), steps(z, right)
    rgb = np.clip(z["rgb"].astype(np.float32), 0, 1) * 255
    if base is None:
        base = rgb
    same = str(pose) == str(info["settings"][0][1])
    dl = float(np.abs(rgb[left] - base[left]).mean()) if same else float("nan")
    dr = float(np.abs(rgb[right] - base[right]).mean()) if same else float("nan")
    rows[name] = dict(left=l, right=r, colour_diff_left=dl, colour_diff_right=dr)
    print("%-26s | %5.2f %5.2f %5.1f%%       | %5.2f %5.2f %5.1f%%       | left %5.1f right %5.1f"
          % (name, l[0], l[1], 100 * l[2], r[0], r[1], 100 * r[2], dl, dr))
json.dump(rows, open(d + "/stats.json", "w"), indent=1)
