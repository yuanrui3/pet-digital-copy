"""Where a copy fits its own given frames badly: numbers and a sheet.

  python -I fit_sheet.py RESULT_DIR OUT.jpg

RESULT_DIR holds frames.npz from cat_eval.py (real, real_mask, drawn, drawn_mask, used, held). Prints V3's number
(median outline overlap on the given frames), the lowest, the share under 0.85 and the stretches under 0.85, and
writes a sheet of 8 given frames: the 4 worst (at least 8 frames apart) and 4 evenly spaced. Each column: the real
frame inside its outline, the copy's render, and the two outlines laid over each other (grey = both, red = real
only, blue = copy only). A part the copy has lost, such as a tail, shows as red in every column.

The sheet contains frames of the source video: keep it where the video is kept.
"""
import sys

import numpy as np
from PIL import Image


def main(d, out):
    z = np.load(d.rstrip("/") + "/frames.npz")
    rm, dm, used = z["real_mask"], z["drawn_mask"], z["used"]
    iou = np.array([(rm[i] & dm[i]).sum() / max(1, (rm[i] | dm[i]).sum()) for i in range(len(rm))])
    u = iou[used]
    print("given frames %d: median outline overlap %.3f, lowest %.3f, share under 0.85: %.1f%%"
          % (len(u), np.median(u), u.min(), 100 * (u < 0.85).mean()))
    low = used[u < 0.85]
    runs, start = [], None
    for a, b in zip(low, list(low[1:]) + [None]):
        start = a if start is None else start
        if b is None or b - a > 2:
            runs.append((int(start), int(a))); start = None
    many = "video_of_row" in z and z["video_of_row"].max() > 0
    print("stretches under 0.85 (%s):" % ("rows over all parts, video 0 first; each part's last frame has no row"
                                         if many else "kept-frame numbers"), runs if runs else "none")
    if many:
        v = z["video_of_row"][used]
        for k in range(int(z["video_of_row"].max()) + 1):
            print("  video %d: %d given frames, median outline overlap %.3f, share under 0.85: %.1f%%"
                  % (k, (v == k).sum(), np.median(u[v == k]), 100 * (u[v == k] < 0.85).mean()))
    # how much of the real outline the copy leaves out, frame by frame (a lost part keeps this high everywhere)
    miss = np.array([(rm[i] & ~dm[i]).sum() / max(1, rm[i].sum()) for i in used])
    print("share of the real outline the copy leaves out: median %.1f%%, highest %.1f%%"
          % (100 * np.median(miss), 100 * miss.max()))
    worst = []
    for j in np.argsort(u):
        if all(abs(int(used[j]) - w) >= 8 for w in worst):
            worst.append(int(used[j]))
        if len(worst) == 4:
            break
    even = [int(used[k]) for k in np.linspace(0, len(used) - 1, 6).astype(int)[1:5]]
    pick = sorted(set(worst + even))
    cols = []
    for i in pick:
        diff = np.zeros(rm[i].shape + (3,), np.uint8)
        diff[rm[i] & dm[i]] = (120, 120, 120)
        diff[rm[i] & ~dm[i]] = (255, 60, 60)
        diff[~rm[i] & dm[i]] = (60, 120, 255)
        cols.append(np.concatenate([z["real"][i] * rm[i][..., None], z["drawn"][i], diff], 0))
    Image.fromarray(np.concatenate(cols, 1)).save(out, quality=88)
    print("sheet of kept frames", pick, "overlap", [round(float(iou[i]), 3) for i in pick], "->", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
