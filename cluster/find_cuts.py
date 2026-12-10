"""Finds the cuts in a stretch of a video and lists its unbroken parts (PROTOCOL_CAT.md, the creators' pilot, first
half of check V0: "an unbroken part of at least 10 s"). CPU only, light enough for a login node.
  python -I find_cuts.py VIDEO START_S END_S [--sheet OUT.jpg] [--every 2.0]
The stretch is decoded at 96x54 grey, every frame, with the ffmpeg that imageio-ffmpeg ships. A frame starts a new
part (a cut) when the picture's mean change from the frame before is large in itself (over 18 grey levels, or over
0.45 of the brightness histogram) AND at least 4 times the median change of the 30 frames round it, so fast
movement inside one take is not counted. Slow fades are not looked for.
Prints the cuts and the parts (times are in the video's own seconds), and how much each part moves. --sheet writes
one small picture every --every seconds, with its time and a red bar where a cut falls, for a look by eye.
"""
import argparse
import re
import subprocess
import sys

import numpy as np
import imageio_ffmpeg

W, H = 96, 54


def probe(ff, video):
    err = subprocess.run([ff, "-hide_banner", "-i", video], capture_output=True, text=True).stderr
    fps = re.search(r"([\d.]+) fps", err)
    size = re.search(r", (\d{3,5})x(\d{3,5})", err)
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    d = int(dur.group(1)) * 3600 + int(dur.group(2)) * 60 + float(dur.group(3)) if dur else float("nan")
    return (float(fps.group(1)) if fps else 30.0, (int(size.group(1)), int(size.group(2))) if size else None, d)


def decode(ff, video, start, end, vf, pix, shape):
    cmd = [ff, "-v", "error", "-ss", "%.3f" % start, "-t", "%.3f" % (end - start), "-i", video, "-an",
           "-vf", vf, "-pix_fmt", pix, "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    n = len(raw) // int(np.prod(shape))
    return np.frombuffer(raw[: n * int(np.prod(shape))], np.uint8).reshape((n,) + shape)


def find(frames):
    f = frames.astype(np.float32)
    d = np.abs(f[1:] - f[:-1]).mean(axis=(1, 2))                     # mean change, grey levels
    hist = np.stack([np.bincount((x >> 3).ravel(), minlength=32) for x in frames]).astype(np.float32)
    hist /= hist.sum(1, keepdims=True)
    hd = 0.5 * np.abs(hist[1:] - hist[:-1]).sum(1)                   # 0 = same brightness spread, 1 = disjoint
    cuts = []
    for i in range(len(d)):
        a, b = max(0, i - 15), min(len(d), i + 16)
        near = np.delete(d[a:b], i - a)
        med = float(np.median(near)) if len(near) else 0.0
        if (d[i] > 18 or hd[i] > 0.45) and d[i] > 4 * max(med, 0.5):
            cuts.append(i + 1)                                       # index of the first frame after the cut
    return d, hd, cuts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("start", type=float); ap.add_argument("end", type=float)
    ap.add_argument("--sheet"); ap.add_argument("--every", type=float, default=2.0)
    a = ap.parse_args()
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    fps, size, dur = probe(ff, a.video)
    print("video: %s, %.2f frames a second, %.1f s long; stretch %.1f to %.1f s" % (
        "%dx%d" % size if size else "size unknown", fps, dur, a.start, a.end))
    fr = decode(ff, a.video, a.start, a.end, "scale=%d:%d" % (W, H), "gray", (H, W))
    d, hd, cuts = find(fr)
    t = lambda i: a.start + i / fps
    print("frames read: %d (%.1f s); median change %.2f grey levels" % (len(fr), len(fr) / fps, float(np.median(d))))
    for c in cuts:
        print("  cut at %.2f s (change %.1f grey levels, histogram %.2f)" % (t(c), d[c - 1], hd[c - 1]))
    edges = [0] + cuts + [len(fr)]
    parts = [(edges[k], edges[k + 1]) for k in range(len(edges) - 1) if edges[k + 1] > edges[k]]
    print("unbroken parts: %d" % len(parts))
    for s, e in sorted(parts, key=lambda p: p[0] - p[1]):
        seg = d[s:e - 1] if e - 1 > s else np.zeros(1)
        print("  %.2f to %.2f s  = %.1f s, %d frames; change per frame: median %.2f, 90th percentile %.2f%s" % (
            t(s), t(e), (e - s) / fps, e - s, float(np.median(seg)), float(np.percentile(seg, 90)),
            "   <- 10 s or longer" if (e - s) / fps >= 10 else ""))
    if a.sheet:
        from PIL import Image, ImageDraw
        tw, th = 240, 135
        col = decode(ff, a.video, a.start, a.end, "fps=1/%g,scale=%d:%d" % (a.every, tw, th), "rgb24", (th, tw, 3))
        cols = 8
        rows = (len(col) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tw, rows * (th + 14)), (20, 20, 20))
        dr = ImageDraw.Draw(sheet)
        cut_t = [t(c) for c in cuts]
        for k, im in enumerate(col):
            x, y = (k % cols) * tw, (k // cols) * (th + 14)
            sheet.paste(Image.fromarray(im), (x, y + 14))
            t0 = a.start + k * a.every
            has_cut = any(t0 <= c < t0 + a.every for c in cut_t)
            dr.rectangle([x, y, x + tw - 1, y + 13], fill=(170, 30, 30) if has_cut else (20, 20, 20))
            dr.text((x + 3, y + 1), "%.0f s%s" % (t0, "  cut" if has_cut else ""), fill=(255, 255, 255))
        sheet.save(a.sheet, quality=80)
        print("sheet: %s (%d pictures, one every %g s)" % (a.sheet, len(col), a.every))
    return 0


if __name__ == "__main__":
    sys.exit(main())
