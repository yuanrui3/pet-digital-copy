"""Kirin's cat walk, skeleton only: the point-light video, made on the user's "Show me the video anyway" after K1
failed (PROTOCOL_CAT.md). Not a check; nothing is scored.
Four figures side by side, each drawn the same way (four paws, withers, pelvis, head, joined by lines) at the same
body size (scaled by its own neck-base to tail-base length):
  - version 25, walk 9 (the walk of the earlier before/after videos): its first 6 s in which the body keeps moving
    at 0.1 body lengths a second or more throughout;
  - Kirin's first three samples of "a cat walks forward" (seeds 0, 1, 2), not chosen by looks.
Top row: from the side (the camera follows the body forwards; ground ticks every half body length stay put in the
room). Bottom row: from above, head up (the camera follows the body; the grid stays put in the room). Paw tracks show
the last second of each paw's place in the room: a planted paw that stays put leaves one dot, a sliding one a streak.
Near-side legs are bright, far-side legs dim. Kirin's 20 frames a second are interpolated to 30.
usage: python kirin_video.py KIRIN_NPZ OUT.mp4 [SLOW]   (SLOW = 2 for half speed)"""
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "rerig"))
import kirin_gait as kg  # noqa: E402

FPS, SECONDS = 30, 6.0
N = int(FPS * SECONDS)
COLW, SIDEH, TOPH, TITLEH, FOOTH = 320, 270, 330, 52, 70
W, H = COLW * 4, TITLEH + SIDEH + TOPH + FOOTH
PX = 105.0   # pixels per body length
BG, GRID, INK, DIM = (24, 24, 28), (60, 60, 68), (235, 235, 235), (120, 120, 130)
LEG_NEAR = [(80, 200, 255), (80, 200, 255), (120, 230, 140), (120, 230, 140)]   # BGR: front orange, hind green
SLOW = int(sys.argv[3]) if len(sys.argv) > 3 else 1


def v25_walk(wi=9):
    """version 25's landmarks over the whole walk at 30 Hz, room axes turned to y up: paws (T,4,3), withers, pelvis, head"""
    import common as cm
    import json
    import rig
    D = rig.dense()
    Jr = np.array(json.load(open(os.path.join(cm.DATA, "gait.json")))["rest_joints"], dtype=np.float64)
    F = cm.cat()["faces"].astype(np.int64)
    e = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1), axis=0)
    sets = kg.paw_sets(rig.REST, e)
    head = np.argsort(np.linalg.norm(rig.REST - Jr[3], axis=1))[:20]   # the 20 points nearest the head joint
    st = D["start"][wi] + np.arange(D["n"][wi] * 3)
    T = D["bones"][st].astype(np.float64)
    Hm, root, dy = D["H"][st].astype(np.float64), D["root"][st].astype(np.float64), D["dy"][st].astype(np.float64)

    def world(X):
        return np.einsum("sij,svj->svi", Hm, X) + root[:, None] + np.c_[np.zeros(len(st)), dy, np.zeros(len(st))][:, None]

    sk = lambda s: world(rig.lbs(T, rig.REST[s], rig.OLD_IDX[s], rig.OLD_W[s])).mean(1)  # noqa: E731
    jt = lambda k: np.einsum("sij,j->si", T[:, k, :, :3], Jr[k]) + T[:, k, :, 3]  # noqa: E731
    paws = np.stack([sk(s) for s in sets], 1)
    withers, pelvis, hd = world(jt(2)[:, None])[:, 0], world(jt(12)[:, None])[:, 0], sk(head)
    flip = np.array([1.0, -1.0, -1.0])   # y down -> y up (turned about x, not mirrored)
    return paws * flip, withers * flip, pelvis * flip, hd * flip


def window(withers, pelvis):
    """first 6 s (in 1 s steps) in which the body keeps moving at 0.1 body lengths a second or more"""
    mid = (withers + pelvis) / 2
    BL = np.median(np.linalg.norm(withers - pelvis, axis=1))
    v = np.gradient(mid, axis=0) * FPS
    sp = kg.smooth(np.linalg.norm(v[:, [0, 2]], axis=1) / BL, 5)
    for s in range(0, len(sp) - N, FPS):
        if (sp[s:s + N] >= 0.1).all():
            return s
    raise SystemExit("no 6 s walking window")


def resample(x, fps_in):
    t = np.arange(N) / FPS * fps_in
    i0 = np.clip(np.floor(t).astype(int), 0, len(x) - 1)
    i1 = np.clip(i0 + 1, 0, len(x) - 1)
    a = (t - i0).reshape((-1,) + (1,) * (x.ndim - 1))
    return x[i0] * (1 - a) + x[i1] * a


def frame_of(paws, withers, pelvis, head, label, sub):
    """-> dict in body lengths, axes (f forward, s side, u up), origin at the start's middle on the floor"""
    BL = float(np.median(np.linalg.norm(withers - pelvis, axis=1)))
    a = (withers - pelvis)[:, [0, 2]].mean(0)
    f = np.array([a[0], 0, a[1]]) / np.linalg.norm(a)
    u = np.array([0, 1.0, 0])
    s = np.cross(u, f)
    floor = np.percentile(paws[..., 1], 5)
    o = (withers[0] + pelvis[0]) / 2
    o[1] = floor
    P = lambda X: np.stack([(X - o) @ f, (X - o) @ s, (X - o) @ u], -1) / BL  # noqa: E731
    d = {"paws": P(paws), "withers": P(withers), "pelvis": P(pelvis), "head": P(head), "label": label, "sub": sub}
    mid = (d["withers"] + d["pelvis"]) / 2
    v = np.gradient(mid[:, :2], axis=0) * FPS
    d["speed"] = kg.smooth(np.linalg.norm(v, axis=1), 9)
    ax = (d["withers"] - d["pelvis"])[:, :2]
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    cosv = (v * ax).sum(1) / np.maximum(np.linalg.norm(v, axis=1), 1e-9)
    d["dir_deg"] = kg.smooth(np.degrees(np.arccos(np.clip(cosv, -1, 1))), 9)
    # camera on the +s side: paws on the body's +s side are near
    d["near"] = (d["paws"][..., 1] - mid[:, None, 1]).mean(0) > 0
    return d


def put(img, txt, xy, scale=0.5, col=INK, thick=1):
    cv2.putText(img, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def draw_side(img, d, t, x0, y0):
    cx = x0 + 120
    gy = y0 + SIDEH - 40
    camf = (d["withers"][t, 0] + d["pelvis"][t, 0]) / 2
    X = lambda p: (int(round(cx + (p[0] - camf) * PX)), int(round(gy - p[2] * PX)))  # noqa: E731
    cv2.line(img, (x0 + 8, gy), (x0 + COLW - 8, gy), GRID, 1, cv2.LINE_AA)
    k0 = int(np.floor((camf - 2) * 2))
    for k in range(k0, k0 + 10):
        x = int(round(cx + (k / 2 - camf) * PX))
        if x0 + 8 <= x <= x0 + COLW - 8:
            cv2.line(img, (x, gy), (x, gy + 8), DIM, 1, cv2.LINE_AA)
    w, p, h = d["withers"][t], d["pelvis"][t], d["head"][t]
    order = sorted(range(4), key=lambda i: d["near"][i])   # far legs first
    for i in order:
        col = LEG_NEAR[i] if d["near"][i] else tuple(int(c * 0.45) for c in LEG_NEAR[i])
        top = w if i < 2 else p
        cv2.line(img, X(top), X(d["paws"][t, i]), col, 3, cv2.LINE_AA)
        cv2.circle(img, X(d["paws"][t, i]), 6, col, -1, cv2.LINE_AA)
    cv2.line(img, X(p), X(w), INK, 3, cv2.LINE_AA)
    cv2.line(img, X(w), X(h), INK, 3, cv2.LINE_AA)
    for q in (w, p):
        cv2.circle(img, X(q), 6, INK, -1, cv2.LINE_AA)
    cv2.circle(img, X(h), 9, INK, -1, cv2.LINE_AA)


def draw_top(img, d, t, x0, y0):
    cx, cy = x0 + COLW // 2, y0 + TOPH // 2 + 10
    m = (d["withers"][t] + d["pelvis"][t]) / 2
    X = lambda p: (int(round(cx + (p[1] - m[1]) * PX)), int(round(cy - (p[0] - m[0]) * PX)))  # noqa: E731
    for k in range(int(np.floor((m[1] - 2) * 2)), int(np.ceil((m[1] + 2) * 2)) + 1):   # room grid, half a body length
        x = int(round(cx + (k / 2 - m[1]) * PX))
        if x0 + 6 <= x <= x0 + COLW - 6:
            cv2.line(img, (x, y0 + 6), (x, y0 + TOPH - 6), GRID, 1, cv2.LINE_AA)
    for k in range(int(np.floor((m[0] - 2) * 2)), int(np.ceil((m[0] + 2) * 2)) + 1):
        y = int(round(cy - (k / 2 - m[0]) * PX))
        if y0 + 6 <= y <= y0 + TOPH - 6:
            cv2.line(img, (x0 + 6, y), (x0 + COLW - 6, y), GRID, 1, cv2.LINE_AA)
    for i in range(4):   # the last second of each paw's place in the room
        for back in range(FPS, 0, -2):
            tt = t - back
            if tt < 0:
                continue
            a = 1 - back / FPS
            col = tuple(int(c * (0.15 + 0.6 * a)) for c in LEG_NEAR[i])
            cv2.circle(img, X(d["paws"][tt, i]), 2, col, -1, cv2.LINE_AA)
    w, p, h = d["withers"][t], d["pelvis"][t], d["head"][t]
    for i in range(4):
        top = w if i < 2 else p
        cv2.line(img, X(top), X(d["paws"][t, i]), LEG_NEAR[i], 2, cv2.LINE_AA)
        cv2.circle(img, X(d["paws"][t, i]), 6, LEG_NEAR[i], -1, cv2.LINE_AA)
    cv2.line(img, X(p), X(w), INK, 3, cv2.LINE_AA)
    cv2.line(img, X(w), X(h), INK, 3, cv2.LINE_AA)
    cv2.circle(img, X(h), 9, INK, -1, cv2.LINE_AA)


def main():
    npz, out = sys.argv[1:3]
    pv, wv, pl, hv = v25_walk(9)
    s0 = window(wv, pl)
    figs = [frame_of(pv[s0:s0 + N], wv[s0:s0 + N], pl[s0:s0 + N], hv[s0:s0 + N],
                     "Version 25 (walk 9)", "%.0f-%.0f s of the copy's walk" % (s0 / FPS, s0 / FPS + SECONDS))]
    z = np.load(npz)
    J, kf = z["joints"].astype(np.float64), float(z["fps"])
    for seed in (0, 1, 2):
        i = int(np.where((z["prompt_idx"] == 0) & (z["seed"] == seed))[0][0])
        j = resample(J[i], kf)
        figs.append(frame_of(j[:, [9, 13, 19, 23]], j[:, 5], j[:, 24], j[:, 15],
                             "Kirin, seed %d" % seed, '"%s"' % str(z["prompts"][0])))
    print("v25 window starts at %.0f s" % (s0 / FPS), "; mean speed (bl/s):",
          [round(float(d["speed"].mean()), 2) for d in figs], flush=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "20", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for rep in range(2):
        for t in range(N):
            img = np.full((H, W, 3), BG, np.uint8)
            for c, d in enumerate(figs):
                x0 = c * COLW
                put(img, d["label"], (x0 + 10, 22), 0.6, INK, 1)
                put(img, d["sub"], (x0 + 10, 42), 0.45, DIM)
                side = np.full((SIDEH, COLW, 3), BG, np.uint8)   # each panel drawn on its own, so nothing spills over
                draw_side(side, d, t, 0, 0)
                put(side, "from the side", (8, 16), 0.42, DIM)
                img[TITLEH:TITLEH + SIDEH, x0:x0 + COLW] = side
                top = np.full((TOPH, COLW, 3), BG, np.uint8)
                draw_top(top, d, t, 0, 0)
                put(top, "from above", (8, 16), 0.42, DIM)
                img[TITLEH + SIDEH:TITLEH + SIDEH + TOPH, x0:x0 + COLW] = top
                put(img, "body speed %.1f body lengths/s" % d["speed"][t], (x0 + 10, TITLEH + SIDEH + TOPH + 18),
                    0.45, INK)
                put(img, "moving %.0f deg off where it faces" % d["dir_deg"][t], (x0 + 10, TITLEH + SIDEH + TOPH + 38),
                    0.45, INK)
                if c:
                    cv2.line(img, (x0, 0), (x0, H), (70, 70, 80), 1)
            cv2.line(img, (0, TITLEH + SIDEH), (W, TITLEH + SIDEH), (50, 50, 58), 1)
            put(img, "%.1f s%s" % (t / FPS, "  (half speed)" if SLOW == 2 else ""), (10, H - 8), 0.42, DIM)
            put(img, "front legs orange, hind green; dim = far side. Grid lines and ticks every half body length "
                     "stay put in the room; dots = each paw's last second.", (150, H - 8), 0.4, DIM)
            for _ in range(SLOW):
                ff.stdin.write(img.tobytes())
            if rep == 0 and t in (0, N // 2):
                cv2.imwrite(out.replace(".mp4", "_t%03d.png" % t), img)
    ff.stdin.close()
    ff.wait()
    print("VIDEO_DONE", out, flush=True)


if __name__ == "__main__":
    main()
