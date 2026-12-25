"""Close-up cut-outs of cat D's head for the image-to-3D test (PROTOCOL_CAT.md, "A new grey head from close-ups of the face"). Hand-drawn outline, drawn to the fur's own edge by GrabCut in a narrow band where the background is not the cat's own white fur; eyes turned level.
python i3d_headcut.py FRAMES_DIR OUT"""
import sys, os, numpy as np, cv2
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
# left out of the public copy (set on a creator's private footage or on a shape made from it). Fill in your own, in the frame's pixels:
# JOB = {name: (frame's file name, outline as an array of points, (right eye, left eye), an area where the outline is taken as drawn)}
JOB = {}
def level(im, m, eyes, name, pad=.07):
    (x0, y0), (x1, y1) = eyes; an = np.degrees(np.arctan2(y1 - y0, x1 - x0)); c = ((x0 + x1) / 2, (y0 + y1) / 2) if x1 > 1 else (1900, 1080); T = cv2.getRotationMatrix2D(c, an, 1.); big = 3000; T[:, 2] += big / 2 - np.array(c)
    I = cv2.warpAffine(im, T, (big, big), flags=cv2.INTER_CUBIC); M = cv2.warpAffine(m, T, (big, big), flags=cv2.INTER_LINEAR); ys, xs = np.where(M > 127); s = int(max(np.ptp(xs), np.ptp(ys)) * (1 + 2 * pad)); cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2; q = np.s_[max(cy - s // 2, 0):cy + s // 2, max(cx - s // 2, 0):cx + s // 2]
    o = np.dstack([I[q], M[q]]); cv2.imwrite("%s/raw%s.png" % (out, name), o); T[:, 2] -= (max(cx - s // 2, 0), max(cy - s // 2, 0)); np.save("%s/T_%s.npy" % (out, name), T); a = o[..., 3:] / 255.; w = (o[..., :3] * a + 255 * (1 - a)).astype(np.uint8); print(name, "turned %.1f degrees," % an, o.shape, "head %d px wide" % np.ptp(xs)); return cv2.resize(w, (700, 700), interpolation=cv2.INTER_AREA)
def refine(im, P, asdrawn, band=16):
    m0 = np.zeros(im.shape[:2], np.uint8); cv2.fillPoly(m0, [np.round(P).astype(np.int32)], 1, cv2.LINE_AA); k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2); x0, y0 = (P.min(0) - 120).clip(0).astype(int); x1, y1 = (P.max(0) + 120).astype(int); q = np.s_[y0:y1, x0:x1]
    g = np.where(m0[q] > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8); g[cv2.erode(m0, k(band))[q] > 0] = cv2.GC_FGD; g[cv2.dilate(m0, k(band))[q] == 0] = cv2.GC_BGD; cv2.grabCut(im[q].copy(), g, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    m = np.zeros_like(m0); m[q] = np.isin(g, (1, 3)); z = np.zeros_like(m0); cv2.fillPoly(z, [np.array(asdrawn, np.int32)], 1); m = np.where(z > 0, m0, m).astype(np.uint8); m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k(5)), cv2.MORPH_CLOSE, k(5)); n, lab, st, _ = cv2.connectedComponentsWithStats(m); m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.float32); m = cv2.GaussianBlur(m, (0, 0), 4) > .5
    return cv2.GaussianBlur(m.astype(np.float32) * 255, (0, 0), 1.5).astype(np.uint8)
T = []
for n, (f, P, eyes, z) in JOB.items():
    im = cv2.imread("%s/%s.png" % (src, f)); m = refine(im, P, z); T.append(level(im, m, eyes if n != 'C' else ((0, 0), (1, 0)), n)); cv2.imwrite("%s/mask_%s.png" % (out, n), m); v = im.copy(); c, _ = cv2.findContours((m > 127).astype(np.uint8), 0, 1); cv2.drawContours(v, c, -1, (0, 255, 255), 3); x0, y0 = (P.min(0) - 60).clip(0).astype(int); x1, y1 = (P.max(0) + 60).astype(int); T.append(cv2.resize(v[y0:y1, x0:x1], (700, 700), interpolation=cv2.INTER_AREA))
cv2.imwrite(out + "/sheet.jpg", np.vstack([np.hstack(T[i:i + 2]) for i in range(0, len(T), 2)]), [1, 90])
