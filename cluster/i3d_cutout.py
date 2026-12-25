"""Cut the standing cat out of three frames (existing outlines) for the image-to-3D test. python cutout.py OUT raw..."""
import os, sys, numpy as np, cv2
DB = "/scratch/CLUSTER/USER/claude-pets/data/lab4d/database/processed"
J, A = DB + "/JPEGImagesRaw/Full-Resolution/cat-c73-0000", DB + "/Annotations/Full-Resolution/cat-c73-0000"
J2 = DB + "/JPEGImages/Full-Resolution/cat-c73-0000"
out = sys.argv[1]; os.makedirs(out, exist_ok=True); tiles = []
for r in map(int, sys.argv[2:]):
    p = "%s/%05d.jpg" % (J2, r)
    im = cv2.imread(p); m = (np.load("%s/%05d.npy" % (A, r), allow_pickle=True) > 0).astype(np.uint8)
    if m.shape != im.shape[:2]: m = cv2.resize(m, im.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    k = 1 + int(np.argmax(st[1:, 4])); x, y, w, h = st[k, :4]; full = st[1:, 4].sum()
    a = cv2.GaussianBlur((lab == k).astype(np.float32) * 255, (0, 0), 1.2)
    edge = [x <= 1, y <= 1, x + w >= im.shape[1] - 1, y + h >= im.shape[0] - 1]
    pad = int(0.06 * max(w, h)); s = max(w, h) + 2 * pad; cx, cy = x + w // 2, y + h // 2
    o = np.zeros((s, s, 4), np.uint8); X0, Y0 = cx - s // 2, cy - s // 2
    x0, y0, x1, y1 = max(X0, 0), max(Y0, 0), min(X0 + s, im.shape[1]), min(Y0 + s, im.shape[0])
    o[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = np.dstack([im, a.astype(np.uint8)])[y0:y1, x0:x1]
    cv2.imwrite("%s/raw%03d.png" % (out, r), o)
    print(r, "image", im.shape[:2], "cat box", (x, y, w, h), "touches left/top/right/bottom", edge,
          "largest piece %.3f" % (st[k, 4] / full), "sharp %.0f" % cv2.Laplacian(cv2.cvtColor(im[y:y+h, x:x+w], 6), cv2.CV_64F).var())
    f = o[..., 3:] / 255.0; tiles.append(cv2.resize((o[..., :3] * f + np.array([200, 160, 110]) * (1 - f)).astype(np.uint8), (640, 640), interpolation=cv2.INTER_AREA))
cv2.imwrite(out + "/sheet.jpg", np.hstack(tiles))
