"""Side, top and front silhouettes (depth-shaded) of saved rest shapes. python rest_views.py RUN OUT.jpg R1 R2 ..."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mesh_check import body
from PIL import Image, ImageDraw
run, out, rs = sys.argv[1], sys.argv[2], sys.argv[3:]
S = 260; rows = []
for r in rs:
    m, _ = body("%s/%s-fg-proxy.obj" % (run, r)); v = m.triangles_center; c = (m.bounds[0] + m.bounds[1]) / 2; sc = (S * 0.45) / (m.extents.max() / 2)
    tiles = []
    for name, (a, b, dep, sa, sb) in dict(side=(2, 1, 0, -1, 1), top=(2, 0, 1, -1, 1), front=(0, 1, 2, 1, 1)).items():  # head at -z, +y down
        img = np.zeros((S, S), np.float32); x = ((v[:, a] - c[a]) * sa * sc + S / 2).astype(int).clip(0, S - 1); y = ((v[:, b] - c[b]) * sb * sc + S / 2).astype(int).clip(0, S - 1)
        d = v[:, dep]; d = 0.35 + 0.65 * (d - d.min()) / (np.ptp(d) + 1e-9)
        np.maximum.at(img, (y, x), d); im = Image.fromarray((img * 255).astype(np.uint8)); ImageDraw.Draw(im).text((4, 4), "%s %s" % (r, name), fill=255); tiles.append(np.asarray(im))
    rows.append(np.hstack(tiles))
Image.fromarray(np.vstack(rows)).save(out, quality=90)
