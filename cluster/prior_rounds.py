"""After a stopped shape-prior run (work/pets/PROTOCOL_CAT.md, "Shape-prior run from the Body tab cat"): how fast did the
legs fuse? CPU only. Counts legs (mesh_check rule) at every saved round and draws the body's side and four slab cuts
for a few rounds into one sheet.
usage: python -I prior_rounds.py RUN_DIR OUT_DIR [ROUND ...]   (rounds drawn; default 0 1 2 3 5 10 and the last)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw

from mesh_check import RES, body, legs


def picture(mesh, label):
    v = mesh.voxelized(mesh.extents.max() / RES).fill().matrix
    ax = 0 if v.shape[0] < v.shape[2] else 2
    side = v.any(axis=ax)
    side = side if ax == 0 else side.T
    bottom = np.nonzero(v.any(axis=(0, 2)))[0].max()
    length = max(v.shape[0], v.shape[2])
    tiles = [Image.fromarray((side * 220).astype(np.uint8)).convert("RGB")]
    for f in (0.05, 0.08, 0.11, 0.14):
        y = int(round(bottom - f * length))
        sl = v[:, y, :] if ax == 0 else v[:, y, :].T
        tiles.append(Image.fromarray((sl * 255).astype(np.uint8)).convert("RGB"))
    out = Image.new("RGB", (5 * 250, 270), (20, 20, 20))
    d = ImageDraw.Draw(out)
    for i, t in enumerate(tiles):
        t = t.resize((t.width * 2, t.height * 2), Image.NEAREST)
        t.thumbnail((240, 240))
        out.paste(t, (i * 250, 0))
        d.text((i * 250 + 4, 250), "side" if i == 0 else "cut at %d%%" % (5 + 3 * (i - 1)), fill=(255, 255, 0))
    d.text((4, 4), label, fill=(255, 255, 0))
    return out


def main():
    run, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    rounds = sorted(int(f[:3]) for f in os.listdir(run) if f.endswith("-fg-proxy.obj"))
    draw = [int(r) for r in sys.argv[3:]] or [0, 1, 2, 3, 5, 10, rounds[-1]]
    res, tiles = {}, []
    for r in rounds:
        m, others = body(os.path.join(run, "%03d-fg-proxy.obj" % r))
        n, counts = legs(m)
        res[r] = dict(legs=n, slabs=counts, other_pieces=others[:3])
        print("file %03d: legs %d %s" % (r, n, counts), flush=True)
        if r in draw:
            tiles.append(picture(m, "file %03d (before round %d is fitted): legs %d" % (r, r + 1, n)))
    sheet = Image.new("RGB", (tiles[0].width, sum(t.height for t in tiles)), (20, 20, 20))
    for i, t in enumerate(tiles):
        sheet.paste(t, (0, i * t.height))
    sheet.save(os.path.join(out, "rounds.jpg"), quality=90)
    json.dump(res, open(os.path.join(out, "rounds.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
