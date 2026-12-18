"""Shape or bending? (work/pets/PROTOCOL_CAT.md, "A check on the saved body shapes"). CPU only.
Reads each run's saved canonical body (NNN-fg-proxy.obj; camera markers of 8 or 18 vertices removed) and counts the
legs: the body is filled into voxels (longest side / RES), five one-voxel slabs are cut at SLABS of the body's length
(longest extent in x-z) above its lowest point (+y is down), and in each the separate pieces seen from above that are
at least MIN_PIECE of the slab's largest piece are counted. Leg count = median of the five.
usage: python -I mesh_check.py LOGDIR OUT_JSON RUN [RUN ...]   (rounds read: 9, 19, 29, 39, 59, 79 and the last)
"""
import json
import os
import sys

import numpy as np
import trimesh
from scipy import ndimage

RES, SLABS, MIN_PIECE = 120, (0.05, 0.08, 0.11, 0.14, 0.17), 0.15
CAMERA_PIECES = (8, 18)


def body(path):
    m = trimesh.load(path, process=False, force="mesh")
    pieces = [c for c in m.split(only_watertight=False) if len(c.vertices) not in CAMERA_PIECES]
    pieces.sort(key=lambda c: -c.area)
    others = [round(c.area / pieces[0].area, 4) for c in pieces[1:]]
    return pieces[0], others


def legs(mesh):
    pitch = mesh.extents.max() / RES
    vox = mesh.voxelized(pitch).fill()
    v = vox.matrix  # axes x, y, z of the mesh (voxel grid aligned with them)
    ys = np.nonzero(v.any(axis=(0, 2)))[0]
    bottom = ys.max()  # +y is down
    length = max(v.shape[0], v.shape[2])  # in voxels, the longest extent in x-z
    counts = []
    for f in SLABS:
        y = int(round(bottom - f * length))
        sl = v[:, y, :]
        lab, n = ndimage.label(sl, structure=np.ones((3, 3)))
        if n == 0:
            counts.append(0)
            continue
        sizes = np.bincount(lab.ravel())[1:]
        counts.append(int((sizes >= MIN_PIECE * sizes.max()).sum()))
    return int(np.median(counts)), counts


def main():
    logdir, out = sys.argv[1:3]
    res = {}
    for run in sys.argv[3:]:
        d = os.path.join(logdir, run)
        rounds = sorted(int(f[:3]) for f in os.listdir(d) if f.endswith("-fg-proxy.obj"))
        pick = [r for r in (9, 19, 29, 39, 59, 79) if r in rounds and r < rounds[-1]] + [rounds[-1]]
        res[run] = {}
        for r in pick:
            m, others = body(os.path.join(d, "%03d-fg-proxy.obj" % r))
            n, counts = legs(m)
            res[run][r + 1] = dict(legs=n, slabs=counts, other_pieces=others)
        print("%-36s " % run + "  ".join("r%d:%d" % (r, v["legs"]) for r, v in res[run].items()) +
              "   final slabs %s, other pieces %s" % (res[run][rounds[-1] + 1]["slabs"],
                                                       res[run][rounds[-1] + 1]["other_pieces"][:3]), flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
