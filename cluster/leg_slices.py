"""Pieces of the rest body in horizontal cuts, from the lowest point up, with where each piece sits
(z: head is at -z; x: left +). python leg_slices.py RUN R1 R2 ..."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mesh_check import body
from scipy import ndimage
run = sys.argv[1]
for r in sys.argv[2:]:
    m, _ = body("%s/%s-fg-proxy.obj" % (run, r)); pitch = m.extents.max() / 140; vox = m.voxelized(pitch).fill(); v = vox.matrix; o = vox.translation
    ys = np.nonzero(v.any(axis=(0, 2)))[0]; H = len(ys); print("round", r, "extents", np.round(m.extents, 3), "voxel", round(pitch, 4))
    for f in (0.03, 0.08, 0.13, 0.18, 0.23, 0.28, 0.33, 0.4, 0.5):
        y = ys.max() - int(f * H); lab, n = ndimage.label(v[:, y, :], structure=np.ones((3, 3))); out = []
        for i in range(1, n + 1):
            xs, zs = np.nonzero(lab == i)
            if len(xs) >= 6: out.append("(n%d x%+.2f z%+.2f)" % (len(xs), o[0] + xs.mean() * pitch, o[2] + zs.mean() * pitch))
        print("  %2d%% up: %d pieces %s" % (f * 100, len(out), " ".join(out)))
