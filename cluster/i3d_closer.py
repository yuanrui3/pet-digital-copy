# closer look at one shape on the CPU: big grey views, open edges, handles, leg gaps
import sys, re, numpy as np, torch, trimesh, cv2
D = sys.argv[1]; O = D + "/experiments_c7/i3d/out"
src = open(D + "/tools/i3d_run.py").read(); src = src[src.index("def rot("):src.index("t0 = time.time()")]
dev = "cpu"; torch.set_num_threads(4); exec(src)
for name in sys.argv[2:]:
    m = trimesh.load(O + "/%s.ply" % name, process=False); V, F = np.asarray(m.vertices), np.asarray(m.faces)
    e, c = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0, return_counts=True)
    op = e[c == 1]; many = int((c > 2).sum()); size = np.linalg.norm(V.max(0) - V.min(0))
    import scipy.sparse as sp; from scipy.sparse.csgraph import connected_components as cc
    rings = []
    if len(op):
        u, inv = np.unique(op, return_inverse=True); inv = inv.reshape(-1, 2); n, l = cc(sp.coo_matrix((np.ones(len(inv)), (inv[:, 0], inv[:, 1])), (len(u),) * 2))
        rings = sorted([round(float(np.linalg.norm(V[u[l == i]].max(0) - V[u[l == i]].min(0)) / size), 4) for i in range(n)], reverse=True)
    print(name, "open edges", len(op), "rings", len(rings), "largest (of body diagonal)", rings[:4], "edges with >2 faces", many, "euler", m.euler_number, "pieces", "-", flush=True)
    v = torch.tensor(V, dtype=torch.float32); lo, hi = v.amin(0), v.amax(0); v = (v - (lo + hi) / 2) / (hi - lo).norm() * 2; f = torch.tensor(F).long(); torch.manual_seed(0)
    p, n = sample(v, f, 3_000_000); T = []
    for l, az, el in (("left side", 0, 0), ("right side", 180, 0), ("front, low", 60, -20), ("behind, low", 235, -20), ("below", 0, -89), ("head", 40, 5)):
        q = p; k = .92
        im = view(q, n, az, el, 760, k)[0]; cv2.putText(im, l, (12, 34), 0, 1, 255, 2); T.append(im)
    cv2.imwrite(O + "/closer_%s.jpg" % name, np.vstack([np.hstack(T[:3]), np.hstack(T[3:])]), [1, 90])
print("CLOSER DONE")
