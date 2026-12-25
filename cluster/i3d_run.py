"""Image-to-3D test on cat D's standing frames (PROTOCOL_CAT.md): six shapes, grey views, plain numbers. No tuning.
python i3d_run.py WEIGHTS IN_DIR OUT_DIR"""
import os, sys, json, time, numpy as np, cv2, torch, trimesh
from image_process import prepare_image
from triposg.pipelines.pipeline_triposg import TripoSGPipeline
W, IN, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
FR, SEEDS, dev = (110, 142, 151), (42, 1), "cuda"


def rot(az, el):
    a, e = np.radians(az), np.radians(el)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return torch.tensor(Rx @ Ry, dtype=torch.float32, device=dev)


def sample(v, f, n):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    nr = torch.linalg.cross(b - a, c - a); ar = nr.norm(dim=1)
    i = torch.searchsorted(torch.cumsum(ar.double(), 0) / ar.double().sum(), torch.rand(n, device=dev, dtype=torch.float64)).clamp(max=len(f) - 1)
    r = torch.rand(n, 2, device=dev); s = r[:, :1].sqrt()
    return a[i] * (1 - s) + b[i] * s * (1 - r[:, 1:]) + c[i] * s * r[:, 1:], nr[i] / ar[i, None].clamp(min=1e-12)


def view(p, n, az, el, S, k=0.92):
    """orthographic, y up; nearest surface point per pixel, lit from the camera's upper left"""
    R = rot(az, el); q, m = p @ R.T, n @ R.T
    x = ((q[:, 0] * k / 1.05 + 1) * S / 2).long().clamp(0, S - 1); y = ((1 - q[:, 1] * k / 1.05) * S / 2).long().clamp(0, S - 1)
    idx = y * S + x; z = torch.full((S * S,), -9., device=dev).scatter_reduce(0, idx, q[:, 2], "amax")
    near = q[:, 2] >= z[idx] - 0.006; L = torch.tensor([-.35, .55, .76], device=dev)
    sh = 0.28 + 0.72 * (m @ L).clamp(min=0); c = torch.zeros(S * S, device=dev); w = torch.zeros(S * S, device=dev)
    c.index_add_(0, idx[near], sh[near]); w.index_add_(0, idx[near], torch.ones_like(sh[near])); hit = w > 0
    im = torch.where(hit, c / w.clamp(min=1) * 235, torch.tensor(38., device=dev)).reshape(S, S)
    return im.cpu().numpy().astype(np.uint8), hit.reshape(S, S).cpu().numpy()


def boxed(m, S=96):
    m = m.astype(np.uint8); y, x = np.where(m); m = m[y.min():y.max() + 1, x.min():x.max() + 1]; s = max(m.shape)
    o = np.zeros((s, s), np.uint8); a, b = (s - m.shape[0]) // 2, (s - m.shape[1]) // 2; o[a:a + m.shape[0], b:b + m.shape[1]] = m
    return cv2.resize(o * 255, (S, S), interpolation=cv2.INTER_AREA) > 127


t0 = time.time(); pipe = TripoSGPipeline.from_pretrained(W).to(dev, torch.float16); print("loaded %.0f s" % (time.time() - t0), flush=True)
rep = {}
for r in FR:
    src = os.path.join(IN, "raw%03d.png" % r); pil = prepare_image(src, bg_color=np.array([1., 1., 1.]), rmbg_net=None)
    pil.save(OUT + "/given_raw%03d.jpg" % r); real = boxed(cv2.imread(src, -1)[..., 3] > 127)
    for sd in SEEDS:
        t = time.time()
        with torch.no_grad():
            o = pipe(image=pil, generator=torch.Generator(device=dev).manual_seed(sd), num_inference_steps=50, guidance_scale=7.0).samples[0]
        tm = trimesh.Trimesh(o[0].astype(np.float32), np.ascontiguousarray(o[1])); name = "raw%03d_s%d" % (r, sd); tm.export(OUT + "/%s.ply" % name)
        import scipy.sparse as sp; from scipy.sparse.csgraph import connected_components as cc
        e = tm.edges_unique; nc, lab = cc(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(tm.vertices),) * 2)); big = np.bincount(lab).max() / len(lab)
        v = torch.tensor(np.asarray(tm.vertices), dtype=torch.float32, device=dev); lo, hi = v.amin(0), v.amax(0)
        v = (v - (lo + hi) / 2) / (hi - lo).norm() * 2; f = torch.tensor(np.asarray(tm.faces), device=dev).long(); p, n = sample(v, f, 6_000_000)
        # legs: separate rings of surface in thin level slices, from the feet up
        ymin, H = p[:, 1].min(), p[:, 1].max() - p[:, 1].min(); legs = {}
        for h in (.06, .10, .15, .20, .25, .30):
            q = p[(p[:, 1] - ymin - h * H).abs() < .004]; g = np.zeros((400, 400), np.uint8)
            ij = ((q[:, [0, 2]] + 1) * 200).long().clamp(0, 399).cpu().numpy(); g[ij[:, 1], ij[:, 0]] = 1
            c, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(g, np.ones((3, 3), np.uint8))); legs["%.2f" % h] = int((st[1:, 4] > 25).sum())
        best = max((float((lambda a: (a & real).sum() / (a | real).sum())(boxed(view(p[:600000], n[:600000], az, el, 160)[1]))), az, el) for az in range(0, 360, 10) for el in (0, 10, 20, 30))
        tiles = [view(p, n, az, 12, 420)[0] for az in range(0, 360, 45)] + [view(p, n, best[1], el, 420)[0] for el in (best[2], 89, -89, -35)]
        for i, l in enumerate(["%d" % a for a in range(0, 360, 45)] + ["as filmed", "above", "below", "low"]): cv2.putText(tiles[i], l, (10, 28), 0, .8, 255, 2)
        given = cv2.resize(cv2.imread(OUT + "/given_raw%03d.jpg" % r), (840, 840)); g3 = cv2.cvtColor(np.vstack([np.hstack(tiles[i:i + 4]) for i in (0, 4, 8)]), 8)
        left = np.zeros((1260, 840, 3), np.uint8); left[210:1050] = given; cv2.putText(left, name, (20, 60), 0, 1.6, (255, 255, 255), 3)
        cv2.imwrite(OUT + "/%s.jpg" % name, np.hstack([left, g3]), [1, 90])
        rep[name] = dict(verts=len(tm.vertices), faces=len(tm.faces), pieces=int(nc), largest=round(float(big), 4), watertight=bool(tm.is_watertight), legs_by_height=legs,
                         size=[round(float(x), 3) for x in (v.amax(0) - v.amin(0))], outline=[round(best[0], 3), best[1], best[2]], seconds=round(time.time() - t), gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
        print(name, json.dumps(rep[name]), flush=True); json.dump(rep, open(OUT + "/report.json", "w"), indent=1)
print("ALL DONE %.0f s" % (time.time() - t0))
