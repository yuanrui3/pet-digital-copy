"""Six grey heads from close-ups of cat D's face (PROTOCOL_CAT.md, "A new grey head from close-ups of the face"): inputs A, B, C of i3d_headcut.py, seeds 42 and 1, TripoSG's own settings. No tuning.
python i3d_headrun.py WEIGHTS IN_DIR OUT_DIR        DRY=mesh.ply: no model, no GPU, that mesh instead (tests the pictures)"""
import os, sys, json, time, numpy as np, cv2, torch, trimesh
from image_process import prepare_image
W, IN, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True); DRY = os.environ.get("DRY"); dev = "cpu" if DRY else "cuda"
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "i3d_run.py")).read(); exec(src[src.index("def rot("):src.index("t0 = time.time()")])   # rot, sample, view, boxed
t0 = time.time()
if DRY: torch.Tensor.cuda = lambda s, *a, **k: s   # the example's picture reader insists on a GPU
if not DRY:
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline
    pipe = TripoSGPipeline.from_pretrained(W).to(dev, torch.float16); print("loaded %.0f s" % (time.time() - t0), flush=True)
rep = {}
for r in "ACB":
    pil = prepare_image(IN + "/raw%s.png" % r, bg_color=np.array([1., 1., 1.]), rmbg_net=None); pil.save(OUT + "/given_%s.jpg" % r); real = boxed(cv2.imread(IN + "/raw%s.png" % r, -1)[..., 3] > 127)
    for sd in (42, 1):
        t = time.time(); name = "%s_s%d" % (r, sd)
        if DRY: tm = trimesh.load(DRY, process=False)
        else:
            with torch.no_grad(): o = pipe(image=pil, generator=torch.Generator(device=dev).manual_seed(sd), num_inference_steps=50, guidance_scale=7.0).samples[0]
            tm = trimesh.Trimesh(o[0].astype(np.float32), np.ascontiguousarray(o[1])); tm.export(OUT + "/%s.ply" % name)
        v = torch.tensor(np.asarray(tm.vertices), dtype=torch.float32, device=dev); lo, hi = v.amin(0), v.amax(0); v = (v - (lo + hi) / 2) / (hi - lo).norm() * 2; f = torch.tensor(np.asarray(tm.faces).copy(), device=dev).long(); p, n = sample(v, f, 300_000 if DRY else 6_000_000)
        lab = trimesh.graph.connected_component_labels(tm.edges_unique, len(tm.vertices)); best = max((float((lambda a: (a & real).sum() / (a | real).sum())(boxed(view(p[:300000], n[:300000], az, el, 160)[1]))), az, el) for az in range(0, 360, 180 if DRY else 15) for el in ((0,) if DRY else (-15, 0, 15, 30)))
        im = [view(p, n, az, el, 480)[0] for az, el in [(best[1], best[2])] + [(a, 0) for a in range(0, 360, 45)] + [(0, 89), (0, -89), (0, -35)]]
        for i, l in enumerate(["best match %d %d" % best[1:]] + ["%d" % a for a in range(0, 360, 45)] + ["above", "below", "low"]): cv2.putText(im[i], l, (10, 28), 0, .8, 255, 2)
        g = cv2.resize(cv2.imread(OUT + "/given_%s.jpg" % r), (960, 960)); cv2.putText(g, name, (16, 50), 0, 1.5, (0, 0, 255), 3); cv2.imwrite(OUT + "/%s.jpg" % name, np.hstack([np.vstack([g, np.zeros((480, 960, 3), np.uint8)]), cv2.cvtColor(np.vstack([np.hstack(im[i:i + 4]) for i in (0, 4, 8)]), 8)]), [1, 90])
        rep[name] = dict(verts=len(tm.vertices), pieces=int(lab.max() + 1), largest=round(float(np.bincount(lab).max() / len(lab)), 4), size=[round(float(x), 3) for x in (v.amax(0) - v.amin(0))], outline=[round(best[0], 3), best[1], best[2]], seconds=round(time.time() - t)); print(name, json.dumps(rep[name]), flush=True); json.dump(rep, open(OUT + "/report.json", "w"), indent=1)
        if DRY: sys.exit("dry run done %.0f s" % (time.time() - t0))
print("ALL DONE %.0f s" % (time.time() - t0))
