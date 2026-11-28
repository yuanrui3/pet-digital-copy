"""Bake the re-rigged cat's points (cat frame, every 30 Hz step) for the before/after video of one walk
(PROTOCOL_CAT.md, "The re-rig, restarted", R7), for the local preview's bake hook (rerig/bake_hook.js).
usage: python bake.py WALK T0 T1 OUT_DIR   (WALK: index among the dense free walks; T0..T1: frames at 0.1 s)
Writes OUT_DIR/rerig_bake.bin (float16 body then graft points per step) and rerig_bake.json."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rig  # noqa: E402

wi, t0, t1, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
D = rig.dense()
steps = D["start"][wi] + np.arange(t0 * 3, t1 * 3 + 3)
X25, Xg25, Told = rig.v25(steps)
Tn, Xn, Xgn, info = rig.pose(steps, fit_from=(X25, Xg25, Told))
buf = np.concatenate([Xn, Xgn], 1).astype(np.float16)
buf.tofile(os.path.join(out, "rerig_bake.bin"))
json.dump({"base": int(D["base"][wi]), "t0": t0, "steps": len(steps), "body": int(Xn.shape[1]), "graft": int(Xgn.shape[1]),
           "stretched_share_per_leg": info["stretched"]}, open(os.path.join(out, "rerig_bake.json"), "w"))
print("baked", len(steps), "steps;", buf.nbytes / 1e6, "MB; base", int(D["base"][wi]))
