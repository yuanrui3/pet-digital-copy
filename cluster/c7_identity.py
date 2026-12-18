"""Identity check for pictures of the page cat in another cat's coat (PROTOCOL_CAT.md, "Creator 7's cat, walking on
the page cat's body", check 3). The same tool as cat_identity.py: MegaDescriptor-L-384, template = mean of the cat's
used real frames (EXP_DIR/frames.npz), threshold = 99th percentile of the Oxford-IIIT Pet cats' similarity to it.

usage: python c7_identity.py EXP_DIR OUT_JSON NAME=DIR [NAME=DIR ...]
  each DIR holds c7_views.py's view_KK.png and mask_KK.png
"""
import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cat_identity as ci  # noqa: E402


def main():
    exp, out_json = sys.argv[1:3]
    sets = [a.split("=", 1) for a in sys.argv[3:]]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ci.load_model(device)
    fr = np.load(os.path.join(exp, "frames.npz"))
    used = fr["used"]
    template = ci.embed(model, [c for c in ci.cuts_of(fr, "real", used) if c is not None], device).mean(0)
    template /= np.linalg.norm(template)
    names, imp_emb = ci.other_cats(model, device)
    imp = imp_emb @ template
    thr = float(np.percentile(imp, 99))
    out = {"model": "MegaDescriptor-L-384", "template_frames": int(len(used)), "other_cats": len(names),
           "threshold_99th_percentile": thr, "device": device, "sets": {}}
    for name, d in sets:
        cuts = []
        for p in sorted(glob.glob(os.path.join(d, "view_*.png"))):
            img = np.asarray(Image.open(p).convert("RGB"))
            mask = np.asarray(Image.open(p.replace("view_", "mask_")).convert("L")) > 127
            cuts.append(ci.square_cut(img, mask))
        s = ci.sims(model, device, cuts, template)
        out["sets"][name] = dict(ci.summary(s, thr, imp), dir=d)
        print("%-14s accepted %d/%d, median similarity %.3f, per view %s" % (
            name, out["sets"][name]["accepted"], len(s), float(np.median(s)), " ".join("%.2f" % v for v in s)), flush=True)
    print("threshold %.3f (99th percentile of %d other cats); %d template frames; %s" % (thr, len(names), len(used), device), flush=True)
    with open(out_json, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
