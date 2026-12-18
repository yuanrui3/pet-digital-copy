"""Identity check, hard negative (work/pets/PROTOCOL_CAT.md, "Shape-prior run from the Body tab cat"): does the
identity check (cat_identity.py: MegaDescriptor-L-384, template = mean of the copy's used real frames, threshold =
99th percentile of the Oxford-IIIT Pet cats) accept real frames of ANOTHER cat with a similar coat?
Rule (set before running): the identity check counts as informative for the copy only if at most 10% of the other
cat's frames are accepted.
usage: python -I identity_negative.py EXP_DIR OTHER_SEQ OUT_JSON [MAX_FRAMES]
  EXP_DIR    a scored run of the copy (frames.npz from cat_eval.py)
  OTHER_SEQ  a Lab4D sequence of the other cat (database/processed/{JPEGImages,Annotations}/Full-Resolution/OTHER_SEQ)
"""
import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cat_identity import D, cuts_of, embed, load_model, other_cats, sims, square_cut, summary


def main():
    exp, other, out = sys.argv[1:4]
    most = int(sys.argv[4]) if len(sys.argv) > 4 else 40
    torch.set_num_threads(int(os.environ.get("THREADS", "8")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device)
    fr = np.load(os.path.join(exp, "frames.npz"))
    template = embed(model, [c for c in cuts_of(fr, "real", fr["used"]) if c is not None], device).mean(0)
    template /= np.linalg.norm(template)
    names, imp_emb = other_cats(model, device)
    imp = imp_emb @ template
    thr = float(np.percentile(imp, 99))
    root = os.path.join(D, "code/lab4d/database/processed")
    jpgs = sorted(glob.glob(os.path.join(root, "JPEGImages/Full-Resolution", other, "[0-9]*.jpg")))
    pick = [jpgs[i] for i in np.linspace(0, len(jpgs) - 1, min(most, len(jpgs))).astype(int)]
    cuts = []
    for j in pick:
        m = np.load(os.path.join(root, "Annotations/Full-Resolution", other, os.path.basename(j)[:-4] + ".npy"))
        img = np.asarray(Image.open(j).convert("RGB"))
        mask = m > 0
        if mask.shape != img.shape[:2]:
            mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(img.shape[1::-1])) > 127
        cuts.append(square_cut(img, mask))
    res = {
        "copy": exp,
        "other_cat": other,
        "threshold_99th_percentile": thr,
        "other_cat_real": summary(sims(model, device, cuts, template), thr, imp),
    }
    res["rule"] = "PASS" if res["other_cat_real"]["accepted_share"] <= 0.1 else "FAIL"
    json.dump(res, open(out, "w"), indent=1)
    print("threshold %.3f; other cat %s: accepted %d/%d, median similarity %.3f; rule %s" % (
        thr, other, res["other_cat_real"]["accepted"], res["other_cat_real"]["frames"],
        res["other_cat_real"]["median_similarity"], res["rule"]))


if __name__ == "__main__":
    main()
