"""Is the saved body shape (NNN-fg-proxy.obj) the body, or the body trimmed by the visibility network?
(work/pets/PROTOCOL_CAT.md, after step A of the held-shape start.) CPU only.
Lab4D's proxy mesh is marching cubes on the shape network's signed distance, masked by vis_mlp > 0 (a network that
learns which regions the footage saw). This rebuilds the model, loads each checkpoint, extracts the mesh as Lab4D
does (grid 64, level 0.005, box extended 50 %) with and without the visibility mask, and counts legs (mesh_check).
It also reports how much the shape tensors and the visibility network moved since the first checkpoint given.
usage (from code/lab4d): python -I vis_check.py OUT_JSON CKPT[,CKPT...] [lab4d flags: --seqname ... --fg_motion ...]
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from absl import flags

from lab4d.config import get_config
from lab4d.dataloader import data_utils
from lab4d.engine.model import dvr_model
from lab4d.engine.trainer import Trainer
from mesh_check import legs

SHAPE = ("fg.basefield.", "fg.sdf.")
VIS = ("fg.vis_mlp.",)


def strip(sd):
    return {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}


def moved(a, b, parts):
    d = [float((a[k].float() - b[k].float()).abs().max()) for k in a if any(p in k for p in parts) and k in b]
    return max(d) if d else None


def main():
    out, ckpts = sys.argv[1], sys.argv[2].split(",")
    flags.FLAGS([sys.argv[0]] + sys.argv[3:])
    opts = get_config()
    eval_dict = Trainer.construct_dataset_opts(opts, is_eval=True)
    data_info, _ = data_utils.get_data_info(data_utils.eval_loader(eval_dict))
    model = dvr_model(opts, data_info)
    res, first = {}, None
    for c in ckpts:
        sd = strip(torch.load(c, map_location="cpu", weights_only=True)["model"])
        first = first or sd
        missing, unexpected = model.load_state_dict(sd, strict=False)
        model.eval()
        field = model.fields.field_params["fg"]
        r = dict(shape_moved=moved(sd, first, SHAPE), vis_moved=moved(sd, first, VIS),
                 aabb=[[round(x, 3) for x in row] for row in field.aabb.tolist()], missing=len(missing))
        for use_vis in (True, False):
            mesh = field.extract_canonical_mesh(grid_size=64, level=0.005, use_visibility=use_vis)
            if mesh is None or len(mesh.vertices) == 0:
                r["vis" if use_vis else "novis"] = None
                continue
            piece = sorted(mesh.split(only_watertight=False), key=lambda m: -m.area)[0]
            n, counts = legs(piece)
            r["vis" if use_vis else "novis"] = dict(legs=n, slabs=counts, extents=[round(x, 3) for x in piece.extents])
        res[c] = r
        print("%-70s shape moved %s, vis moved %s | with mask: %s | without: %s" % (
            "/".join(c.split("/")[-2:]), r["shape_moved"], r["vis_moved"],
            r["vis"] and (r["vis"]["legs"], r["vis"]["slabs"]), r["novis"] and (r["novis"]["legs"], r["novis"]["slabs"])),
            flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
