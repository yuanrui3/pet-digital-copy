"""Shape-prior test (work/pets/PROTOCOL_CAT.md): leg count of the category prior's rest shape for its mean code and
for each of its cats' own codes. CPU only. Builds the run's model as prior_dry_check.py does, loads the prior, then
for each code puts it in the (single) shape and visibility codes and extracts the rest shape the way Lab4D saves it
each round (marching cubes, grid 64, level 0.005), and counts legs with mesh_check.legs.
usage (from code/lab4d): python -I prior_codes.py OUT_DIR [lab4d flags as for prior_dry_check.py]
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from absl import flags

from lab4d.config import get_config
from lab4d.dataloader import data_utils
from lab4d.engine.model import dvr_model
from lab4d.engine.trainer import Trainer
from mesh_check import legs

SHAPE_CODES = ("basefield.inst_embedding.mapping.weight", "vis_mlp.basefield.inst_embedding.mapping.weight")


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    flags.FLAGS([sys.argv[0]] + sys.argv[2:])
    opts = get_config()
    eval_dict = Trainer.construct_dataset_opts(opts, is_eval=True)
    data_info, _ = data_utils.get_data_info(data_utils.eval_loader(eval_dict))
    model = dvr_model(opts, data_info)
    prior = torch.load(opts["prior_path"], map_location="cpu", weights_only=True)["model"]
    prior = {k.replace("module.", ""): v for k, v in prior.items()}
    states, _ = Trainer.prior_states(model.state_dict(), prior)
    model.load_state_dict(states, strict=False)
    model.eval()
    field = model.fields.field_params["fg"]
    own = dict(model.named_parameters())
    names = [n for n in own if n.endswith(SHAPE_CODES)]
    assert len(names) == 2, names
    num = prior[names[0]].shape[0]
    res = {}
    for k in ["mean"] + list(range(num)):
        with torch.no_grad():
            for n in names:
                p = prior[n]
                own[n].copy_(p.mean(0, keepdim=True) if k == "mean" else p[k : k + 1])
        mesh = field.extract_canonical_mesh(grid_size=64, level=0.005)
        if mesh is None or len(mesh.vertices) == 0:
            res[str(k)] = dict(legs=None)
            print(k, "no mesh", flush=True)
            continue
        pieces = sorted(mesh.split(only_watertight=False), key=lambda c: -c.area)
        n, counts = legs(pieces[0])
        res[str(k)] = dict(legs=n, slabs=counts, other_pieces=len(pieces) - 1, extents=[round(x, 4) for x in pieces[0].extents])
        pieces[0].export("%s/code_%s.obj" % (out, k))
        print(k, n, counts, flush=True)
    json.dump(res, open("%s/legs.json" % out, "w"), indent=1)
    vals = [v["legs"] for k, v in res.items() if k != "mean" and v["legs"] is not None]
    print("mean code: %s; cats with 3 or more legs: %d of %d" % (res["mean"]["legs"], sum(x >= 3 for x in vals), len(vals)))


if __name__ == "__main__":
    main()
