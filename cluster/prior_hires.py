"""Shape-prior test (work/pets/PROTOCOL_CAT.md): is the prior's 2-leg count real or the 64-step grid? CPU only.
Extracts the prior's rest shape with the mean code at grids 64, 128 and 192 (level 0.005 as Lab4D's saved shapes,
and 0.0), counts legs with mesh_check.legs, and draws the cuts at 5, 8, 11, 14 % from above plus a side view.
usage (from code/lab4d): python -I prior_hires.py OUT_DIR [lab4d flags as for prior_dry_check.py]
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from absl import flags
from PIL import Image, ImageDraw

from lab4d.config import get_config
from lab4d.dataloader import data_utils
from lab4d.engine.model import dvr_model
from lab4d.engine.trainer import Trainer
from mesh_check import RES, legs


def picture(mesh, path, label):
    v = mesh.voxelized(mesh.extents.max() / RES).fill().matrix
    ax = 0 if v.shape[0] < v.shape[2] else 2
    side = v.any(axis=ax)
    side = side if ax == 0 else side.T
    bottom = np.nonzero(v.any(axis=(0, 2)))[0].max()
    length = max(v.shape[0], v.shape[2])
    tiles = [Image.fromarray((side * 220).astype(np.uint8)).convert("RGB")]
    for f in (0.05, 0.08, 0.11, 0.14):
        y = int(round(bottom - f * length))
        sl = v[:, y, :] if ax == 0 else v[:, y, :].T
        tiles.append(Image.fromarray((sl * 255).astype(np.uint8)).convert("RGB"))
    out = Image.new("RGB", (5 * 250, 270), (20, 20, 20))
    d = ImageDraw.Draw(out)
    for i, t in enumerate(tiles):
        t = t.resize((t.width * 2, t.height * 2), Image.NEAREST)
        t.thumbnail((240, 240))
        out.paste(t, (i * 250, 0))
        d.text((i * 250 + 4, 250), "side" if i == 0 else "cut at %d%%" % (5 + 3 * (i - 1)), fill=(255, 255, 0))
    d.text((4, 4), label, fill=(255, 255, 0))
    out.save(path)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    flags.FLAGS([sys.argv[0]] + sys.argv[2:])
    opts = get_config()
    eval_dict = Trainer.construct_dataset_opts(opts, is_eval=True)
    data_info, _ = data_utils.get_data_info(data_utils.eval_loader(eval_dict))
    model = dvr_model(opts, data_info)
    prior = torch.load(opts["prior_path"], map_location="cpu", weights_only=True)["model"]
    states, _ = Trainer.prior_states(model.state_dict(), prior)
    model.load_state_dict(states, strict=False)
    model.eval()
    field = model.fields.field_params["fg"]
    print("aabb", field.aabb.tolist(), flush=True)
    res = {}
    for grid, level in ((64, 0.005), (128, 0.005), (192, 0.005), (128, 0.0)):
        mesh = field.extract_canonical_mesh(grid_size=grid, level=level)
        piece = sorted(mesh.split(only_watertight=False), key=lambda c: -c.area)[0]
        n, counts = legs(piece)
        res["%d_%g" % (grid, level)] = dict(legs=n, slabs=counts, extents=[round(x, 4) for x in piece.extents])
        print("grid %d level %g: legs %d %s extents %s" % (grid, level, n, counts, np.round(piece.extents, 3)), flush=True)
        if level == 0.005 and grid in (64, 192):
            picture(piece, "%s/mean_grid%d.jpg" % (out, grid), "prior, mean code, grid %d: legs %d" % (grid, n))
    json.dump(res, open("%s/hires.json" % out, "w"), indent=1)


if __name__ == "__main__":
    main()
