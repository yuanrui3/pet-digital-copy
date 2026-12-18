"""Rendering-only checks on a trained Lab4D copy (work/pets/PROTOCOL_CAT.md, "Rendering-only checks on cat-c73's
trained copy"). No training, no change to the checkpoint or to Lab4D's code: the colour code and the learned
skinning correction are swapped in memory for one render at a time.

Each setting is a turntable frozen at one raw frame (the pose), drawn with one colour code for the whole turn.
  pose    raw frame id whose pose and cameras are used
  colour  "own", a raw frame id whose appearance code is used instead, or "sitmean" (mean code of frames SIT0..SIT1)
  skin    "on" or "off": off drops the learned correction to the skinning weights (plain Gaussian bones)

usage (from code/lab4d, on a GPU node):
  python -I render_checks.py OUT_DIR MODE --flagfile=logdir/RUN/opts.log --load_suffix latest
    MODE  dry              build the model on the CPU, check the hooks, list the settings, render nothing
          checks           the fixed list of settings, VIEWS views each (env VIEWS, default 16)
          final:P:C:S      one 48-frame turntable (the pipeline's own camera path) of pose P, colour C, skin S,
                           saved as OUT_DIR/turntable_final.mp4
  env: STAND (default 105), SIT (475), SIT_R (365), SIT_L (675), OTHERS ("45,75,135,165"), SIT0 (195), SIT1 (855)
Writes per setting OUT_DIR/NAME.npz (rgb, normal, xyz, depth, mask) and NAME_{rgb,normal,xyz}.jpg, plus
OUT_DIR/settings.json, and compare_{rgb,normal,xyz}.jpg (one row per setting: two left-side and four right-side views).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
OUT, MODE = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0]] + sys.argv[3:]

import cv2  # noqa: E402
import torch  # noqa: E402
from absl import app  # noqa: E402

import lab4d.render as lr  # noqa: E402  (defines the render flags)
from lab4d.config import get_config  # noqa: E402
from lab4d.dataloader import data_utils  # noqa: E402
from lab4d.engine.model import dvr_model  # noqa: E402
from lab4d.engine.trainer import Trainer  # noqa: E402

E = os.environ.get
STAND, SIT, SIT_R, SIT_L = int(E("STAND", 105)), int(E("SIT", 475)), int(E("SIT_R", 365)), int(E("SIT_L", 675))
OTHERS = [int(x) for x in E("OTHERS", "45,75,135,165").split(",") if x]
SIT0, SIT1 = int(E("SIT0", 195)), int(E("SIT1", 855))
VIEWS = int(E("VIEWS", 16))
RES = 256


def nearest(kept, t):
    return int(kept[np.argmin(np.abs(kept - t))])


def settings(kept):
    s, t = nearest(kept, STAND), nearest(kept, SIT)
    r, l = nearest(kept, SIT_R), nearest(kept, SIT_L)
    out = [("stand%d_own" % s, s, "own", "on")]
    out += [("stand%d_col%d" % (s, c), s, c, "on") for c in (t, r, l)]
    out += [("stand%d_colsitmean" % s, s, "sitmean", "on")]
    out += [("sit%d_own" % t, t, "own", "on"), ("sit%d_col%d" % (t, s), t, s, "on")]  # sit_own: baseline, same views
    for o in OTHERS:
        k = nearest(kept, o)
        if k != s:
            out += [("stand%d_own" % k, k, "own", "on"), ("stand%d_col%d" % (k, t), k, t, "on")]
    out += [("stand%d_own_skinoff" % s, s, "own", "off"), ("sit%d_own_skinoff" % t, t, "own", "off")]
    seen, uniq = set(), []
    for x in out:
        if x[0] not in seen:
            seen.add(x[0])
            uniq.append(x)
    return uniq


class Hooks:
    """Swap the colour code and the skinning correction in memory, and put them back."""

    def __init__(self, model, kept):
        self.fg = model.fields.field_params["fg"]
        self.ae = self.fg.appr_embedding
        self.sk = self.fg.warp.skinning_model
        self.kept = kept
        assert hasattr(self.sk, "delta_field"), "no learned skinning correction in this model"
        assert self.fg.dir_embedding.out_channels == 0, "this model's colour takes the view direction"

    def set(self, colour, skin):
        ae, orig = self.ae, type(self.ae).get_vals
        if colour == "sitmean":
            dev = next(ae.parameters()).device
            ids = torch.tensor([k for k in self.kept if SIT0 <= k <= SIT1], dtype=torch.long, device=dev)
            vec = orig(ae, ids).mean(0)
            ae.get_vals = lambda frame_id=None: vec.expand(tuple(frame_id.shape) + (vec.shape[-1],))
        elif colour != "own":
            ae.get_vals = lambda frame_id=None: orig(ae, torch.full_like(frame_id, int(colour)))
        if skin == "off":
            self.kept_delta = self.sk._modules.pop("delta_field")

    def clear(self):
        self.ae.__dict__.pop("get_vals", None)
        if hasattr(self, "kept_delta"):
            self.sk._modules["delta_field"] = self.kept_delta
            del self.kept_delta


def tile(imgs, cols):
    rows = [np.concatenate(imgs[i : i + cols], 1) for i in range(0, len(imgs), cols)]
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
    return np.concatenate(rows, 0)


def pictures(r, lo, hi):
    """rgb, surface direction and rest-space position as uint8 pictures, black outside the outline."""
    m = r["mask"].astype(np.float32)
    rgb = np.clip(r["rgb"], 0, 1)
    nrm = np.clip((r["normal"] + 1) / 2, 0, 1) * m
    xyz = np.clip((r["xyz"] - lo) / (hi - lo), 0, 1) * m
    return {k: (v * 255).astype(np.uint8) for k, v in (("rgb", rgb), ("normal", nrm), ("xyz", xyz))}


def label(img, text):
    img = np.ascontiguousarray(img)
    cv2.putText(img, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1, cv2.LINE_AA)
    return img


def main(_):
    opts = get_config()
    opts["logroot"] = [a for a in sys.argv if a.startswith("--flagfile=")][0].split("=")[1].rsplit("/", 2)[0]
    os.makedirs(OUT, exist_ok=True)
    dry = MODE == "dry"
    if dry:
        eval_dict = Trainer.construct_dataset_opts(opts, is_eval=True)
        data_info, _ = data_utils.get_data_info(data_utils.eval_loader(eval_dict))
        model = dvr_model(opts, data_info)
        path = "%s/%s-%s/ckpt_latest.pth" % (opts["logroot"], opts["seqname"], opts["logname"])
        states = torch.load(path, map_location="cpu", weights_only=True)["model"]
        states = {(k[7:] if k.startswith("module.") else k): v for k, v in states.items()}
        missing, extra = model.load_state_dict(states, strict=False)
        print("checkpoint on the CPU: %d tensors, %d missing, %d not used" % (len(states), len(missing), len(extra)))
        model.eval()
    else:
        model, data_info, _ = Trainer.construct_test_model(opts)
    fi = data_info["frame_info"]
    assert len(fi["frame_offset_raw"]) == 2, "one video expected"
    kept = np.asarray(fi["frame_mapping"])
    hooks = Hooks(model, kept)
    todo = settings(kept)
    print("kept frames %d (raw %d..%d); settings %d" % (len(kept), kept[0], kept[-1], len(todo)))
    for x in todo:
        print("  %-28s pose %4d colour %-8s skin %s" % x)
    with torch.no_grad():
        aabb = model.fields.get_aabb()["fg"].cpu().numpy()
        # hooks: the colour code really changes, and is put back
        dev = next(model.parameters()).device
        fid = torch.tensor([todo[0][1]], dtype=torch.long, device=dev)
        own = hooks.ae.get_vals(fid).clone()
        hooks.set(todo[1][2], "off")
        swapped, has_delta = hooks.ae.get_vals(fid).clone(), hasattr(hooks.sk, "delta_field")
        hooks.clear()
        back = hooks.ae.get_vals(fid)
        hooks.set("sitmean", "on")
        mean_shape = tuple(hooks.ae.get_vals(fid).shape)
        hooks.clear()
    d_swap, d_back = float((own - swapped).abs().max()), float((own - back).abs().max())
    print("colour code: channels %d, change under swap %.4f, after putting back %.6f; mean-code shape %s"
          % (own.shape[-1], d_swap, d_back, mean_shape))
    print("skinning correction: off -> present %s, back -> present %s" % (has_delta, hasattr(hooks.sk, "delta_field")))
    ok = d_swap > 1e-4 and d_back == 0 and not has_delta and hasattr(hooks.sk, "delta_field") and mean_shape == tuple(own.shape)
    print("HOOKS", "OK" if ok else "BROKEN")
    json.dump({"settings": todo, "kept": kept.tolist(), "aabb": aabb.tolist(), "views": VIEWS, "hooks_ok": bool(ok)},
              open(OUT + "/settings.json", "w"), indent=1)
    if not ok:
        sys.exit(3)
    if dry:
        return

    def turn(pose, n):
        o = dict(opts)
        o.update(freeze_id=int(pose), num_frames=n, viewpoint="rot-0-360", render_res=RES)
        batch, _ = lr.construct_batch_from_opts(o, model, data_info)
        r = lr.render_batch(model, batch)
        return {k: r[k].float().cpu().numpy() for k in ("rgb", "normal", "xyz", "depth", "mask") if k in r}

    if MODE.startswith("final:"):
        _, pose, colour, skin = MODE.split(":")
        hooks.set(colour, skin)
        r = turn(int(pose), 48)  # the pipeline's own path: 48 views, 0..360 degrees
        hooks.clear()
        from lab4d.utils.io import save_vid

        save_vid(OUT + "/turntable_final", (np.clip(r["rgb"], 0, 1) * 255).astype(np.uint8), fps=30, target_size=(640, 640))
        np.savez_compressed(OUT + "/turntable_final.npz", **{k: v.astype(np.float16) for k, v in r.items()})
        print("FINAL saved: pose %s colour %s skin %s" % (pose, colour, skin))
        return

    lo, hi = aabb[0], aabb[1]
    left = [int(round(VIEWS * a / 360.0)) % VIEWS for a in (67.5, 90)]
    right = [int(round(VIEWS * a / 360.0)) % VIEWS for a in (225, 247.5, 270, 292.5)]
    rows = {"rgb": [], "normal": [], "xyz": []}
    for name, pose, colour, skin in todo:
        hooks.set(colour, skin)
        r = turn(pose, VIEWS + 1)  # 0..360 in VIEWS steps; the last view repeats the first
        hooks.clear()
        r = {k: v[:VIEWS] for k, v in r.items()}
        np.savez_compressed("%s/%s.npz" % (OUT, name), **{k: v.astype(np.float16) for k, v in r.items()})
        pic = pictures(r, lo, hi)
        for k, v in pic.items():
            cv2.imwrite("%s/%s_%s.jpg" % (OUT, name, k), tile(list(v), 8)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows[k].append(label(np.concatenate([v[i] for i in left + right], 1), name))
        print("done", name, flush=True)
    for k, v in rows.items():
        cv2.imwrite("%s/compare_%s.jpg" % (OUT, k), np.concatenate(v, 0)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("CHECKS DONE: %d settings, %d views each" % (len(todo), VIEWS))


if __name__ == "__main__":
    app.run(main)
