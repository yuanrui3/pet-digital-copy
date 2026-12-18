"""Rule H of the held-shape start (work/pets/PROTOCOL_CAT.md, "Held-shape start"). CPU only, no training.
Builds the model a run would build (same flags and data), loads the start as the run would (Trainer.prior_states),
sets up the optimizer with the trainer's own optimizer_init, and checks the hold:
  H1  every body tensor (shape, skeleton rest, skinning) is held, and nothing else is: cameras, intrinsics, per-frame
      poses, coat, appearance codes, feature and visibility fields and the overall scale and sharpness stay trained;
  H2  hold_factor is 0 through the hold, rises to 1 over the ramp, and is 1 after;
  H3  one optimizer step with every gradient set to 1 leaves the held tensors unchanged and moves all others;
  H4  in the ramp the held groups' learning rate is scaled for that step only: after the scheduler's next step it
      equals an unheld group with the same base rate.
usage (from code/lab4d): python -I hold_dry_check.py OUT_JSON [lab4d flags, incl. --prior_path, --hold_rounds ...]
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import torch
from absl import flags

from lab4d.config import get_config
from lab4d.dataloader import data_utils
from lab4d.engine.model import dvr_model
from lab4d.engine.trainer import Trainer

BODY = ("fg.basefield.", "fg.sdf.", "articulation.rest_joints", "articulation.log_bone_len.",
        "articulation.logscale", "articulation.shift", "skinning_model.")
FREE = ("camera_mlp.", "intrinsics.", "articulation.linear_", "articulation.so3.", "articulation.time_embedding.",
        "colorfield.", "fg.rgb.", "appr_embedding.", "feature_field.", "vis_mlp.", "fg.logscale", "fg.logibeta",
        "fg.logsigma")


class Wrap(torch.nn.Module):  # the trainer sees the model inside DDP, as module.*
    def __init__(self, m):
        super().__init__()
        self.module = m


def main():
    out = sys.argv[1]
    flags.FLAGS([sys.argv[0]] + sys.argv[2:])
    opts = get_config()
    eval_dict = Trainer.construct_dataset_opts(opts, is_eval=True)
    evalloader = data_utils.eval_loader(eval_dict)
    data_info, _ = data_utils.get_data_info(evalloader)
    model = dvr_model(opts, data_info)
    if opts.get("prior_path", ""):
        prior = torch.load(opts["prior_path"], map_location="cpu", weights_only=True)["model"]
        extra = tuple(x for x in opts.get("prior_skip", "").split(",") if x)
        states, _ = Trainer.prior_states(model.state_dict(), prior, extra)
        model.load_state_dict(states, strict=False)
    t = Trainer.__new__(Trainer)
    t.opts, t.model = opts, Wrap(model)
    t.total_steps = opts["num_rounds"] * opts["iters_per_round"]
    t.optimizer_init(is_resumed=False)
    names = {id(p): n for n, p in t.model.named_parameters()}
    gname = [names[id(g["params"][0])] for g in t.optimizer.param_groups]
    held = [gname[i] for i in t.hold_idx]
    rep = {"groups": len(gname), "held": held}

    # H1
    body = [n for n in gname if any(b in n for b in BODY)]
    free = [n for n in gname if any(f in n for f in FREE)]
    rep["H1_body_not_held"] = [n for n in body if n not in held]
    rep["H1_free_but_held"] = [n for n in free if n in held]
    rep["H1_held_not_body"] = [n for n in held if n not in body]
    rep["H1"] = "PASS" if body and not (rep["H1_body_not_held"] or rep["H1_free_but_held"] or
                                        rep["H1_held_not_body"]) else "FAIL"

    # H2
    h, r, it = opts["hold_rounds"], opts["hold_ramp"], opts["iters_per_round"]
    pts = {"r0 i0": t.hold_factor(0, 0), "last held step": t.hold_factor(h - 1, it - 1),
           "first ramp step": t.hold_factor(h, 0), "last ramp step": t.hold_factor(h + r - 1, it - 1),
           "after ramp": t.hold_factor(h + r, 0), "mid ramp": t.hold_factor(h + r // 2, 0) if r else None}
    rep["H2_points"] = pts
    rep["H2"] = "PASS" if (pts["r0 i0"] == 0 and pts["last held step"] == 0 and 0 < pts["first ramp step"] <= 1.0 / it
                           and abs(pts["last ramp step"] - 1) < 1e-9 and pts["after ramp"] == 1) else "FAIL"

    # H3: one step inside the hold
    before = {n: p.detach().clone() for n, p in t.model.named_parameters()}
    for p in t.model.parameters():
        p.grad = torch.ones_like(p)
    t.apply_hold(0, 0)
    t.optimizer.step()
    t.scheduler.step()
    t.optimizer.zero_grad()
    moved = {n: bool((p.detach() - before[n]).abs().max() > 0) for n, p in t.model.named_parameters()
             if any(names[id(g["params"][0])] == n for g in t.optimizer.param_groups)}
    rep["H3_held_moved"] = [n for n in held if moved.get(n)]
    rep["H3_free_still"] = [n for n in gname if n not in held and not moved.get(n)]
    rep["H3"] = "PASS" if not rep["H3_held_moved"] and not rep["H3_free_still"] else "FAIL"

    # H4: in the ramp, the scaling lasts one step only
    ref = [i for i, n in enumerate(gname) if "colorfield." in n][0]
    hb = [i for i in t.hold_idx if "fg.basefield." in gname[i]][0]
    for _ in range(h * it):
        t.scheduler.step()
    for p in t.model.parameters():
        p.grad = torch.zeros_like(p)
    lr_ref = t.optimizer.param_groups[ref]["lr"]
    hf = t.apply_hold(h, 0)
    lr_scaled = t.optimizer.param_groups[hb]["lr"]
    t.scheduler.step()
    lr_after = (t.optimizer.param_groups[hb]["lr"], t.optimizer.param_groups[ref]["lr"])
    rep["H4"] = dict(factor=hf, ref_lr=lr_ref, scaled=lr_scaled, after=lr_after)
    rep["H4"]["verdict"] = "PASS" if (abs(lr_scaled - lr_ref * hf) < 1e-12 and lr_after[0] == lr_after[1]) else "FAIL"

    rep["RULE_H"] = "PASS" if all(v == "PASS" for v in (rep["H1"], rep["H2"], rep["H3"], rep["H4"]["verdict"])) \
        else "FAIL"
    json.dump(rep, open(out, "w"), indent=1)
    print("groups %d, held %d" % (len(gname), len(held)))
    for n in held:
        print("  held:", n)
    for k in ("H1_body_not_held", "H1_free_but_held", "H1_held_not_body", "H3_held_moved", "H3_free_still"):
        print("%s: %s" % (k, rep[k][:8]))
    print("H1", rep["H1"], "| H2", rep["H2"], pts, "| H3", rep["H3"], "| H4", rep["H4"])
    print("RULE H", rep["RULE_H"])


if __name__ == "__main__":
    main()
