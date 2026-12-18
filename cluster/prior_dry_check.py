"""Rule L of the shape-prior test (work/pets/PROTOCOL_CAT.md, "Shape-prior test"). CPU only, no training.
Builds the Lab4D model a run would build (same flags, same data) and checks which tensors of the category
checkpoint (--prior_path) load into it, using the trainer's own Trainer.prior_states.
Rule L passes if every shape, colour, skeleton, skinning and soft-bending tensor of the model is loaded or set to
the prior's mean code.
usage (from code/lab4d): python -I prior_dry_check.py OUT_JSON --seqname ... --fg_motion ... --prior_path ... [lab4d flags]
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

CORE = (
    "basefield.",
    "fg.sdf.",
    "colorfield.",
    "fg.rgb.",
    "fg.logibeta",
    "fg.logscale",
    "fg.logsigma",
    "articulation.rest_joints",
    "articulation.log_bone_len",
    "articulation.logscale",
    "articulation.shift",
    "skinning_model.",
    "post_warp.",
)


def main():
    out = sys.argv[1]
    flags.FLAGS([sys.argv[0]] + sys.argv[2:])
    opts = get_config()
    eval_dict = Trainer.construct_dataset_opts(opts, is_eval=True)
    evalloader = data_utils.eval_loader(eval_dict)
    data_info, _ = data_utils.get_data_info(evalloader)
    model = dvr_model(opts, data_info)
    own = model.state_dict()
    prior = torch.load(opts["prior_path"], map_location="cpu", weights_only=True)["model"]
    extra = tuple(x for x in opts.get("prior_skip", "").split(",") if x)
    states, report = Trainer.prior_states(own, prior, extra)
    model.load_state_dict(states, strict=False)
    core = [k for k in own if any(c in k for c in CORE) and not any(s in k for s in Trainer.PRIOR_SKIP + extra)]
    ok = set(report["loaded"]) | set(report["mean_code"])
    core_bad = [k for k in core if k not in ok]
    report["core"] = core
    report["core_not_loaded"] = core_bad
    report["rule_L"] = "PASS" if core and not core_bad else "FAIL"
    json.dump(report, open(out, "w"), indent=1)
    for k in ("loaded", "mean_code", "skipped_by_rule", "shape_mismatch", "not_in_prior", "prior_not_used"):
        print("%-16s %d" % (k, len(report[k])))
    for k in ("mean_code", "shape_mismatch", "not_in_prior"):
        for n in report[k]:
            print("  %s: %s" % (k, n))
    print("prior not used (first 12):", report["prior_not_used"][:12])
    print("core tensors %d, not loaded %d: %s" % (len(core), len(core_bad), core_bad[:10]))
    print("RULE L", report["rule_L"])


if __name__ == "__main__":
    main()
