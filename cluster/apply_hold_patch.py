"""Add --hold_rounds / --hold_ramp / --hold_params to the cluster's Lab4D (work/pets/PROTOCOL_CAT.md, "Held-shape
start"). Run from code/lab4d. Refuses to run twice; every anchor must be found exactly once."""
import sys

CFG = "lab4d/config.py"
TRN = "lab4d/engine/trainer.py"

cfg_anchor = '''        "comma-separated name parts of further tensors not taken from --prior_path, e.g. colorfield.,fg.rgb.",
    )
'''
cfg_add = '''    flags.DEFINE_integer(
        "hold_rounds",
        0,
        "rounds at the start in which the body (--hold_params) is not trained, so cameras and poses settle onto it",
    )
    flags.DEFINE_integer("hold_ramp", 2, "rounds after the hold over which the body's learning rate rises from 0")
    flags.DEFINE_string(
        "hold_params",
        "fg.basefield.,fg.sdf.,articulation.rest_joints,articulation.log_bone_len.,articulation.logscale,"
        "articulation.shift,skinning_model.",
        "comma-separated name parts of the tensors held still by --hold_rounds",
    )
'''

opt_anchor = '''            weight_decay=1e-4,
        )
'''
opt_add = '''        # --hold_rounds: optimizer groups of the body, held still at the start (see apply_hold)
        names = {id(p): n for n, p in self.model.named_parameters()}
        hold = [h for h in opts.get("hold_params", "").split(",") if h]
        self.hold_idx = []
        if opts.get("hold_rounds", 0) > 0:
            for gi, g in enumerate(self.optimizer.param_groups):
                if any(h in names[id(g["params"][0])] for h in hold):
                    self.hold_idx.append(gi)
            if get_local_rank() == 0:
                print("hold: %d of %d groups for %d rounds, then a %d-round ramp" % (
                    len(self.hold_idx), len(self.optimizer.param_groups), opts["hold_rounds"], opts["hold_ramp"]))
'''

step_anchor = '''            # self.print_sum_params()

            self.check_grad()
'''
step_new = '''            # self.print_sum_params()

            self.apply_hold(round_count, i)
            self.check_grad()
'''

meth_anchor = '''    def train_one_round(self, round_count):
'''
meth_add = '''    def hold_factor(self, round_count, i):
        """Learning-rate factor of the held body at step i of a round: 0 during --hold_rounds, then a linear ramp
        over --hold_ramp rounds, then 1"""
        h = self.opts.get("hold_rounds", 0)
        if not getattr(self, "hold_idx", None) or round_count >= h + self.opts.get("hold_ramp", 0):
            return 1.0
        if round_count < h:
            return 0.0
        done = (round_count - h) * self.opts["iters_per_round"] + i + 1
        return done / float(self.opts["hold_ramp"] * self.opts["iters_per_round"])

    def apply_hold(self, round_count, i):
        """--hold_rounds: drop the held body's gradients during the hold (no update, no weight decay, not in the
        gradient clipping), scale its learning rate during the ramp (the scheduler sets it afresh every step)"""
        hf = self.hold_factor(round_count, i)
        if hf >= 1.0:
            return hf
        for gi in self.hold_idx:
            g = self.optimizer.param_groups[gi]
            if hf == 0.0:
                for p in g["params"]:
                    p.grad = None
            else:
                g["lr"] = g["lr"] * hf
        return hf

'''


def edit(path, pairs):
    s = open(path).read()
    if "hold_rounds" in s:
        print("%s already has hold_rounds: left as it is" % path)
        return
    for old, new in pairs:
        if s.count(old) != 1:
            sys.exit("%s: anchor found %d times: %r" % (path, s.count(old), old[:60]))
        s = s.replace(old, new)
    open(path, "w").write(s)
    print("patched", path)


edit(CFG, [(cfg_anchor, cfg_anchor + cfg_add)])
edit(TRN, [(opt_anchor, opt_anchor + opt_add), (step_anchor, step_new), (meth_anchor, meth_add + meth_anchor)])
