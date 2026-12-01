"""Kirin's cat walk, skeleton only: why the generated motion is frozen (pipeline diagnostics, never scored).
Prints the checkpoint's contents, the model's raw (normalised) output spread for 120 and 60 frames, with and without
the text, and how much the denoiser's first prediction changes with the text.
usage: python kirin_debug.py KIRIN_CODE MODEL_DIR BERT_DIR"""
import json
import os
import sys
from types import SimpleNamespace

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np  # noqa: E402
import torch  # noqa: E402

code, mdir, bert_dir = sys.argv[1:4]
sys.path.insert(0, os.path.join(code, "motion_generation"))
import model.mdm as mdm_mod  # noqa: E402
from model.BERT.BERT_encoder import load_bert  # noqa: E402

mdm_mod.load_bert = lambda _path: load_bert(bert_dir)
from utils.model_util import create_model_and_diffusion, load_saved_model  # noqa: E402
from data_loaders.tensors import collate  # noqa: E402
from utils.fixseed import fixseed  # noqa: E402

sd = torch.load(os.path.join(mdir, "model.pt"), map_location="cpu")
print("checkpoint:", type(sd).__name__, "keys", len(sd), "top keys", list(sd.keys())[:6])
if isinstance(sd, dict) and "model" in sd:
    print("  has 'model'", "model_avg" in sd)
inner = sd.get("model", sd) if isinstance(sd, dict) else sd
norms = {k: float(v.float().norm()) for k, v in inner.items() if torch.is_tensor(v) and v.dim() > 1}
print("  weight tensors", len(norms), "first few norms", [(k, round(n, 2)) for k, n in list(norms.items())[:4]])
print("  output layer:", [(k, round(n, 3)) for k, n in norms.items() if "output" in k or "poseFinal" in k][:4])

args = SimpleNamespace(**json.load(open(os.path.join(mdir, "args.json"))))
model, diffusion = create_model_and_diffusion(args, None)
load_saved_model(model, os.path.join(mdir, "model.pt"), use_avg=args.use_ema)
model.eval()
mean = np.load(os.path.join(mdir, "Mean.npy")); std = np.load(os.path.join(mdir, "Std.npy"))
groups = {"root": slice(0, 4), "ric": slice(4, 103), "rot": slice(103, 301), "vel": slice(301, 403), "contact": slice(403, 407)}
print("Std by group (median):", {g: round(float(np.median(std[s])), 4) for g, s in groups.items()})


def kw(prompt, T, scale=2.5):
    _, mk = collate([{"inp": torch.zeros(T), "tokens": None, "lengths": T, "text": prompt}])
    y = dict(mk["y"])
    y["scale"] = torch.ones(1) * scale
    y["text_embed"] = model.encode_text(y["text"])
    return y


class CFG(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, t, y=None):
        yu = dict(y)
        yu["uncond"] = True
        out, out_u = self.m(x, t, y), self.m(x, t, yu)
        return out_u + y["scale"].view(-1, 1, 1, 1) * (out - out_u)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.m, name)


with torch.no_grad():
    for T in (120, 60):
        for prompt in ("a horse rears up on its hind legs", "a cat walks forward"):
            fixseed(0)
            y = kw(prompt, T)
            s = diffusion.p_sample_loop(CFG(model), (1, model.njoints, model.nfeats, T), clip_denoised=False,
                                        model_kwargs={"y": y}, skip_timesteps=0, init_image=None, progress=False,
                                        dump_steps=None, noise=None, const_noise=False)
            x = s[0, :, 0].numpy()            # (407, T), normalised
            print("T=%d %-36s normalised: overall std %.3f; std over time by group %s" % (
                T, prompt, x.std(), {g: round(float(x[sl].std(1).mean()), 3) for g, sl in groups.items()}))
        # the denoiser's first x0 guess from pure noise, with and without the text
        fixseed(1)
        xt = torch.randn(1, model.njoints, model.nfeats, T)
        t = torch.full((1,), 49, dtype=torch.long)
        y = kw("a horse rears up on its hind legs", T)
        a = model(xt, t, y)
        yu = dict(y); yu["uncond"] = True
        b = model(xt, t, yu)
        print("T=%d denoiser at t=49: output std %.3f (uncond %.3f); text changes it by %.3f (rms)" % (
            T, a.std().item(), b.std().item(), (a - b).pow(2).mean().sqrt().item()))
print("KIRIN_DEBUG_DONE")
