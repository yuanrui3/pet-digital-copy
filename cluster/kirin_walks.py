"""Kirin's cat walk, skeleton only (work/pets/PROTOCOL_CAT.md): the fixed prompts and seeds through Kirin's text-only
model, saved as 34 joint positions per frame at Kirin's 20 frames a second (y up), plus the model's raw 407-number
frames (the last 4 are its own foot-contact guesses: front left, front right, hind left, hind right).
It imports only Kirin's model, diffusion and feature code (not its plotting or video modules), so it runs in
env-judge without installs. The sampling copies Kirin's generate.py: classifier-free guidance at 2.5, 50 steps, the
text encoded once, features un-normalised with the model's Mean/Std, then recover_from_ric.
usage: python kirin_walks.py KIRIN_CODE MODEL_DIR BERT_DIR OUT.npz"""
import json
import os
import sys
import time
from types import SimpleNamespace

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np  # noqa: E402
import torch  # noqa: E402

code, mdir, bert_dir, out = sys.argv[1:5]
sys.path.insert(0, os.path.join(code, "motion_generation"))
import model.mdm as mdm_mod  # noqa: E402
from model.BERT.BERT_encoder import load_bert  # noqa: E402

mdm_mod.load_bert = lambda _path: load_bert(bert_dir)   # the model names the hub copy; use the downloaded one
from utils.model_util import create_model_and_diffusion, load_saved_model  # noqa: E402
from data_loaders.tensors import collate  # noqa: E402
from data_loaders.humanml.scripts.motion_process import recover_from_ric  # noqa: E402
from utils.fixseed import fixseed  # noqa: E402

PROMPTS = ["a cat walks forward", "a cat walks slowly across the room", "a cat walks forward at a steady pace"]
SEEDS = list(range(10))
if os.environ.get("KIRIN_PROMPTS"):   # pipeline diagnostics only (never scored): other prompts and seeds
    PROMPTS = os.environ["KIRIN_PROMPTS"].split("|")
    SEEDS = [int(s) for s in os.environ.get("KIRIN_SEEDS", "0,1,2").split(",")]
FPS, SECONDS, GUIDANCE, NJ = 20, 6.0, 2.5, 34
T = int(SECONDS * FPS)

args = SimpleNamespace(**json.load(open(os.path.join(mdir, "args.json"))))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, diffusion = create_model_and_diffusion(args, None)
load_saved_model(model, os.path.join(mdir, "model.pt"), use_avg=args.use_ema)
if getattr(args, "image_condition", False):   # the text+image model, run with text only (generate.py --no_image)
    model.cond_mode = "text"
model.to(dev).eval()
mean = torch.from_numpy(np.load(os.path.join(mdir, "Mean.npy"))).float()
std = torch.from_numpy(np.load(os.path.join(mdir, "Std.npy"))).float()
print("device", dev, "cond_mode", model.cond_mode, "njoints", model.njoints, "frames", T, flush=True)


class CFG(torch.nn.Module):
    """Kirin's ClassifierFreeSampleModel (utils/sampler_util.py), without that module's other imports."""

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


cfg = CFG(model).eval()
# K0: at diffusion step 0 a working denoiser follows its input (fed noise over 60 frames: correlation >= 0.3 and an
# output spread over time at least a fifth of the input's)
with torch.no_grad():
    torch.manual_seed(0)
    _, mk0 = collate([{"inp": torch.zeros(60), "tokens": None, "lengths": 60, "text": PROMPTS[0]}])
    y0 = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in mk0["y"].items()}
    y0["text_embed"] = model.encode_text(y0["text"])
    xin = torch.randn(1, model.njoints, model.nfeats, 60, device=dev)
    o0 = model(xin, torch.zeros(1, dtype=torch.long, device=dev), y0)
    k0 = torch.corrcoef(torch.stack([xin.flatten(), o0.flatten()]))[0, 1].item()
    print("K0 step-0 input test: correlation %.3f, output spread over time %.3f (input %.3f), cond_mode %s" % (
        k0, o0.std(-1).mean().item(), xin.std(-1).mean().item(), model.cond_mode), flush=True)
k0_spread = o0.std(-1).mean().item() / xin.std(-1).mean().item()
if (k0 < 0.3 or k0_spread < 0.2) and not os.environ.get("KIRIN_PROMPTS"):
    print("KIRIN_K0_FAIL", flush=True)
    if os.environ.get("KIRIN_K0_OVERRIDE") == "1":   # the user's "Generate anyway" (2026-11-30), outside the stop rule
        print("K0 OVERRIDDEN by the user's word: generating anyway, outside the stop rule", flush=True)
    else:
        sys.exit(3)
joints, feats, meta = [], [], []
t0 = time.time()
with torch.no_grad():
    for pi, prompt in enumerate(PROMPTS):
        for seed in SEEDS:
            fixseed(seed)
            _, mk = collate([{"inp": torch.zeros(T), "tokens": None, "lengths": T, "text": prompt}])
            y = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in mk["y"].items()}
            y["scale"] = torch.ones(1, device=dev) * GUIDANCE
            y["text_embed"] = model.encode_text(y["text"])
            s = diffusion.p_sample_loop(cfg, (1, model.njoints, model.nfeats, T), clip_denoised=False,
                                        model_kwargs={"y": y}, skip_timesteps=0, init_image=None, progress=False,
                                        dump_steps=None, noise=None, const_noise=False)
            f = s.cpu().permute(0, 2, 3, 1).float() * std + mean          # (1, 1, T, 407)
            j = recover_from_ric(f, NJ)                                    # (1, 1, T, 34, 3)
            joints.append(j[0, 0].numpy().astype(np.float32))
            feats.append(f[0, 0].numpy().astype(np.float32))
            meta.append((pi, seed))
            print("prompt %d seed %d done, %.0f s" % (pi, seed, time.time() - t0), flush=True)
np.savez_compressed(out, joints=np.stack(joints), feats=np.stack(feats), prompt_idx=np.array([m[0] for m in meta]),
                    seed=np.array([m[1] for m in meta]), prompts=np.array(PROMPTS), fps=FPS, guidance=GUIDANCE)
print("KIRIN_WALKS_DONE", out, np.stack(joints).shape, "%.0f s" % (time.time() - t0), flush=True)
