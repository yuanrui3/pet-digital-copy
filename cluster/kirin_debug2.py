"""Kirin's cat walk, skeleton only: does Kirin's denoiser use its per-frame input at all? (diagnostic, never scored)
At diffusion step 0 (almost no noise) a working denoiser returns roughly its input; we feed it inputs that change
over time and see whether its output does. usage: python kirin_debug2.py KIRIN_CODE MODEL_DIR BERT_DIR"""
import json
import os
import sys
from types import SimpleNamespace

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch  # noqa: E402

code, mdir, bert_dir = sys.argv[1:4]
sys.path.insert(0, os.path.join(code, "motion_generation"))
import model.mdm as mdm_mod  # noqa: E402
from model.BERT.BERT_encoder import load_bert  # noqa: E402

mdm_mod.load_bert = lambda _path: load_bert(bert_dir)
from utils.model_util import create_model_and_diffusion, load_saved_model  # noqa: E402
from data_loaders.tensors import collate  # noqa: E402

args = SimpleNamespace(**json.load(open(os.path.join(mdir, "args.json"))))
model, diffusion = create_model_and_diffusion(args, None)
load_saved_model(model, os.path.join(mdir, "model.pt"), use_avg=args.use_ema)
if getattr(args, "image_condition", False):   # the text+image model, run with text only (generate.py --no_image)
    model.cond_mode = "text"
model.eval()
T = 60
_, mk = collate([{"inp": torch.zeros(T), "tokens": None, "lengths": T, "text": "a cat walks forward"}])
y = dict(mk["y"])
y["text_embed"] = model.encode_text(y["text"])
torch.manual_seed(0)
tt = torch.arange(T).float()
inputs = {"noise": torch.randn(1, 407, 1, T),
          "slow wave": torch.sin(2 * 3.1416 * tt / 30)[None, None, None].repeat(1, 407, 1, 1) * torch.randn(1, 407, 1, 1)}
with torch.no_grad():
    for name, x in inputs.items():
        for step in (0, 10, 49):
            t = torch.full((1,), step, dtype=torch.long)
            out = model(x, diffusion._scale_timesteps(t) if hasattr(diffusion, "_scale_timesteps") else t, y)
            print("%-9s step %2d: input std over time %.3f -> output std over time %.4f; output vs input corr %.3f" % (
                name, step, x.std(-1).mean().item(), out.std(-1).mean().item(),
                torch.corrcoef(torch.stack([x.flatten(), out.flatten()]))[0, 1].item()))
print("KIRIN_DEBUG2_DONE")
