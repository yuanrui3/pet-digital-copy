#!/bin/bash
# Checks the clip-preparation environment (env-prep) on the CPU: Lab4D's preparation code imports, and, when the
# files of dl_prep.sh are there, each helper model is built and its file loaded; the depth and feature models also
# run once on a blank picture. Nothing is fetched: a model whose file is missing is skipped and named.
# Called at the end of setup_prep.sh; can be run again by hand:  bash test_prep.sh
# Ends with PREP_TEST_DONE (everything ran), PREP_TEST_PARTIAL (some files not there yet) or PREP_TEST_FAIL.
D=${PETS_ROOT:-/scratch/CLUSTER/$USER/claude-pets}
export PATH=$D/env-prep/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME PYTHONPATH
export TORCH_HOME=$D/cache/torch FVCORE_CACHE=$D/cache/iopath MPLCONFIGDIR=$D/cache/mpl CUDA_VISIBLE_DEVICES=
cd $D/code/lab4d || { echo PREP_TEST_FAIL; exit 1; }
PETS=$D python - <<'PY'
import os, sys, traceback
import torch
D = os.environ["PETS"]
H = D + "/cache/torch/hub"
I = D + "/cache/iopath"
sys.path.insert(0, ".")
# as prep_clip.py does: Lab4D's package top would import its whole training side (which wants pysdf, not installed
# here) only to attach profiling labels, so an empty stand-in pointing at the same folder takes its place
import types
_pkg = types.ModuleType("lab4d"); _pkg.__path__ = [os.path.join(os.getcwd(), "lab4d")]; sys.modules["lab4d"] = _pkg
state = {"fail": 0, "skip": 0}
def step(name, needs, fn):
    missing = [p for p in needs if not os.path.exists(p)]
    if missing:
        state["skip"] += 1
        print("SKIPPED %s: not there yet: %s" % (name, ", ".join(os.path.basename(p.rstrip("/")) for p in missing)))
        return
    try:
        print("ok %s: %s" % (name, fn()))
    except Exception:
        state["fail"] += 1
        print("FAILED %s" % name)
        traceback.print_exc(limit=6, file=sys.stdout)
def code():
    from preprocess.scripts.extract_frames import extract_frames
    from preprocess.scripts.crop import extract_crop
    from preprocess.scripts.depth import extract_depth
    from preprocess.scripts.camera_registration import camera_registration
    from preprocess.scripts.tsdf_fusion import tsdf_fusion
    from preprocess.scripts.write_config import write_config
    from preprocess.scripts.extract_dinov2 import extract_dinov2
    from preprocess.third_party.vcnplus.compute_flow import compute_flow
    from preprocess.third_party.vcnplus.frame_filter import frame_filter
    return "preparation code imports"
def cameras_code():
    from preprocess.scripts.canonical_registration import canonical_registration
    return "camera code imports (detectron2, DensePose)"
def flow():
    # the flow model's own loader puts it on a GPU, so here its file is only opened and its code imported
    sys.path.insert(0, "preprocess/third_party/vcnplus")
    from models.VCNplus import VCN
    sd = torch.load("preprocess/third_party/vcnplus/vcn_rob.pth", map_location="cpu")
    return "flow code imports; its file holds %d tensors" % len(sd["state_dict"])
def depth():
    from PIL import Image
    zoe = torch.hub.load(H + "/isl-org_ZoeDepth_main", "ZoeD_NK", source="local", pretrained=True)
    d = zoe.infer_pil(Image.new("RGB", (640, 360), (120, 110, 100)))
    return "depth model ran, output %s" % (d.shape,)
def feats():
    m = torch.hub.load(H + "/facebookresearch_dinov2_main", "dinov2_vits14", source="local").eval()
    with torch.no_grad():
        f = m.forward_features(torch.zeros(1, 3, 224, 224))["x_norm_patchtokens"]
    return "feature model ran, output %s" % (tuple(f.shape),)
def pose():
    # as Lab4D's create_cse and ViewponitNet, but on the CPU (theirs put the models on a GPU)
    sys.path.insert(0, "preprocess/third_party")
    sys.path.insert(0, DT)
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from detectron2.checkpoint import DetectionCheckpointer
    from densepose import add_densepose_config
    import viewpoint.dp_viewpoint as V
    cfg = get_cfg()
    add_densepose_config(cfg)
    cfg.merge_from_file("preprocess/third_party/viewpoint/configs/cse/densepose_rcnn_R_50_FPN_soft_animals_CA_finetune_4k.yaml")
    cfg.MODEL.WEIGHTS = URL
    cfg.MODEL.DEVICE = "cpu"
    model = build_model(cfg)
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    v = V.ViewponitNet.__new__(V.ViewponitNet)
    torch.nn.Module.__init__(v)
    net = v.create_viewpoint_net(False)
    n = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in net.parameters())
    return "animal pose model and viewpoint network built and loaded, %.1f M numbers" % (n / 1e6)
URL = "https://dl.fbaipublicfiles.com/densepose/cse/densepose_rcnn_R_50_FPN_soft_animals_CA_finetune_4k/253498611/model_final_6d69b7.pkl"
C = I + "/densepose/cse/densepose_rcnn_R_50_FPN_soft_animals_CA_finetune_4k/253498611/model_final_6d69b7.pkl"
PHI = [I + "/densepose/data/cse/lbo/phi_%s_256.pkl" % a for a in ("cat_5001", "dog_5002", "sheep_5004", "horse_5004",
       "zebra_5002", "giraffe_5002", "elephant_5002", "cow_5002", "bear_4936")]
DT = "preprocess/third_party/detectron2/projects/DensePose"
step("code", [], code)
step("camera code", [DT], cameras_code)
step("flow", ["preprocess/third_party/vcnplus/vcn_rob.pth"], flow)
step("depth", [H + "/isl-org_ZoeDepth_main/hubconf.py", H + "/intel-isl_MiDaS_master/hubconf.py",
               H + "/checkpoints/ZoeD_M12_NK.pt"], depth)
step("features", [H + "/facebookresearch_dinov2_main/hubconf.py", H + "/checkpoints/dinov2_vits14_pretrain.pth"], feats)
step("pose", [DT, C, "preprocess/third_party/viewpoint/quad.pth", H + "/checkpoints/resnet18-f37072fd.pth"] + PHI, pose)
print("PREP_TEST_FAIL" if state["fail"] else ("PREP_TEST_PARTIAL" if state["skip"] else "PREP_TEST_DONE"))
PY
