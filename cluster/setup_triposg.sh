#!/bin/bash
# TripoSG (MIT) beside env-judge, for the image-to-3D test (work/pets/PROTOCOL_CAT.md, "Image-to-3D from cat D's standing
# frames"). Adds only a few plain packages in models/triposg/site (nothing in env-judge changes). Signed out of Hugging Face.
#   cd /scratch/CLUSTER/$USER/claude-pets && bash setup_triposg.sh > logs/setup_triposg.log 2>&1   -> TRIPOSG_DONE
D=${PETS_ROOT:-/scratch/CLUSTER/$USER/claude-pets}
trap 'echo "TRIPOSG_EXIT $? $(date)"' EXIT
set -u
unset PYTHONHOME PYTHONPATH HF_TOKEN HUGGING_FACE_HUB_TOKEN
export PYTHONNOUSERSITE=1 PIP_CACHE_DIR=$D/cache/pip HF_HOME=$D/cache/hf HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
PY=$D/env-judge/bin/python; M=$D/models/triposg; mkdir -p $M $D/code
[ -d $D/code/TripoSG/.git ] || git clone -q --depth 1 https://github.com/VAST-AI-Research/TripoSG.git $D/code/TripoSG || exit 2
echo "code $(git -C $D/code/TripoSG log --oneline -1)"
$PY - "$M/weights" <<'PY' &
import sys
from huggingface_hub import snapshot_download, HfApi
i = HfApi(token=False).model_info("VAST-AI/TripoSG", files_metadata=True)
p = snapshot_download("VAST-AI/TripoSG", revision=i.sha, local_dir=sys.argv[1], token=False, max_workers=6)
import os
bad = [s.rfilename for s in i.siblings if s.size and os.path.getsize(os.path.join(p, s.rfilename)) != s.size]
print("weights", i.sha, "wrong sizes:", bad); sys.exit(bool(bad))
PY
W=$!
$PY -m pip install -q --no-deps --only-binary :all: --target $M/site diffusers==0.32.2 importlib_metadata zipp jaxtyping \
  wadler-lindig typeguard einops trimesh scikit-image lazy-loader tifffile || exit 3
wait $W || exit 4
cd $D/code/TripoSG && PYTHONPATH=$M/site:$D/code/TripoSG:$D/code/TripoSG/scripts $PY - "$M/weights" <<'PY' || exit 5
import sys, torch, image_process
from triposg.pipelines.pipeline_triposg import TripoSGPipeline
p = TripoSGPipeline.from_pretrained(sys.argv[1], torch_dtype=torch.float16)
print("loads:", {k: type(v).__name__ for k, v in p.components.items()})
PY
echo "files added: $(find $M $D/code/TripoSG -type f | wc -l), $(du -sh $M | cut -f1)"
echo TRIPOSG_DONE
