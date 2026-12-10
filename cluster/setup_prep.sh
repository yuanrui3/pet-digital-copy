#!/bin/bash
# Builds the environment that prepares a new clip for Lab4D (work/pets/PROTOCOL_CAT.md, "The creators' existing
# videos: screen and pilot plan"): Python 3.10, torch 2.4.1 for CUDA 12.1 (as env-lab4d), timm 0.6.12 (ZoeDepth's
# own pin), Pillow 9.5 (detectron2 at Lab4D's pin uses a name Pillow 10 removed), detectron2 built from Lab4D's
# linked folder, and Lab4D's small CUDA extension.
# It installs third-party code, so a person starts it, not the agent. CPU only; run it on a login node:
#   cd /scratch/CLUSTER/$USER/claude-pets && bash setup_prep.sh > logs/setup_prep.log 2>&1
# The last lines of the log say how it ended: PREP_ENV_DONE, then PREP_ENV_EXIT with the exit code.
# The other environments (env, env-lab4d, env-a2s, env-judge, env-puppeteer) are not touched.
D=${PETS_ROOT:-/scratch/CLUSTER/$USER/claude-pets}
trap 'echo "PREP_ENV_EXIT $? $(date)"' EXIT
type module >/dev/null 2>&1 || source /etc/profile  # a non-interactive SSH shell has no module command
module load conda/2026.03 2>/dev/null || module load conda || { echo "no conda module"; exit 1; }
module load gcc/11.5.0 cuda/12.1.1 || { echo "no gcc/cuda module"; exit 1; }
export CUDA_HOME=$(dirname "$(dirname "$(which nvcc)")")
echo "nvcc: $(which nvcc)"
set -u
export CONDA_PKGS_DIRS=$D/cache/conda-pkgs PIP_CACHE_DIR=$D/cache/pip PYTHONNOUSERSITE=1
export TORCH_HOME=$D/cache/torch FVCORE_CACHE=$D/cache/iopath
mkdir -p $D/cache $D/logs
E=$D/env-prep
L=$D/code/lab4d
DT=$L/preprocess/third_party/detectron2
PIN=4e447553eb32b6e3784df0b8fca286935107b2fd   # detectron2 at Lab4D's pin; dl_prep.sh fetches the same folder
dt2() {  # fetch it if it is not there; wait if the other script is fetching it right now
  for i in $(seq 1 40); do
    [ -f $DT/setup.py ] && [ "$(git -C $DT rev-parse HEAD 2>/dev/null)" = $PIN ] && return 0
    git -C $L submodule update -q --init preprocess/third_party/detectron2 2>/dev/null || sleep 5
  done
  return 1
}
dt2 || { echo "detectron2's code could not be fetched"; exit 2; }
[ -x $E/bin/python ] || conda create -y -q -p $E python=3.10 pip || exit 2
export PATH=$E/bin:$PATH
unset PYTHONHOME PYTHONPATH
T="torch==2.4.1 torchvision==0.19.1"
pip install -q $T --index-url https://download.pytorch.org/whl/cu121 || exit 3
# setuptools 69.5.1 still has pkg_resources (conda brings a newer one without it; that cost two runs on 2026-12-04)
pip install -q "setuptools==69.5.1" wheel "numpy==1.26.4" pybind11 || exit 4
# what Lab4D's preparation code and the hub code import; torch is named again so nothing moves it. opencv is the
# version env-lab4d has (newer ones want numpy 2); scikit-image 0.22 is the last that accepts Pillow 9.
pip install -q $T --extra-index-url https://download.pytorch.org/whl/cu121 "numpy==1.26.4" "pillow==9.5.0" \
  "timm==0.6.12" "opencv-python-headless==4.11.0.86" scipy "scikit-image==0.22.0" scikit-learn threadpoolctl trimesh numba \
  imageio imageio-ffmpeg matplotlib tqdm einops psutil || exit 4
# detectron2's own needs (its setup.py at the pin, without black), and PyAV, which its DensePose folder imports
pip install -q $T --extra-index-url https://download.pytorch.org/whl/cu121 "numpy==1.26.4" "pillow==9.5.0" \
  pycocotools termcolor "yacs>=0.1.8" tabulate cloudpickle tensorboard "fvcore>=0.1.5,<0.1.6" \
  "iopath>=0.1.7,<0.1.10" "omegaconf>=2.1" "hydra-core>=1.1" packaging av || exit 5
pip install -q "setuptools==69.5.1" || exit 5
# Lab4D's CUDA extension, as setup_lab4d.sh builds it (A10 = compute capability 8.6; no GPU on a login node)
(cd $L/lab4d/third_party/quaternion && CUDA_HOME=$CUDA_HOME TORCH_CUDA_ARCH_LIST=8.6 \
  pip install -q --no-build-isolation .) || exit 6
# detectron2 from Lab4D's linked folder, with its GPU parts; if those will not compile, without them (the animal
# pose model uses only torch's and torchvision's own operations)
(cd $DT && rm -rf build && FORCE_CUDA=1 CUDA_HOME=$CUDA_HOME TORCH_CUDA_ARCH_LIST=8.6 \
  pip install -q --no-deps --no-build-isolation .) \
  || { echo "DETECTRON2_GPU_BUILD_FAILED, building without its GPU parts"; \
       (cd $DT && rm -rf build && FORCE_CUDA=0 CUDA_HOME= pip install -q --no-deps --no-build-isolation .); } || exit 7
cd $D
python - <<'PY' || exit 8
import importlib
import torch, torchvision, numpy, PIL, timm
from PIL import Image
print("torch", torch.__version__, "cuda", torch.version.cuda, "torchvision", torchvision.__version__,
      "numpy", numpy.__version__, "pillow", PIL.__version__, "timm", timm.__version__)
assert torch.__version__.startswith("2.4.1"), "torch was moved"
assert timm.__version__ == "0.6.12", "timm was moved"
assert hasattr(Image, "LINEAR"), "this Pillow has no Image.LINEAR"
for m in ("detectron2", "detectron2._C", "quaternion", "cv2", "scipy", "skimage", "sklearn", "threadpoolctl",
          "trimesh", "numba", "imageio", "imageio_ffmpeg", "matplotlib", "av", "pycocotools", "fvcore", "iopath",
          "omegaconf", "yacs", "pkg_resources"):
    try:
        importlib.import_module(m); print("ok", m)
    except Exception as e:
        print("MISSING", m, type(e).__name__, str(e)[:120])
print("PREP_ENV_DONE")
PY
# the preparation code itself, imported and built on the CPU with no model file loaded
bash $D/test_prep.sh
pip freeze 2>/dev/null | grep -i -E "^(torch|torchvision|numpy|pillow|timm|detectron2|fvcore|iopath|av|setuptools|opencv)"
