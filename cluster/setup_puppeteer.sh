#!/bin/bash
# Builds the environment for "Puppeteer's automatic rig on the home cat" (work/pets/PROTOCOL_CAT.md): Python 3.10,
# torch 2.1.1 for CUDA 11.8, and the packages Puppeteer's README and requirements.txt name (at commit 1c0f9fc6),
# without ptlflow and imageio-ffmpeg, which only its animation part uses.
# It installs third-party code, so a person starts it, not the agent. CPU only; run it on a login node:
#   cd /scratch/CLUSTER/$USER/claude-pets && bash setup_puppeteer.sh > logs/setup_puppeteer.log 2>&1
# The last lines of the log say how it ended: PUPPETEER_ENV_DONE, then PUPPETEER_ENV_EXIT with the exit code.
# The other environments (env, env-lab4d, env-a2s, env-judge) are not touched.
D=${PETS_ROOT:-/scratch/CLUSTER/$USER/claude-pets}
trap 'echo "PUPPETEER_ENV_EXIT $? $(date)"' EXIT
type module >/dev/null 2>&1 || source /etc/profile  # a non-interactive SSH shell has no module command
module load conda/2026.03 2>/dev/null || module load conda || { echo "no conda module"; exit 1; }
set -u
export CONDA_PKGS_DIRS=$D/cache/conda-pkgs PIP_CACHE_DIR=$D/cache/pip PYTHONNOUSERSITE=1
export TORCH_HOME=$D/cache/torch HF_HOME=$D/cache/hf HF_HUB_OFFLINE=1
mkdir -p $D/cache $D/code $D/logs
E=$D/env-puppeteer
[ -x $E/bin/python ] || conda create -y -q -p $E python=3.10.13 pip || exit 2
export PATH=$E/bin:$PATH
unset PYTHONHOME PYTHONPATH
T="torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1"
pip install -q $T --index-url https://download.pytorch.org/whl/cu118 || exit 3
# tetgen 0.5.2 has no ready-built file for Python 3.10 and its build needs cython and numpy already in place (the
# first build stopped here, exit 4). If it still will not build, a newer tetgen that ships ready-built is taken: the
# rigging only imports it, the re-meshing that uses it is not run.
# setuptools 84 (what conda brings) no longer has pkg_resources, which torch 2.1.1, lightning 2.2 and flash-attn's
# installer all import (the second build ended with those three unusable). 69.5.1 still has it.
pip install -q cython==0.29.36 numpy==1.26.4 "setuptools==69.5.1" wheel || exit 4
pip install -q --no-build-isolation tetgen==0.5.2 || { echo "TETGEN_0.5.2_FAILED, taking a newer one"; pip install -q "tetgen>=0.6.1" numpy==1.26.4; } || exit 4
# Puppeteer's requirements.txt at 1c0f9fc6, minus ptlflow and imageio-ffmpeg; torch is named again so nothing moves it
pip install -q $T --extra-index-url https://download.pytorch.org/whl/cu118 \
  trimesh==4.2.3 accelerate==0.28.0 mesh2sdf==1.1.0 transformers==4.46.1 numpy==1.26.4 pyrender==0.1.45 tqdm \
  opencv-python==4.9.0.80 omegaconf==2.3.0 einops==0.7.0 timm lightning==2.2 boto3 cython==0.29.36 \
  loguru pytz h5py plyfile pymeshlab yacs fvcore easydict libigl==2.5.1 scikit-learn jsonargparse \
  xformers==0.0.23 || exit 4
# imported by the rigging code and its two helper folders but missing from that list
pip install -q $T --extra-index-url https://download.pytorch.org/whl/cu118 numpy==1.26.4 \
  scikit-image scipy matplotlib psutil vtk pillow "pytorch-lightning==2.2.*" || exit 5
# as the README: flash-attn (its installer fetches a ready-built wheel for this torch when one exists), torch-scatter
# and pytorch3d from their own wheel pages for torch 2.1.1 + CUDA 11.8
pip install -q "setuptools==69.5.1" || exit 5
# flash-attn: its installer fetches the ready-built file below and then moves it across file systems, which fails
# here (the third build). So the same file is installed directly; the installer, with its temporary folder on the
# cache's file system, is the fallback. The skeleton model runs only with flash-attn (its code refuses anything else).
python -c "import flash_attn" 2>/dev/null || pip install -q \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu118torch2.1cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" \
  || { mkdir -p $D/cache/tmp; TMPDIR=$D/cache/tmp pip install -q flash-attn==2.6.3 --no-build-isolation; } \
  || echo "FLASH_ATTN_FAILED"
pip install -q torch-scatter -f https://data.pyg.org/whl/torch-2.1.1+cu118.html || exit 6
pip install -q --no-index --no-cache-dir pytorch3d \
  -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu118_pyt211/download.html \
  || echo "PYTORCH3D_FAILED (needed only if the rigging code imports it)"
cd $D
python - <<'PY' || exit 7
import importlib
import torch, torchvision, transformers, numpy, trimesh
print("torch", torch.__version__, "cuda", torch.version.cuda, "torchvision", torchvision.__version__,
      "transformers", transformers.__version__, "numpy", numpy.__version__, "trimesh", trimesh.__version__)
assert torch.__version__.startswith("2.1.1"), "torch was moved"
for m in ("flash_attn", "torch_scatter", "pytorch3d", "xformers", "lightning", "pytorch_lightning", "mesh2sdf", "igl",
          "pymeshlab", "omegaconf", "skimage", "scipy", "vtk", "psutil", "tetgen", "boto3", "h5py", "plyfile", "pyrender"):
    try:
        importlib.import_module(m); print("ok", m)
    except Exception as e:
        print("MISSING", m, type(e).__name__, str(e)[:120])
import pkg_resources
print("PUPPETEER_ENV_DONE")
PY
# the rigging code itself, imported on the CPU (nothing is loaded or run): this is what the GPU job will import
C=$D/code/Puppeteer
if [ -d $C/skeleton ]; then
  [ -e $C/skinning/third_partys/Michelangelo ] || ln -s ../../skeleton/third_partys/Michelangelo $C/skinning/third_partys/Michelangelo
  (cd $C/skeleton && PYOPENGL_PLATFORM=egl python -c "import skeleton_models.skeletongen, utils.mesh_to_pc, utils.save_utils; print('ok skeleton code')") \
    || echo "SKELETON_CODE_IMPORT_FAILED"
  (cd $C/skinning && python -c "import skinning_models.models, utils.skin_data, utils.misc; print('ok skinning code')") \
    || echo "SKINNING_CODE_IMPORT_FAILED"
fi
pip freeze 2>/dev/null | grep -i -E "^(torch|torchvision|transformers|numpy|flash|xformers|pytorch3d|lightning|trimesh)"
