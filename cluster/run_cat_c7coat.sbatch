#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH --gpus-per-node=1
#SBATCH -J claude-c7coat
#SBATCH -o logs/c7coat-%j.out
# Creator 7's cat on the page cat's body, step 1 (PROTOCOL_CAT.md, "Creator 7's cat, walking on the page cat's body"):
# from a trained copy, with no training: rest mesh, UV layout, the colour network's coat with one frame's colour code,
# posed frames, and a photo coat painted from the real frames. Private.
#   sbatch -A ACCOUNT -p a10 -q normal --time=00:30:00 run_cat_c7coat.sbatch cat-c73 fg-skel-hold-r120 475 5
SEQ=${1:-cat-c73}; LOG=${2:-fg-skel-hold-r120}; COLF=${3:-475}; STRIDE=${4:-5}
D=${PETS_ROOT:-/scratch/CLUSTER/$USER/claude-pets}
type module >/dev/null 2>&1 || source /etc/profile
module load gcc/11.5.0 cuda/12.1.1 || { echo 'module load failed'; exit 1; }
set -u
export PATH=$D/env-lab4d/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME PYTHONPATH
export TORCH_HOME=$D/cache/torch MPLCONFIGDIR=$D/cache/mpl DECIMATE_PY=$D/env-a2s/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $D/code/lab4d || exit 2
OUT=$D/experiments_cat/$SEQ/$LOG/coat
mkdir -p $OUT
echo "c7coat $SEQ $LOG colour frame $COLF stride $STRIDE $(hostname) $(date)"
FLAGS="--flagfile=logdir/$SEQ-$LOG/opts.log --load_suffix latest"
# 1) rest mesh (grid 256, 44k faces), 2) UV atlas, 3) export with baked textures, 4) photo coat
python $D/tools/cat_viewer_export.py $FLAGS --cat_out $OUT/viewer --viewer_grid 256 --viewer_faces 44000 \
  --viewer_stride $STRIDE || { echo "export 1 failed"; exit 4; }
$DECIMATE_PY $D/tools/cat_uv_bake.py $OUT/viewer/rest.obj 2048 $OUT/uv.npz || { echo "uv bake failed"; exit 5; }
UV_NPZ=$OUT/uv.npz python $D/tools/cat_viewer_export.py $FLAGS --cat_out $OUT/viewer --viewer_grid 256 \
  --viewer_faces 44000 --viewer_stride $STRIDE --viewer_colour_frame $COLF || { echo "export 2 failed"; exit 6; }
UV_NPZ=$OUT/uv.npz NET_TEX=$OUT/viewer/cat_tex_fixed.jpg python $D/tools/cat_photo_texture.py $FLAGS \
  --cat_out $OUT/photo || { echo "photo coat failed"; exit 7; }
ls -la $OUT $OUT/viewer $OUT/photo
echo "DONE c7coat $SEQ $LOG $(date)"
