#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH -J claude-catrc
#SBATCH -o logs/catrc-%j.out
# Rendering-only checks on a trained copy (work/pets/PROTOCOL_CAT.md, "Rendering-only checks on cat-c73's trained
# copy"). No training. usage (from the pets folder):
#   sbatch -A ACCOUNT -p a10 -q normal --time=0:35:00 run_cat_render_checks.sbatch CREATOR LOG MODE
#     CREATOR  c73 ...     LOG  fg-skel-hold-r120 ...
#     MODE     checks            the fixed list of settings (tools/render_checks.py)
#              final:P:C:S       one 48-frame turntable of pose P, colour C, skin S, then the turntable judge
# env STAND SIT SIT_R SIT_L OTHERS SIT0 SIT1 VIEWS are passed through to the tool.
CR=${1:?creator, such as c73}; LOG=${2:?log name, such as fg-skel-hold-r120}; MODE=${3:?checks or final:P:C:S}
D=${PETS_ROOT:-/scratch/CLUSTER/$USER/claude-pets}
type module >/dev/null 2>&1 || source /etc/profile
module load gcc/11.5.0 cuda/12.1.1 || { echo 'module load failed'; exit 1; }
set -u
export PATH=$D/env-lab4d/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME PYTHONPATH
export TORCH_HOME=$D/cache/torch MPLCONFIGDIR=$D/cache/mpl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $D/code/lab4d || exit 2
SEQ=cat-$CR
[ -f logdir/$SEQ-$LOG/ckpt_latest.pth ] || { echo "no trained copy at logdir/$SEQ-$LOG"; exit 2; }
OUT=$D/experiments_cat/$SEQ/$LOG/render_checks
mkdir -p $OUT
echo "render checks $SEQ-$LOG mode $MODE, $(hostname) $(date)"
T0=$SECONDS
python -I $D/tools/render_checks.py $OUT $MODE --flagfile=logdir/$SEQ-$LOG/opts.log --load_suffix latest || { echo "render checks failed"; exit 4; }
if [ "${MODE%%:*}" = final ]; then
  THREADS=6 python $D/tools/turntable_judge.py $D/models/superanimal_quadruped/pose_model.pth $OUT/ttjudge_final \
    $CR-final=$OUT/turntable_final.mp4 || echo "turntable judge failed"
fi
echo "DONE render checks $MODE, $((SECONDS - T0)) s used, $(date)"
