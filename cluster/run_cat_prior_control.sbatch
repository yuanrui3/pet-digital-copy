#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH -J claude-catprc
#SBATCH -o logs/catprc-%j.out
# Control for the stopped shape-prior run (work/pets/PROTOCOL_CAT.md, "Control: the same start on its own footage"):
# the Body tab cat's start (body, skeleton, skinning; coat left out) fitted to the Body tab cat's OWN footage with the
# settings of the creator-7 run (same flags, same 120-round learning-rate schedule), stopped once the shape before
# round 6 (file 005) is saved. Then the leg count at every saved round and a picture sheet (tools/prior_rounds.py).
# usage (from the pets folder): sbatch -A ACCOUNT -p a10 -q normal --time=0:40:00 run_cat_prior_control.sbatch
SEQ=cat-pikachu-0
PR=cat-pikachu-0-fg-skel-heldout-r120
LOG=fg-skel-prior-control
LAST=5
D=${PETS_ROOT:-/scratch/CLUSTER/$USER/claude-pets}
type module >/dev/null 2>&1 || source /etc/profile
module load gcc/11.5.0 cuda/12.1.1 || { echo 'module load failed'; exit 1; }
set -u
export PATH=$D/env-lab4d/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME PYTHONPATH
export TORCH_HOME=$D/cache/torch MPLCONFIGDIR=$D/cache/mpl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $D/code/lab4d || exit 2
PRIOR=$D/code/lab4d/logdir/$PR/ckpt_latest.pth
[ -f $PRIOR ] || { echo "no prior at $PRIOR"; exit 2; }
[ -e logdir/$SEQ-$LOG ] && { echo "logdir/$SEQ-$LOG exists: not overwriting it"; exit 2; }
echo "control: prior $PR on $SEQ, held back 28..46 as its own run, stop after file $LAST, $(hostname) $(date)"
torchrun --nproc_per_node 1 --nnodes 1 --rdzv_backend c10d --rdzv_endpoint localhost:0 lab4d/train.py --ngpu 1 \
  --seqname $SEQ --logname $LOG --fg_motion skel-quad --num_rounds 120 --save_freq 10 \
  --heldout_frames 28,47 --prior_path $PRIOR --prior_skip colorfield.,fg.rgb. &
TP=$!
F=$(printf "logdir/$SEQ-$LOG/%03d-fg-proxy.obj" $LAST)
while kill -0 $TP 2>/dev/null; do
  if [ -f $F ]; then
    S1=$(stat -c %s $F); sleep 20; S2=$(stat -c %s $F)
    [ "$S1" = "$S2" ] && { echo "file $LAST saved, stopping training $(date)"; kill -TERM $TP; break; }
  fi
  sleep 15
done
wait $TP
OUT=$D/experiments_prior/control
mkdir -p $OUT
cp logdir/$SEQ-$LOG/prior_load.json $OUT/ 2>/dev/null
python -I $D/tools/prior_rounds.py logdir/$SEQ-$LOG $OUT || { echo "leg count failed"; exit 3; }
echo "DONE control, $SECONDS s used, $(date)"
