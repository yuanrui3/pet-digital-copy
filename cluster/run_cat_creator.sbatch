#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH -J claude-catc
#SBATCH -o logs/catc-%j.out
# The creators' pilot, checks V2 and V3 (work/pets/PROTOCOL_CAT.md): the Body tab cat's job (run_cat.sbatch, test C1)
# on a creator's prepared clip, unchanged but for the names: Lab4D with the middle quarter's colour held back, then
# scoring, the identity check and a turntable. usage (from the pets folder):
#   sbatch -A ACCOUNT -p a10 -q normal --time=... run_cat_creator.sbatch CREATOR ROUNDS   (4 = trial, 120 = full)
#   ... run_cat_creator.sbatch CREATOR ROUNDS score     scores a run that is already trained, without training
#   ... run_cat_creator.sbatch CREATOR ROUNDS train     trains only (a smoke test; score it later with "score")
CR=${1:?creator, such as c05}
ROUNDS=${2:-120}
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
[ -f database/configs/$SEQ.config ] || { echo "$SEQ is not prepared"; exit 2; }
LOG=fg-skel-heldout-r$ROUNDS
# the held-back block, fixed by rule: filtered frames floor(0.375 N) .. floor(0.625 N) - 1 of video 0 (the config's
# first part; for a one-part copy that is $SEQ-0000, as before; a copy of several parts holds back in video 0 only)
IMG0=$(awk -F' *= *' '/^\[data_0\]/{f=1; next} /^\[/{f=0} f && $1 == "img_path" {print $2}' database/configs/$SEQ.config)
[ -d "$IMG0" ] || { echo "video 0's folder not found in the config"; exit 2; }
N=$(ls $IMG0/*.jpg | wc -l)
A=$(( N * 375 / 1000 )); B=$(( N * 625 / 1000 ))
echo "filtered frames $N, held back $A..$((B - 1)), rounds $ROUNDS, log $LOG, $(hostname) $(date)"
SAVE=10; [ $((ROUNDS % 10)) -eq 0 ] || SAVE=1
if [ "${3:-}" = score ]; then
  [ -f logdir/$SEQ-$LOG/ckpt_latest.pth ] || { echo "no trained run at logdir/$SEQ-$LOG"; exit 3; }
  echo "scoring only: training skipped"
else
torchrun --nproc_per_node 1 --nnodes 1 --rdzv_backend c10d --rdzv_endpoint localhost:0 lab4d/train.py --ngpu 1 \
  --seqname $SEQ --logname $LOG --fg_motion skel-quad --num_rounds $ROUNDS --save_freq $SAVE \
  --heldout_frames $A,$B || { echo "training failed"; exit 3; }
fi
if [ "${3:-}" = train ]; then
  [ -f logdir/$SEQ-$LOG/ckpt_latest.pth ] || { echo "training left no model"; exit 3; }
  echo "TRAINED cat $SEQ $LOG (not scored), $SECONDS s used, $(date)"; exit 0
fi
OUT=$D/experiments_cat/$SEQ/$LOG
mkdir -p $OUT
python $D/tools/cat_eval.py --flagfile=logdir/$SEQ-$LOG/opts.log --load_suffix latest --eval_res 256 \
  --cat_out $OUT || { echo "scoring failed"; exit 4; }
# identity check (PROTOCOL_CAT.md); the 4-round trial's renders are the floor for the full run
# (Lab4D warms up over 2 rounds, so a run needs at least 3; see the protocol's Changes)
TRIAL=$D/experiments_cat/$SEQ/fg-skel-heldout-r4
TARG=""; [ "$ROUNDS" != 4 ] && [ -f $TRIAL/frames.npz ] && TARG="--trial $TRIAL"
PETS_ROOT=$D python $D/tools/cat_identity.py $OUT $TARG || echo "identity check failed (scores above still stand)"
# turntable at the used frame in the middle of the first used block (raw id of filtered frame A/2)
F=$(ls $IMG0/*.jpg | sed -n "$(( A / 2 + 1 ))p" | xargs basename | sed 's/.jpg//; s/^0*//')
python lab4d/render.py --flagfile=logdir/$SEQ-$LOG/opts.log --load_suffix latest --viewpoint rot-0-360 \
  --render_res 256 --freeze_id ${F:-0} --num_frames 48 || { echo "turntable failed"; exit 5; }
cp logdir/$SEQ-$LOG/renderings_0000/rot-0-360/rgb.mp4 $OUT/turntable.mp4 2>/dev/null
cp logdir/$SEQ-$LOG/opts.log $OUT/
echo "DONE cat $SEQ $LOG, $SECONDS s used, $(date)"
