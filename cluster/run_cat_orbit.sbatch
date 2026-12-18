#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH -J claude-catpr
#SBATCH -o logs/catpr-%j.out
# Circle-clip variant of run_cat_prior.sbatch: usage adds HB0 HB1 STAND SIT (raw frame ids) after HOLD.
# Shape-prior run (work/pets/PROTOCOL_CAT.md, "Shape-prior run from the Body tab cat"): a creator's copy with the
# data, settings and held-back block of its earlier run (run_cat_creator.sbatch), but started from another run's
# body, skeleton and skinning (Lab4D --prior_path; coat left out with --prior_skip). The stop rules are enforced by
# tools/prior_watch.py while it trains: start shape (file 000) under 3 legs, or 2 or fewer at rounds 30 and 40.
# Then: rest-shape leg counts, scoring (V2, V3), the identity check with the round-0 checkpoint as its floor, a
# turntable and the turntable judge. usage (from the pets folder):
#   sbatch -A ACCOUNT -p a10 -q normal --time=7:00:00 run_cat_prior.sbatch CREATOR PRIOR_RUN [HOLD]
#     CREATOR    c70 ...: a copy already prepared and run by run_cat_creator.sbatch / run_cat_parts.sbatch
#     PRIOR_RUN  a Lab4D log folder with the start, e.g. cat-pikachu-0-fg-skel-heldout-r120
#     HOLD       optional ("Held-shape start"): rounds in which the body is held still (--hold_rounds; ramp of 2
#                rounds after); the log is then fg-skel-hold-r120
CR=${1:?creator, such as c70}
PR=${2:?prior run folder, such as cat-pikachu-0-fg-skel-heldout-r120}
ROUNDS=120
HOLD=${3:-0}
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
LOG=fg-skel-prior-r$ROUNDS
EXTRA=""
if [ "$HOLD" -gt 0 ]; then LOG=fg-skel-hold-r$ROUNDS; EXTRA="--hold_rounds $HOLD --hold_ramp 2"; fi
PRIOR=$D/code/lab4d/logdir/$PR/ckpt_latest.pth
[ -f database/configs/$SEQ.config ] || { echo "$SEQ is not prepared"; exit 2; }
[ -f $PRIOR ] || { echo "no prior at $PRIOR"; exit 2; }
[ -e logdir/$SEQ-$LOG ] && { echo "logdir/$SEQ-$LOG exists: not overwriting it"; exit 2; }
# the held-back block: filtered frames whose raw id lies in HB0..HB1 (seconds x 15; PROTOCOL_CAT.md, "Circle-clip copy")
HB0=${4:?first held-back raw id}; HB1=${5:?last held-back raw id}; STAND=${6:?raw id near the standing turntable}; SIT=${7:?raw id near the sitting turntable}
IMG0=$(awk -F' *= *' '/^\[data_0\]/{f=1; next} /^\[/{f=0} f && $1 == "img_path" {print $2}' database/configs/$SEQ.config)
[ -d "$IMG0" ] || { echo "video 0's folder not found in the config"; exit 2; }
ids() { ls $IMG0/*.jpg | xargs -n1 basename | sed 's/.jpg//; s/^0*//; s/^$/0/'; }
N=$(ids | wc -l)
A=$(ids | awk -v a=$HB0 '$1 < a' | wc -l); B=$(ids | awk -v b=$HB1 '$1 <= b' | wc -l)
near() { ids | awk -v t=$1 '{d=$1-t; if(d<0)d=-d; if(NR==1||d<m){m=d;k=$1}} END{print k}'; }
FS=$(near $STAND); FT=$(near $SIT)
[ $B -gt $A ] || { echo "no frames in the held-back block"; exit 2; }
echo "turntables frozen at raw $FS (standing) and $FT (sitting)"
echo "prior $PR, hold $HOLD, filtered frames $N, held back $A..$((B - 1)), rounds $ROUNDS, log $LOG, $(hostname) $(date)"
torchrun --nproc_per_node 1 --nnodes 1 --rdzv_backend c10d --rdzv_endpoint localhost:0 lab4d/train.py --ngpu 1 \
  --seqname $SEQ --logname $LOG --fg_motion skel-quad --num_rounds $ROUNDS --save_freq 10 \
  --heldout_frames $A,$B --prior_path $PRIOR --prior_skip colorfield.,fg.rgb. $EXTRA &
TP=$!
python $D/tools/prior_watch.py logdir/$SEQ-$LOG $TP; W=$?
wait $TP; T=$?
OUT=$D/experiments_cat/$SEQ/$LOG
mkdir -p $OUT
cp logdir/$SEQ-$LOG/prior_watch.json logdir/$SEQ-$LOG/prior_load.json $OUT/ 2>/dev/null
python $D/tools/mesh_check.py logdir $OUT/legs.json $SEQ-$LOG || echo "leg count failed"
if [ $W -eq 10 ]; then
  echo "STOPPED by a rule (see $OUT/prior_watch.json), $SECONDS s used, $(date)"; exit 0
fi
[ $T -eq 0 ] || { echo "training failed (code $T)"; exit 3; }
python $D/tools/cat_eval.py --flagfile=logdir/$SEQ-$LOG/opts.log --load_suffix latest --eval_res 256 \
  --cat_out $OUT || { echo "scoring failed"; exit 4; }
# identity check: the round-0 checkpoint (the start, barely fitted) is its floor
START=$D/experiments_cat/$SEQ/$LOG-start
python $D/tools/cat_eval.py --flagfile=logdir/$SEQ-$LOG/opts.log --load_suffix 0000 --eval_res 256 \
  --cat_out $START || echo "scoring the start failed"
TARG=""; [ -f $START/frames.npz ] && TARG="--trial $START"
PETS_ROOT=$D python $D/tools/cat_identity.py $OUT $TARG || echo "identity check failed (scores above still stand)"
for K in stand:$FS sit:$FT; do
  python lab4d/render.py --flagfile=logdir/$SEQ-$LOG/opts.log --load_suffix latest --viewpoint rot-0-360 \
    --render_res 256 --freeze_id ${K#*:} --num_frames 48 || { echo "turntable ${K%%:*} failed"; continue; }
  cp logdir/$SEQ-$LOG/renderings_0000/rot-0-360/rgb.mp4 $OUT/turntable_${K%%:*}.mp4
done
[ -f $OUT/turntable_stand.mp4 ] || exit 5
cp logdir/$SEQ-$LOG/opts.log $OUT/
THREADS=6 python $D/tools/turntable_judge.py $D/models/superanimal_quadruped/pose_model.pth $OUT/ttjudge \
  $CR-$LOG=$OUT/turntable_stand.mp4 || echo "turntable judge failed"
echo "DONE cat $SEQ $LOG, $SECONDS s used, $(date)"
