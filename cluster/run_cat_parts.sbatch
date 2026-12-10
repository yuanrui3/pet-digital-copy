#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH -J claude-catp
#SBATCH -o logs/catp-%j.out
# One copy from several prepared parts of the same cat (work/pets/PROTOCOL_CAT.md, the user's own cat, third copy):
# writes one Lab4D config listing the parts (video 0 first), prints check V1's camera span and coverage over all of
# them, then hands over to run_cat_creator.sbatch (training with video 0's middle quarter held back, scoring,
# identity check, turntable). usage (from the pets folder):
#   sbatch -A ACCOUNT -p a10 -q normal --time=... run_cat_parts.sbatch COPY ROUNDS PART PART [PART ...]
#     COPY   c30 ...: the copy's name
#     PART   c20 c21 ...: parts prepared through stage b of run_prep.sbatch, video 0 first
# A part whose stage b did not finish stops the job before any training. (A part's own stage b job may end with
# "V1 FAILED at the camera span": one part alone need not go 90 degrees round the cat; its files are complete.)
CP=${1:?copy, such as c30}; ROUNDS=${2:?rounds}; shift 2
[ $# -ge 2 ] || { echo "give at least two parts"; exit 2; }
D=${PETS_ROOT:-/scratch/CLUSTER/$USER/claude-pets}
P=$D/env-prep/bin/python
cd $D/code/lab4d || exit 2
SEQS=""
for c in "$@"; do
  s=cat-$c-0000
  for f in Cameras/Full-Resolution/$s/01-canonical.npy Features/Full-Resolution/$s/full-256-dinov2-01.npy \
           JPEGImages/Full-Resolution/$s/crop-256.npy FlowFW_8/Full-Resolution/$s/full-256.npy; do
    [ -f database/processed/$f ] || { echo "part $c is not prepared: no $f"; exit 2; }
  done
  [ -f database/configs/cat-$c.config ] || { echo "part $c has no config"; exit 2; }
  echo "part $c: $(ls database/processed/JPEGImages/Full-Resolution/$s/[0-9]*.jpg | wc -l) kept frames"
  SEQS="$SEQS $s"
done
$P -I $D/tools/prep_clip.py combine cat-$CP $SEQS || { echo "could not write the combined config"; exit 2; }
cat database/configs/cat-$CP.config
$P -I $D/tools/prep_clip.py cameras $SEQS; RC=$?
[ $RC -eq 0 ] || { echo "V1 FAILED at the camera span over all parts (code $RC)"; exit $RC; }
cd $D || exit 2
exec bash run_cat_creator.sbatch $CP $ROUNDS
