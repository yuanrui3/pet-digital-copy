#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH --mem=40G
#SBATCH --gpus-per-node=1
#SBATCH -J claude-prep
#SBATCH -o logs/prep-%j.out
# Prepares one creator's clip for Lab4D (work/pets/PROTOCOL_CAT.md, the creators' pilot), in two stages so the
# outlines can be looked at before the longer stage is paid for. usage (from the pets folder):
#   sbatch -A ACCOUNT -p a10 -q normal --time=00:40:00 run_prep.sbatch a CREATOR START END BOX
#   sbatch -A ACCOUNT -p a10 -q normal --time=01:30:00 run_prep.sbatch b CREATOR
#     CREATOR    c05, c09 ...: the clip is data/creators/CREATOR/raw/a.m4s
#                (the user's own cat: CREATOR c00, with CLIPDIR=data/own and CLIP=data/own/raw/FILE set in the
#                environment; sbatch passes them on)
#     START END  seconds of the unbroken part to use
#     BOX        x0,y0,x1,y1 round the cat on the part's first frame, in pixels of the frames as written
#                (phone clips are turned upright, and scaled so the long side is at most 1920)
# Phone HDR clips (HLG or PQ, as iPhones record by default) are tone-mapped to ordinary colour, or the coat
# would come out grey and flat.
# Optional, in the environment: RATE=15 takes frames at that rate from the start (for 60 fps phone clips);
# THIN_OVER=260 keeps every other frame the motion filter kept if it kept more than that (to hold the cost).
# Stage a: frames of the part, Lab4D's motion filter (env-prep), outlines by SAM 2 (env-judge).
#          Prints checks V0 (frames kept, the cat's size) and the number half of V1 (steady outline).
# Stage b: flow, depth, crops, cameras, config and features (env-prep). Prints V1's camera span.
# The log ends with PREP_A_DONE / PREP_B_DONE and the seconds used, or says which check failed.
STAGE=${1:?stage a or b}; CR=${2:?creator, such as c05}
D=${PETS_ROOT:-/scratch/CLUSTER/$USER/claude-pets}
type module >/dev/null 2>&1 || source /etc/profile
module load gcc/11.5.0 cuda/12.1.1 || { echo 'module load failed'; exit 1; }
set -u
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_HOME=$D/cache/torch FVCORE_CACHE=$D/cache/iopath MPLCONFIGDIR=$D/cache/mpl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=$D/code/lab4d
SEQ=cat-$CR-0000
VID=cat-$CR
ROOTD=${CLIPDIR:-$D/data/creators/$CR}
V=${CLIP:-$ROOTD/raw/a.m4s}
CHK=$ROOTD/check
P=$D/env-prep/bin/python
J=$D/env-judge/bin/python
[ -x $P ] || { echo "env-prep is not built"; exit 2; }
[ -f $V ] || { echo "no clip at $V"; exit 2; }
mkdir -p $CHK
cd $L || exit 2
echo "stage $STAGE, $SEQ, $(hostname), $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), $(date)"

if [ "$STAGE" = a ]; then
  S=${3:?start second}; E=${4:?end second}; BOX=${5:?box x0,y0,x1,y1}
  FF=$($P -I -c "import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())") || exit 3
  RAW=$L/database/processed/JPEGImagesRaw/Full-Resolution/$SEQ
  DUR=$(awk "BEGIN{print $E-$S}")
  VF="scale='if(gt(iw,ih),min(1920,iw),-2)':'if(gt(iw,ih),-2,min(1920,ih))'"
  if $FF -hide_banner -i $V 2>&1 | grep -qE "arib-std-b67|smpte2084"; then
    VF="zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p,$VF"
    echo "HDR clip: tone-mapped to ordinary colour"
  fi
  frames() {  # $1: empty for every frame, or a frame rate to thin them to
    rm -rf $RAW; mkdir -p $RAW
    $FF -v error -ss $S -t $DUR -i $V -an -vf "${1:+fps=$1,}$VF" -qmin 1 -q:v 2 -start_number 0 $RAW/%05d.jpg
    echo "raw frames: $(ls $RAW | wc -l) from $S to $E s${1:+ at $1 a second}, $($P -I -c "from PIL import Image; import sys; print('%dx%d' % Image.open(sys.argv[1]).size)" $RAW/00000.jpg)"
  }
  frames "${RATE:-}" || exit 3
  $P -I $D/tools/prep_clip.py filter $SEQ | tee $CHK/filter.txt; RC=${PIPESTATUS[0]}
  # the rule set before the run: if the filter hits its limit of 500 before the end of the part, the raw frames
  # are thinned to 15 a second and it is run once more
  if grep -q "capped=yes" $CHK/filter.txt; then
    echo "the filter reached its limit before the end of the part: thinning to 15 frames a second, once"
    frames 15 || exit 3
    $P -I $D/tools/prep_clip.py filter $SEQ | tee $CHK/filter.txt; RC=${PIPESTATUS[0]}
  fi
  [ $RC -eq 0 ] || { echo "V0 FAILED at the motion filter (code $RC), $SECONDS s used"; exit $RC; }
  KEPT=$L/database/processed/JPEGImages/Full-Resolution/$SEQ
  NK=$(ls $KEPT/*.jpg | wc -l)
  if [ "${THIN_OVER:-0}" -gt 0 ] && [ $NK -gt ${THIN_OVER:-0} ]; then
    ls $KEPT/*.jpg | sort | awk 'NR % 2 == 0' | xargs rm -f
    echo "THINNED: the filter kept $NK frames (over $THIN_OVER); every other one kept: $(ls $KEPT/*.jpg | wc -l)" | tee -a $CHK/filter.txt
  fi
  $J -I $D/tools/prep_outline.py $D/models/sam2/sam2.1_hiera_small.pt \
    $L/database/processed/JPEGImages/Full-Resolution/$SEQ \
    $L/database/processed/Annotations/Full-Resolution/$SEQ $CHK $BOX | tee $CHK/outline.txt; RC=${PIPESTATUS[0]}
  [ $RC -eq 0 ] || { echo "outline check FAILED (code $RC: 11 = V0 size, 12 = V1 steadiness), $SECONDS s used"; exit $RC; }
  echo "PREP_A_DONE $SEQ, $SECONDS s used, $(date)"
elif [ "$STAGE" = b ]; then
  $P -I $D/tools/prep_clip.py priors $SEQ $VID; RC=$?
  [ $RC -eq 0 ] || { echo "preparation FAILED (code $RC), $SECONDS s used"; exit $RC; }
  $P -I $D/tools/prep_clip.py cameras $SEQ | tee $CHK/cameras.txt; RC=${PIPESTATUS[0]}
  [ $RC -eq 0 ] || { echo "V1 FAILED at the camera span (code $RC), $SECONDS s used"; exit $RC; }
  cat database/configs/$VID.config
  echo "PREP_B_DONE $SEQ, $SECONDS s used, $(date)"
else
  echo "unknown stage $STAGE"; exit 2
fi
