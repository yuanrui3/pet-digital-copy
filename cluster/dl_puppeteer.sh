#!/bin/bash
# Downloads for "Puppeteer's automatic rig on the home cat" (work/pets/PROTOCOL_CAT.md), approved by the user on
# 2026-12-04 ("Yes, go ahead"; the fallback model only if P0 fails). Nothing here is installed or
# run; it only fetches, checks each model file's sha256 against the one its host lists, and lists what each model
# file would import (tools/pickle_scan.py).
#   Puppeteer's code (Apache-2.0), github.com/Seed3D/Puppeteer at 1c0f9fc6, with two of its five linked folders:
#     skeleton/third_partys/Michelangelo (github.com/ChaoyueSong/Michelangelo, GPL-3.0)
#     skinning/third_partys/PartField (github.com/ChaoyueSong/PartField, NVIDIA licence: non-commercial research)
#   huggingface.co/Seed3D/Puppeteer at d83b1b73 (Apache-2.0): the skeleton model 4.40 GB, the skin-weight model 1.70 GB;
#     with PUPPETEER_FALLBACK=1 also the bone-token skeleton model 4.40 GB (only if P0 fails)
#   huggingface.co/Maikou/Michelangelo at 8a69a699 (LGPL-3.0 on its page): shapevae-256.ckpt 3.93 GB
#   huggingface.co/mikaelaangel/partfield-ckpt at 90b9b1e0 (NVIDIA licence: non-commercial research): 1.24 GB
#   huggingface.co/facebook/opt-350m at 08ab08cc (Meta's OPT licence: non-commercial research): config.json only
# Run on a login node; the log ends with DL_DONE or DL_FAIL.
D=${PETS_ROOT:-/scratch/CLUSTER/$USER/claude-pets}
set -u
M=$D/models/puppeteer
mkdir -p $D/code $M/skeleton_ckpts $M/skinning_ckpts $M/michelangelo $M/partfield $D/models/opt-350m $D/logs
cd $D/code || exit 1
[ -d Puppeteer/.git ] || git clone -q https://github.com/Seed3D/Puppeteer.git || { echo "DL_FAIL clone"; exit 1; }
cd Puppeteer || exit 1
git checkout -q 1c0f9fc6ad209667a0ec5ceac9b59964938a8b51 || { echo "DL_FAIL checkout"; exit 1; }
git submodule update -q --init skeleton/third_partys/Michelangelo skinning/third_partys/PartField \
  || { echo "DL_FAIL linked folders"; exit 1; }
git log -1 --format='puppeteer %H %ad'
git submodule status skeleton/third_partys/Michelangelo skinning/third_partys/PartField
get() {  # url dest [sha256]
  [ -s "$2" ] || { curl -sSfL --retry 3 -o "$2.part" "$1" && mv -f "$2.part" "$2"; }
  [ -s "$2" ] || { echo "DL_FAIL $2"; exit 1; }
  if [ -n "${3:-}" ]; then
    h=$(sha256sum "$2" | cut -d' ' -f1)
    [ "$h" = "$3" ] || { echo "DL_FAIL sha256 of $2 is $h"; exit 1; }
    echo "sha256 ok $(basename $2)"
  fi
}
P=https://huggingface.co/Seed3D/Puppeteer/resolve/d83b1b73cd2e1507968d3eade2d6314082c82763
FILES="$M/skeleton_ckpts/puppeteer_skeleton_w_diverse_pose.pth $M/skinning_ckpts/puppeteer_skin_w_diverse_pose_depth1.pth"
get $P/skeleton_ckpts/puppeteer_skeleton_w_diverse_pose.pth $M/skeleton_ckpts/puppeteer_skeleton_w_diverse_pose.pth \
  2af9a75294b34adde314e20a3142e025925377f31637d232456fd09acb714b43
get $P/skinning_ckpts/puppeteer_skin_w_diverse_pose_depth1.pth $M/skinning_ckpts/puppeteer_skin_w_diverse_pose_depth1.pth \
  75e36a7138b3fa859ce6e62699f3856ac231968e4a65c13810a7c45a8aacc1b2
if [ "${PUPPETEER_FALLBACK:-0}" = 1 ]; then
  get $P/skeleton_ckpts/puppeteer_skeleton_w_diverse_pose_bone_token.pth \
    $M/skeleton_ckpts/puppeteer_skeleton_w_diverse_pose_bone_token.pth \
    528613b417c121dccf7b970ba108c764622edc38985f676a6d73536a1a642388
  FILES="$FILES $M/skeleton_ckpts/puppeteer_skeleton_w_diverse_pose_bone_token.pth"
fi
get https://huggingface.co/Maikou/Michelangelo/resolve/8a69a699a63f6876b2948b2d771f136bb7d5c066/checkpoints/aligned_shape_latents/shapevae-256.ckpt \
  $M/michelangelo/shapevae-256.ckpt 0391b81c36240e8f766fedf4265df599884193a5ef65354525074b9a00887454
get https://huggingface.co/mikaelaangel/partfield-ckpt/resolve/90b9b1e08b6a12fdcb6ee26b4854a26235e1765f/model_objaverse.ckpt \
  $M/partfield/model_objaverse.ckpt 463efc8a3afd3913142aa025e0125c00f16ef452b8de6a132ebe32bbe7877ee4
get https://huggingface.co/facebook/opt-350m/resolve/08ab08cc4b72ff5593870b5d527cf4230323703c/config.json \
  $D/models/opt-350m/config.json
FILES="$FILES $M/michelangelo/shapevae-256.ckpt $M/partfield/model_objaverse.ckpt"
ls -l $FILES $D/models/opt-350m/config.json
python3 -I $D/tools/pickle_scan.py $FILES
echo DL_DONE
