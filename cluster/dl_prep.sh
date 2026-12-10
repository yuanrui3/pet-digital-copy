#!/bin/bash
# Downloads for preparing a creator's clip the way Lab4D prepares a new video (work/pets/PROTOCOL_CAT.md, "The
# creators' existing videos: screen and pilot plan"), approved by the user on 2026-12-05 ("Yes, approve"). Nothing here is
# installed or run; it fetches, checks each file's size against the size its host reported on 2026-12-05, prints
# its sha256 for the record, puts links where the code looks, and lists what each model file would import.
#   code:  detectron2 @ 4e447553 (Lab4D's pin, Apache-2.0), into Lab4D's own linked folder
#          ZoeDepth @ d87f17b2 and MiDaS @ 45459771 (MIT), DINOv2 @ 85a24602 (Apache-2.0), into the torch hub cache
#   files: vcn_rob.pth 134,105,927 B and quad.pth 53,034,019 B (Lab4D's Dropbox links)
#          model_final_6d69b7.pkl 328,240,103 B and nine phi_*_256.pkl 92,810,448 B (DensePose CSE, Meta's host)
#          ZoeD_M12_NK.pt 1,448,574,259 B (ZoeDepth's GitHub release)
#          dinov2_vits14_pretrain.pth 88,283,115 B (Meta's host), resnet18-f37072fd.pth 46,830,571 B (pytorch.org)
#   total 2,191,878,442 B
# Run on a login node; the log ends with DL_DONE or DL_FAIL.
D=${PETS_ROOT:-/scratch/CLUSTER/$USER/claude-pets}
set -u
M=$D/models/prep
L=$D/code/lab4d
H=$D/cache/torch/hub
I=$D/cache/iopath
mkdir -p $M/densepose $H/checkpoints $D/logs
[ -d $L/.git ] || { echo "DL_FAIL no lab4d checkout"; exit 1; }
cd $L || exit 1
DT=$L/preprocess/third_party/detectron2
PIN=4e447553eb32b6e3784df0b8fca286935107b2fd
dt2() {  # fetch it if it is not there; wait if setup_prep.sh is fetching it right now
  for i in $(seq 1 40); do
    [ -f $DT/setup.py ] && [ "$(git -C $DT rev-parse HEAD 2>/dev/null)" = $PIN ] && return 0
    git -C $L submodule update -q --init preprocess/third_party/detectron2 2>/dev/null || sleep 5
  done
  return 1
}
dt2 || { echo "DL_FAIL detectron2"; exit 1; }
echo "detectron2 $(git -C $DT rev-parse HEAD)"
hub() {  # github owner/name, folder name in the hub cache, commit
  if [ ! -d "$H/$2/.git" ]; then
    rm -rf "$H/$2"
    git clone -q "https://github.com/$1.git" "$H/$2" || { echo "DL_FAIL clone $1"; exit 1; }
  fi
  git -C "$H/$2" checkout -q "$3" || { echo "DL_FAIL checkout $1 $3"; exit 1; }
  echo "$1 $(git -C "$H/$2" rev-parse HEAD)"
}
hub isl-org/ZoeDepth isl-org_ZoeDepth_main d87f17b2f5fdcb174cf4fb115491f4a6c60de152
hub isl-org/MiDaS intel-isl_MiDaS_master 454597711a62eabcbf7d1e89f3fb9f569051ac9b
hub facebookresearch/dinov2 facebookresearch_dinov2_main 85a24602099d397264d5b30461ad7f3bfd726ca1
get() {  # url dest bytes
  [ -s "$2" ] || { curl -sSfL --retry 3 -o "$2.part" "$1" && mv -f "$2.part" "$2"; }
  [ -s "$2" ] || { echo "DL_FAIL $2"; exit 1; }
  s=$(stat -c %s "$2")
  [ "$s" = "$3" ] || { echo "DL_FAIL $(basename $2) is $s bytes, expected $3"; exit 1; }
  echo "$(sha256sum "$2" | cut -d' ' -f1)  $s  $(basename $2)"
}
F=https://dl.fbaipublicfiles.com
get "https://www.dropbox.com/s/bgsodsnnbxdoza3/vcn_rob.pth?dl=1" $M/vcn_rob.pth 134105927
get "https://www.dropbox.com/s/1464pg6c9ce8rve/quad.pth?dl=1" $M/quad.pth 53034019
C=densepose/cse/densepose_rcnn_R_50_FPN_soft_animals_CA_finetune_4k/253498611
get $F/$C/model_final_6d69b7.pkl $M/densepose/model_final_6d69b7.pkl 328240103
PHI=""
for a in cat_5001:10324656 dog_5002:10326720 sheep_5004:10330848 horse_5004:10330848 zebra_5002:10326720 \
         giraffe_5002:10326720 elephant_5002:10326720 cow_5002:10326720 bear_4936:10190496; do
  n=phi_${a%%:*}_256.pkl
  get $F/densepose/data/cse/lbo/$n $M/densepose/$n ${a##*:}
  PHI="$PHI $M/densepose/$n"
done
get https://github.com/isl-org/ZoeDepth/releases/download/v1.0/ZoeD_M12_NK.pt $M/ZoeD_M12_NK.pt 1448574259
get $F/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth $M/dinov2_vits14_pretrain.pth 88283115
get https://download.pytorch.org/models/resnet18-f37072fd.pth $M/resnet18-f37072fd.pth 46830571
# links where the code looks: Lab4D's fixed paths, the torch hub cache, and iopath's cache (FVCORE_CACHE=$I in jobs)
ln -sfn $M/vcn_rob.pth $L/preprocess/third_party/vcnplus/vcn_rob.pth
ln -sfn $M/quad.pth $L/preprocess/third_party/viewpoint/quad.pth
for f in ZoeD_M12_NK.pt dinov2_vits14_pretrain.pth resnet18-f37072fd.pth; do ln -sfn $M/$f $H/checkpoints/$f; done
mkdir -p $I/$C $I/densepose/data/cse/lbo
ln -sfn $M/densepose/model_final_6d69b7.pkl $I/$C/model_final_6d69b7.pkl
for p in $PHI; do ln -sfn $p $I/densepose/data/cse/lbo/$(basename $p); done
du -shL $M
python3 -I $D/tools/pickle_scan.py $M/vcn_rob.pth $M/quad.pth $M/densepose/model_final_6d69b7.pkl $PHI \
  $M/ZoeD_M12_NK.pt $M/dinov2_vits14_pretrain.pth $M/resnet18-f37072fd.pth
echo DL_DONE
