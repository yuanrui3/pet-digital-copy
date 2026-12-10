#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --gpus-per-node=1
#SBATCH -J claude-puppeteer
# Puppeteer's rigging on the home cat (PROTOCOL_CAT.md, "Puppeteer's automatic rig on the home cat"), in env-puppeteer,
# with the settings of Puppeteer's own demo_rigging.sh (no --save_render: it only draws pictures after the rig is saved):
#   skel     the skeleton model on experiments_puppeteer/in/homecat.obj -> out/skeletons/homecat.txt
#   skin     the skin-weight model on that mesh and skeleton -> out/skin_results/generate/homecat_skin.txt
#   skel_bt, skin_bt   the one fallback (bone-token skeleton model), only if P0 fails -> out_bt/
#   sbatch -A ACCOUNT -p a10 -q normal --time=00:25:00 -o logs/puppeteer-%j.out run_puppeteer.sbatch skel skin
D=${PETS_ROOT:-/scratch/CLUSTER/$USER/claude-pets}
type module >/dev/null 2>&1 || source /etc/profile
set -u
export PATH=$D/env-puppeteer/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=$D/cache/hf TORCH_HOME=$D/cache/torch OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYOPENGL_PLATFORM=egl
unset PYTHONHOME PYTHONPATH
C=$D/code/Puppeteer; M=$D/models/puppeteer; X=$D/experiments_puppeteer
cd $D || exit 2
# the helper models, linked to where the code looks for them (the places its README and download.py name)
mkdir -p $C/skeleton/third_partys/Michelangelo/checkpoints/aligned_shape_latents $C/skinning/third_partys/PartField/ckpt
ln -sfn $M/michelangelo/shapevae-256.ckpt $C/skeleton/third_partys/Michelangelo/checkpoints/aligned_shape_latents/shapevae-256.ckpt
ln -sfn $M/partfield/model_objaverse.ckpt $C/skinning/third_partys/PartField/ckpt/model_objaverse.ckpt
[ -e $C/skinning/third_partys/Michelangelo ] || ln -s ../../skeleton/third_partys/Michelangelo $C/skinning/third_partys/Michelangelo
# PartField's settings file names its model from the top folder, while the demo runs inside skinning/: make that path exist
[ -e $C/skinning/skinning ] || ln -s . $C/skinning/skinning
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for step in "$@"; do
  t0=$(date +%s)
  case $step in
    skel|skel_bt)
      if [ $step = skel ]; then O=$X/out; W=puppeteer_skeleton_w_diverse_pose.pth; F="--joint_token --seq_shuffle"
      else O=$X/out_bt; W=puppeteer_skeleton_w_diverse_pose_bone_token.pth; F="--hier_order --seq_shuffle"; fi
      mkdir -p $O/skeletons
      (cd $C/skeleton && python demo.py --input_dir $X/in --pretrained_weights $M/skeleton_ckpts/$W \
         --llm $D/models/opt-350m --output_dir $O --save_name skel_results --input_pc_num 8192 \
         --apply_marching_cubes $F) || exit 3
      cp $O/skel_results/homecat_pred.txt $O/skeletons/homecat.txt || exit 3
      grep -c '^joints' $O/skeletons/homecat.txt ;;
    skin|skin_bt)
      if [ $step = skin ]; then O=$X/out; else O=$X/out_bt; fi
      (cd $C/skinning && python - $M/skinning_ckpts/puppeteer_skin_w_diverse_pose_depth1.pth <<'PY'
import sys, torch
k = list(torch.load(sys.argv[1], map_location="cpu")["model"].keys())
print("skin model:", len(k), "tensors;", sum(x.startswith("point_embed") for x in k), "of them PartField's (point_embed),",
      sum(x.startswith("point_encoder") for x in k), "the shape encoder's (point_encoder)")
PY
      )
      (cd $C/skinning && torchrun --nproc_per_node=1 --master_port=10009 main.py \
         --num_workers 1 --batch_size 1 --generate --save_skin_npy \
         --pretrained_weights $M/skinning_ckpts/puppeteer_skin_w_diverse_pose_depth1.pth \
         --input_skel_folder $O/skeletons --mesh_folder $X/in \
         --post_filter --depth 1 --save_folder $O/skin_results) || exit 4
      ls -l $O/skin_results/generate/ ;;
  esac
  echo "STEP $step took $(( $(date +%s) - t0 )) s"
done
echo "DONE puppeteer $* $(date)"
