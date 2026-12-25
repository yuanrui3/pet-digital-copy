#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH -J claude-i3d
#SBATCH -o logs/i3d-%j.out
# Image-to-3D test (PROTOCOL_CAT.md). sbatch -A ACCOUNT -p a10 -q normal --time=0:45:00 run_i3d.sbatch IN OUT   (SCRIPT=i3d_headrun.py in front for the heads)
D=${PETS_ROOT:-/scratch/CLUSTER/$USER/claude-pets}; IN=${1:?in}; OUT=${2:?out}; T0=$SECONDS
unset PYTHONHOME HF_TOKEN; export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_HOME=$D/cache/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$D/models/triposg/site:$D/code/TripoSG:$D/code/TripoSG/scripts
cd $D && echo "$(hostname) $(date)" && $D/env-judge/bin/python tools/${SCRIPT:-i3d_run.py} models/triposg/weights $IN $OUT
echo "exit $? after $((SECONDS - T0)) s, $(date)"
