#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --gpus-per-node=1
#SBATCH -J claude-c7ident
#SBATCH -o logs/c7ident-%j.out
# Creator 7's cat on the page cat's body, check 3 (PROTOCOL_CAT.md): the identity check on pictures of the turn. Private.
#   sbatch -A ACCOUNT -p a10 -q normal --time=00:15:00 run_cat_c7ident.sbatch OUT_JSON NAME=DIR [NAME=DIR ...]
D=${PETS_ROOT:-/scratch/CLUSTER/$USER/claude-pets}
type module >/dev/null 2>&1 || source /etc/profile
module load gcc/11.5.0 cuda/12.1.1 || { echo 'module load failed'; exit 1; }
set -u
export PATH=$D/env-lab4d/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME PYTHONPATH
export TORCH_HOME=$D/cache/torch MPLCONFIGDIR=$D/cache/mpl
cd $D/code/lab4d || exit 2
echo "c7ident $* $(hostname) $(date)"
python $D/tools/c7_identity.py $D/experiments_cat/cat-c73/fg-skel-hold-r120 "$@" || { echo "identity failed"; exit 4; }
echo "DONE c7ident $(date)"
