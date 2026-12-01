#!/bin/bash
# SFT of FossilVL on composition for several vlm-tuning encoders, one array task per encoder (entry of NAMES):
# trainFossilVL.py, then generate.py on the val and train splits with the last checkpoint. Submit from the
# repository root:
#   sbatch geo/slurm/train_generate_array.sbatch
# Adding an encoder: append it to NAMES and set --array=0-<number of names - 1>.
#SBATCH --job-name=fossilvl-sft
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1          # one torchrun; it starts the 4 GPU processes
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --account=tornado
#SBATCH --array=0-3                  # one task per entry of NAMES; add %N to run at most N at once
#SBATCH --output=logs/sft-%A_%a.out
##SBATCH --partition=tc

set -eo pipefail
. ~/.bashrc
conda activate cap
# proxy host and NO_PROXY are set in the cap env (conda env config vars); USER and PASSWORD come from the submit shell
export HTTP_PROXY=http://$USER:$PASSWORD@${PROXY_HOST:?set PROXY_HOST in the cap env}
export HTTPS_PROXY=$HTTP_PROXY
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
set -u

NAMES=(
  'GEOv4-DINO2048-192-t100-r32-a64-lr1-composition-augsoft-long'
  'GEOv4-DINO1024-192-t100-r32-a64-lr4-composition'
  'FOSSIL512-E5-linear+both16-composition-aug-long'
  'FOSSIL512-E5-linear+both16-composition-long'
)
NAME=${NAMES[$SLURM_ARRAY_TASK_ID]}
ENCODER=/nethome/recpinfo/users/fibz/data/checkpoint/vlm-finetuning/${NAME}/config.yaml
SAVE=/nethome/recpinfo/users/fibz/data/checkpoints/fossil/geov4/${NAME}-PetroQWEN3_06B-10e-q32
CAMPO=composition

mkdir -p logs
echo "task $SLURM_ARRAY_TASK_ID: $NAME -> $SAVE"

# --standalone: a free rendezvous port, so two tasks on the same node do not collide
torchrun --standalone --nproc_per_node=4 geo/trainFossilVL.py \
    --conf geo/config/base.yaml \
    --config "$ENCODER" \
    --save_path "$SAVE" \
    --campo "$CAMPO"

for SPLIT in val train; do
    python geo/generate.py \
        --model "$SAVE" \
        --split "$SPLIT" \
        --ckpt last \
        --campo "$CAMPO"
done
