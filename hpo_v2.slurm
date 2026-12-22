#!/bin/bash
# =============================================================================
# SLURM array job - BA-HPO v3
# Grant: pl0844-03 | Eagle cluster, PCSS Poznan
# =============================================================================
# FIX 5: the array size is NOT set in this file any more.
#
# The old script carried `#SBATCH --array=1-${N_WORKERS}%${N_WORKERS}` in its
# body. sbatch reads #SBATCH directives before the shell runs and stops reading
# at the first executable line, so that directive never expanded and never
# applied. Several April jobs therefore ran at a concurrency that disagreed
# with the W recorded in their own filenames.
#
# Pass the array on the command line instead, where it is visible in SubmitLine
# and in sacct:
#
#   sbatch --array=1-5%5   hpo_v2.slurm tpe    none 5  0 cifar10
#   sbatch --array=1-40%40 hpo_v2.slurm random asha 40 0 cifar10
#                                       ^      ^    ^  ^
#                                  sampler  pruner  W  replicate seed
#
# W and the array size must agree. The guard below refuses the job if they do
# not, which is the whole point of the fix.
# =============================================================================

#SBATCH --job-name=bahpo3
#SBATCH --account=pl0844-03
#SBATCH --partition=tesla
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/storage_6/project_data/pl0844-03/hpo/logs/%x_%A_%a.out
#SBATCH --error=/mnt/storage_6/project_data/pl0844-03/hpo/logs/%x_%A_%a.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=yad123@eagle.man.poznan.pl

set -euo pipefail

SAMPLER="${1:?sampler required: random|tpe|cmaes}"
PRUNER="${2:?pruner required: none|asha|median|hyperband}"
N_WORKERS="${3:?worker count required}"
SEED="${4:-0}"
DATASET="${5:-cifar10}"

# ---- guard: requested W must equal the array size actually granted ----------
if [[ "${SLURM_ARRAY_TASK_COUNT:-}" != "$N_WORKERS" ]]; then
  echo "FATAL: W=$N_WORKERS but SLURM_ARRAY_TASK_COUNT=${SLURM_ARRAY_TASK_COUNT:-unset}." >&2
  echo "       Submit with --array=1-${N_WORKERS}%${N_WORKERS}" >&2
  exit 2
fi

PROJECT_DIR="/mnt/storage_6/project_data/pl0844-03/hpo"
VENV="/mnt/storage_6/project_data/pl0844-03/env/hpo"
DATA_DIR="$PROJECT_DIR/data"
CELL="${SAMPLER}_${PRUNER}_${DATASET}_w${N_WORKERS}_s${SEED}"
RESULTS_DIR="$PROJECT_DIR/results/$CELL"
DB_PATH="$PROJECT_DIR/optuna_storage/${CELL}.db"
STUDY_NAME="bahpo3_${CELL}"          # seed is in the name: one study per replicate

mkdir -p "$DATA_DIR" "$RESULTS_DIR" "$PROJECT_DIR/logs" "$PROJECT_DIR/optuna_storage"

echo "============================================================"
echo "  cell      : $CELL"
echo "  array     : task $SLURM_ARRAY_TASK_ID of ${SLURM_ARRAY_TASK_COUNT}"
echo "  job id    : ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
echo "  node      : $SLURMD_NODENAME"
echo "  started   : $(date -Is)"
echo "============================================================"

module purge
module load cuda/12.4.1_550.54.15
source "$VENV/bin/activate"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch;print(f'torch {torch.__version__} cuda={torch.cuda.is_available()}')"

# FIX 8: data must already be on disk. 40 workers calling download=True against
# one directory is a race that corrupts the archive. Run prepare_data.py once.
if [[ ! -d "$DATA_DIR/cifar-10-batches-py" ]]; then
  echo "FATAL: $DATA_DIR not populated. Run: python prepare_data.py --data-dir $DATA_DIR" >&2
  exit 3
fi

cd "$PROJECT_DIR"
python train.py \
    --sampler          "$SAMPLER" \
    --pruner           "$PRUNER" \
    --seed             "$SEED" \
    --dataset          "$DATASET" \
    --n-trials         2 \
    --storage          "sqlite:///${DB_PATH}" \
    --study-name       "$STUDY_NAME" \
    --data-dir         "$DATA_DIR" \
    --output-dir       "$RESULTS_DIR" \
    --epochs           30 \
    --timeout          6900 \
    --num-workers      4 \
    --trial-id         "$SLURM_ARRAY_TASK_ID" \
    --parallel-workers "$N_WORKERS"

echo "task $SLURM_ARRAY_TASK_ID finished | exit=$? | $(date -Is)"
