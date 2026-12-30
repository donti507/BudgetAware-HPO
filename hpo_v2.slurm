#!/bin/bash
# BA-HPO worker launch. Grant pl0844-03, Eagle cluster, PCSS Poznan.
#
# One allocation of W tasks, not a job array of size W. A job array is W
# independent jobs that SLURM starts as nodes free, so they trickle in: on
# 2026-12-30 three cells requesting W=5 reached experienced concurrencies of
# 2.12, 1.79 and 1.00. The `%N` suffix caps concurrency, it does not enforce
# it. With --ntasks=W the allocation does not begin until all W GPUs are free,
# so srun starts every worker at once.
#
# --ntasks cannot be set here: sbatch reads #SBATCH lines before the shell
# runs, so a shell variable in one never expands. Pass it on the command line,
# where sacct also records it.
#
#   sbatch --ntasks=5  hpo_v2.slurm tpe    none 5  0 cifar10
#   sbatch --ntasks=40 hpo_v2.slurm random asha 40 0 cifar10
#
# Arguments: sampler pruner W seed dataset
#
# The guard below checks the allocation size. That is necessary but not
# sufficient: confirm experienced concurrency with concurrency.py before
# treating any rung as a measurement of W.

#SBATCH --job-name=bahpo4
#SBATCH --account=pl0844-03
#SBATCH --partition=tesla
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/storage_6/project_data/pl0844-03/hpo/logs/%x_%j.out
#SBATCH --error=/mnt/storage_6/project_data/pl0844-03/hpo/logs/%x_%j.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=yad123@eagle.man.poznan.pl

set -euo pipefail

SAMPLER="${1:?sampler required: random|tpe|cmaes}"
PRUNER="${2:?pruner required: none|asha|median|hyperband}"
N_WORKERS="${3:?worker count required}"
SEED="${4:-0}"
DATASET="${5:-cifar10}"

if [[ "${SLURM_NTASKS:-}" != "$N_WORKERS" ]]; then
  echo "FATAL: W=$N_WORKERS but SLURM_NTASKS=${SLURM_NTASKS:-unset}." >&2
  echo "       Submit with --ntasks=${N_WORKERS}" >&2
  exit 2
fi

PROJECT_DIR="/mnt/storage_6/project_data/pl0844-03/hpo"
VENV="/mnt/storage_6/project_data/pl0844-03/env/hpo"
DATA_DIR="$PROJECT_DIR/data"
CELL="${SAMPLER}_${PRUNER}_${DATASET}_w${N_WORKERS}_s${SEED}"
RESULTS_DIR="$PROJECT_DIR/results/$CELL"
DB_PATH="$PROJECT_DIR/optuna_storage/${CELL}.db"
STUDY_NAME="bahpo4_${CELL}"   # seed in the name: one study per replicate

mkdir -p "$DATA_DIR" "$RESULTS_DIR" "$PROJECT_DIR/logs" "$PROJECT_DIR/optuna_storage"

echo "cell $CELL | $SLURM_NTASKS tasks on $SLURM_JOB_NUM_NODES node(s)"
echo "nodes $SLURM_JOB_NODELIST | job $SLURM_JOB_ID | $(date -Is)"

module purge
module load cuda/12.4.1_550.54.15
source "$VENV/bin/activate"

python -c "import torch; print(f'torch {torch.__version__} cuda={torch.cuda.is_available()}')"

# W workers calling torchvision's download at once corrupts the extraction.
if [[ ! -d "$DATA_DIR/cifar-10-batches-py" ]]; then
  echo "FATAL: $DATA_DIR not populated. Run: python prepare_data.py --data-dir $DATA_DIR" >&2
  exit 3
fi

cd "$PROJECT_DIR"

# SLURM_PROCID (0..W-1) identifies the worker and is expanded inside each
# task's own shell, hence the escaping.
srun --ntasks="$N_WORKERS" --gpus-per-task=1 --cpus-per-task=4 \
  bash -c "python train.py \
    --sampler          '$SAMPLER' \
    --pruner           '$PRUNER' \
    --seed             '$SEED' \
    --dataset          '$DATASET' \
    --n-trials         2 \
    --storage          'sqlite:///${DB_PATH}' \
    --study-name       '$STUDY_NAME' \
    --data-dir         '$DATA_DIR' \
    --output-dir       '$RESULTS_DIR' \
    --epochs           30 \
    --timeout          6900 \
    --num-workers      4 \
    --trial-id         \"\$SLURM_PROCID\" \
    --parallel-workers '$N_WORKERS'"

echo "job $SLURM_JOB_ID finished | $(date -Is)"
