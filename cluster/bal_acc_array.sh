#!/bin/bash
# Balanced-accuracy backfill, one SLURM task per (arm, split). From the REPO ROOT:
#
#     mkdir -p cluster/logs/bal_acc            # SBATCH -o fails if the directory is missing
#     sbatch cluster/bal_acc_array.sh                                   # the r10x3 budget
#     BAL_ACC_BUDGET=r100x3 BAL_ACC_STRIDE=10 sbatch cluster/bal_acc_array.sh
#
# 5 arms x 20 splits = 100 tasks, each one split of one run folder: ~80 s at r10x3, and about
# the same at r100x3 with stride 10 (12 scored rounds out of 101). Every task writes its own
# bal_acc_split<k>.csv, so nothing merges and nothing races -- resubmitting is free, because
# --resume skips a split whose file is already there.
#
# It needs the FINISHED RUNS on disk: per_round_split<k>.csv for the numbers to check against
# and queries_split<k>.csv to rebuild the labelled sets from. Those live under results/, which
# is gitignored, so they arrive from the original cluster run, NOT from the push.
#SBATCH -J bal_acc
#SBATCH -n 1                     # single-threaded statsmodels fit loop
#SBATCH -N 1
#SBATCH -t 0-02:00
#SBATCH -p shared                # not `test`: that partition caps at ~1 h
#SBATCH --mem=16000
#SBATCH -o cluster/logs/bal_acc/out_%A_%a.txt
#SBATCH -e cluster/logs/bal_acc/err_%A_%a.txt
#SBATCH --array=0-99
set -euo pipefail

# one core per task; BLAS would otherwise spawn a thread per visible CPU
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# The ExtraSensory CSVs are not in the repo; point this at them on the cluster.
# export ES_DATA_DIR=/n/holyscratch01/.../ExtraSensory

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
PY="${AL_PYTHON:-$REPO/.venv/bin/python}"
# AL_RESULTS_DIR moves the results tree onto scratch; the runs and the backfill both follow it
RESULTS="${AL_RESULTS_DIR:-$REPO/results}"

ARMS=(random coreset typiclust probcover laplace)
N_SPLITS=20
BUDGET="${BAL_ACC_BUDGET:-r10x3}"
STRIDE="${BAL_ACC_STRIDE:-1}"

i="${SLURM_ARRAY_TASK_ID:-0}"
arm="${ARMS[$((i / N_SPLITS))]}"
split="$((i % N_SPLITS))"
RUN="$RESULTS/computer_work/global/computer_work_w15_${arm}_${BUDGET}_s5"

echo "task $i: arm=$arm split=$split budget=$BUDGET stride=$STRIDE"
echo "run: $RUN"
"$PY" -u bal_acc_backfill.py --run "$RUN" --splits "$split" --stride "$STRIDE" --resume
