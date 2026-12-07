#!/bin/bash
# Submit the pooled-personalisation experiment, one SLURM array task per sensor setting.
# Run from the REPO ROOT.
#
#   ./cluster/submit_pooled_personalization.sh                  # similarity + 7 tasks + finalize
#   DRY=1 ./cluster/submit_pooled_personalization.sh            # print the commands, submit nothing
#   SETTINGS="Acc EF" ./cluster/submit_pooled_personalization.sh         # just two settings
#   DISTANCE_MODE=per_setting ./cluster/submit_pooled_personalization.sh # C ranks donors in the
#                                                                        # model's own feature space
#   SEEDS=1 MAX_TARGETS=5 SETTINGS=Acc TAG=smoke ./cluster/submit_pooled_personalization.sh
#   SKIP_SIMILARITY=1 ./cluster/submit_pooled_personalization.sh         # matrix already on disk
#
# WHY ONE TASK PER SENSOR SETTING, and not per target or per seed:
# the seven settings are seven independent experiments -- different feature columns, different
# eligible targets, different usable sources -- and each writes its own shard under
# <out>/shards/scores_<Setting>.csv, so no two tasks ever touch the same file. Splitting finer
# would not help: within a setting the cohort is loaded once and the per-source query sequences
# are computed ONCE and reused by every target, which is most of the saving. Splitting by target
# would recompute those 675 sequences per task.
#
# Three stages, chained with --dependency so a failure upstream stops the rest:
#   1. similarity  one job, ~4 min      builds the label-free donor-distance matrix
#   2. run         array 0-N, hours     one sensor setting each, writes a shard
#   3. finalize    one job, ~2 min      merges the shards, writes the tables and figures
#
#SBATCH -N 1
#SBATCH -p shared
#SBATCH -o cluster/logs/pooled_personalization/%x_%A_%a.out
#SBATCH -e cluster/logs/pooled_personalization/%x_%A_%a.err

set -euo pipefail

# ------------------------------------------------------------------ the experiment
SETTINGS=${SETTINGS:-"Acc Gyro WAcc Loc Aud PS EF"}
LABEL=${LABEL:-label:COMPUTER_WORK}
ACQ=${ACQ:-"random margin coreset"}
SEEDS=${SEEDS:-5}
BUDGETS=${BUDGETS:-"0 10 20 40 80 160"}
# 0 = every eligible target. Set it small (with TAG) to smoke-test a submission in minutes.
MAX_TARGETS=${MAX_TARGETS:-0}
TAG=${TAG:-}
# "shared"      one matrix for all settings -- the protocol's choice. Donor choice is a property
#               of the person, so a difference between Acc and Gyro is attributable to the sensor
#               alone, the donors having stayed put.
# "per_setting" similarity measured in the same features the classifier trains on. C then really
#               means "nearest in the space this model uses", at the cost of the donor list
#               co-varying with the setting.
DISTANCE_MODE=${DISTANCE_MODE:-shared}
SKIP_SIMILARITY=${SKIP_SIMILARITY:-0}

# ------------------------------------------------------------------ resources
# joblib fans out over targets inside the task, so the task needs real cores. BLAS stays at one
# thread per worker (set below) -- nested parallelism would oversubscribe and run slower.
CPUS=${CPUS:-8}
# EF is 175 columns and condition B "full" fits on ~162k rows; it dominates the wall clock.
# The single-sensor settings are closer to 20-40 min at CPUS=8.
TIME=${TIME:-0-08:00}
# Each joblib worker gets its own pickled copy of the cohort (~340 MB of float32 features across
# all seven settings), plus the stacked source block for condition B "full".
MEM=${MEM:-32000}
SIM_TIME=${SIM_TIME:-0-01:00}
SIM_MEM=${SIM_MEM:-16000}

[ -d pooled_personalization ] || {
    echo "run this from the repo root (no pooled_personalization/ here)" >&2; exit 1; }
: "${AL_PYTHON:?set it to your python, e.g. export AL_PYTHON=\$HOME/.conda/envs/AL2/bin/python}"

OUT=${OUT:-pooled_personalization/results/$(echo "${LABEL#label:}" | tr '[:upper:]' '[:lower:]')${TAG:+_$TAG}}
SIMDIR=${SIMDIR:-pooled_personalization/similarity}
if [ "$DISTANCE_MODE" = "per_setting" ]; then
    DISTANCE="$SIMDIR/per_setting"           # a DIRECTORY: one matrix per setting
else
    DISTANCE="$SIMDIR/mmd_global_combined.csv"
fi

# ------------------------------------------------------------------ submit, or run as the job
# Nothing on the command line: this is the login-node pass, so chain the three stages.
if [ $# -eq 0 ]; then
    mkdir -p cluster/logs/pooled_personalization
    read -r -a S <<< "$SETTINGS"
    N=${#S[@]}

    echo "settings : ${S[*]}  (${N} array tasks)"
    echo "label    : $LABEL"
    echo "distance : $DISTANCE  (mode=$DISTANCE_MODE)"
    echo "out      : $OUT"
    echo

    # "is the matrix there" is per-file, not per-directory: in per_setting mode an existing but
    # half-built per_setting/ would otherwise look complete and the run tasks would die one by
    # one on a missing CSV, hours into the queue.
    HAVE=1
    if [ "$DISTANCE_MODE" = "per_setting" ]; then
        for g in "${S[@]}"; do
            [ -f "$DISTANCE/mmd_${g}_combined.csv" ] || { HAVE=0; break; }
        done
    else
        [ -f "$DISTANCE" ] || HAVE=0
    fi

    DEP=""
    if [ "$SKIP_SIMILARITY" = "0" ] && [ "$HAVE" = "0" ]; then
        echo "sbatch -J pp_sim -t $SIM_TIME --mem=$SIM_MEM $0 --similarity"
        if [ "${DRY:-0}" != "1" ]; then
            SIM_ID=$(sbatch --parsable -J pp_sim -t "$SIM_TIME" --mem="$SIM_MEM" \
                        -c 1 "$0" --similarity)
            echo "  -> job $SIM_ID"
            DEP="--dependency=afterok:$SIM_ID"
        fi
    else
        echo "similarity: $DISTANCE already present (or SKIP_SIMILARITY=1), not rebuilding"
    fi

    echo "sbatch -J pp_run -t $TIME --mem=$MEM -c $CPUS --array=0-$((N - 1)) $DEP $0 --run"
    if [ "${DRY:-0}" != "1" ]; then
        RUN_ID=$(sbatch --parsable -J pp_run -t "$TIME" --mem="$MEM" -c "$CPUS" \
                    --array=0-$((N - 1)) $DEP "$0" --run)
        echo "  -> job $RUN_ID"
    fi
    echo "sbatch -J pp_fin -t 0-01:00 --mem=16000 -c 1 --dependency=afterok:\$RUN_ID $0 --finalize"
    if [ "${DRY:-0}" != "1" ]; then
        FIN_ID=$(sbatch --parsable -J pp_fin -t 0-01:00 --mem=16000 -c 1 \
                    --dependency=afterok:"$RUN_ID" "$0" --finalize)
        echo "  -> job $FIN_ID"
    fi

    echo
    echo "watch:    squeue -u \$USER"
    echo "results:  $OUT/scores_long.csv, $OUT/figures/"
    echo "partial:  \$AL_PYTHON -m pooled_personalization.experiment --merge_only --out $OUT"
    exit 0
fi

STAGE=$1

# one BLAS thread per joblib worker; otherwise each worker spawns a thread per visible CPU and
# the task oversubscribes its own allocation
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# The ExtraSensory CSVs are not in the repo; point this at them on the cluster.
# export ES_DATA_DIR=/n/holylabs/.../ExtraSensory
# Unset writes the parsed-cohort cache under the repo; set it to move it onto scratch.
# export PP_CACHE_DIR=/n/holyscratch01/.../pp_cache

case "$STAGE" in
  --similarity)
      echo "building the donor-distance matrix (label-free, pool rows only)"
      if [ "$DISTANCE_MODE" = "per_setting" ]; then
          exec "$AL_PYTHON" -u -m pooled_personalization.similarity \
              --label "$LABEL" --out "$SIMDIR" --per_setting --settings $SETTINGS
      else
          exec "$AL_PYTHON" -u -m pooled_personalization.similarity \
              --label "$LABEL" --out "$SIMDIR"
      fi
      ;;

  --run)
      read -r -a S <<< "$SETTINGS"
      i="${SLURM_ARRAY_TASK_ID:-0}"
      SETTING="${S[$i]}"
      echo "task $i: setting=$SETTING  cpus=${SLURM_CPUS_PER_TASK:-$CPUS}  out=$OUT"
      # --resume makes a requeued or resubmitted task a no-op once its shard exists, so the
      # whole array can be resubmitted after a partial failure without redoing finished work.
      exec "$AL_PYTHON" -u -m pooled_personalization.experiment \
          --label "$LABEL" \
          --settings "$SETTING" \
          --acq $ACQ \
          --seeds "$SEEDS" \
          --budgets $BUDGETS \
          --max_targets "$MAX_TARGETS" \
          --distance "$DISTANCE" \
          --jobs "${SLURM_CPUS_PER_TASK:-$CPUS}" \
          --out "$OUT" \
          --resume
      ;;

  --finalize)
      echo "merging shards and writing tables + figures"
      "$AL_PYTHON" -u -m pooled_personalization.experiment --merge_only --out "$OUT"
      "$AL_PYTHON" -u -m pooled_personalization.analyze "$OUT"
      exec "$AL_PYTHON" -u -m pooled_personalization.plots "$OUT"
      ;;

  *)
      echo "unknown stage: $STAGE (expected --similarity, --run or --finalize)" >&2
      exit 1
      ;;
esac
