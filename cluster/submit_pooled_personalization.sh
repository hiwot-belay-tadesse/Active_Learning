#!/bin/bash
# Submit the pooled-personalisation experiment, one SLURM array task per sensor setting.
# Run from the REPO ROOT.
#
#   ./cluster/submit_pooled_personalization.sh                  # 7 run tasks + finalize
#   DRY=1 ./cluster/submit_pooled_personalization.sh            # print the commands, submit nothing
#   SETTINGS="Acc EF" ./cluster/submit_pooled_personalization.sh         # just two settings
#   DATASET=arwise ./cluster/submit_pooled_personalization.sh   # the ArWISE cohort instead
#   #   SEEDS=1 MAX_TARGETS=5 SETTINGS=Acc TAG=smoke ./cluster/submit_pooled_personalization.sh
#
# WHY ONE TASK PER SENSOR SETTING, and not per target or per seed:
# the seven settings are seven independent experiments -- different feature columns, different
# eligible targets, different usable sources -- and each writes its own shard under
# <out>/shards/scores_<Setting>.csv, so no two tasks ever touch the same file. Splitting finer
# would not help: within a setting the cohort is loaded once and the per-source query sequences
# are computed ONCE and reused by every target, which is most of the saving. Splitting by target
# would recompute those 675 sequences per task.
#
# Two stages, chained with --dependency so a failure upstream stops the rest:
#   1. run         array 0-N, hours     one sensor setting each, writes a shard
#   2. finalize    one job, ~2 min      merges the shards, writes the tables and figures
#
# The donor-distance matrix stage is gone: the experiment is now personal pool vs shared pool,
# and neither arm picks donors, so nothing reads it. similarity.py is still there as a
# standalone tool if the donor-selection question comes back.
#
#SBATCH -N 1
#SBATCH -p shared
#SBATCH -o cluster/logs/pooled_personalization/%x_%A_%a.out
#SBATCH -e cluster/logs/pooled_personalization/%x_%A_%a.err

set -euo pipefail

# ------------------------------------------------------------------ the experiment
# Which corpus. Everything below that is corpus-specific -- the sensor settings, the labels,
# the protocol and the resources -- picks its default from this, so switching datasets is one
# variable rather than five. Anything set explicitly still wins.
#   extrasensory  60 participants, one row per MINUTE, 7 sensor settings, pools of ~4k rows
#   arwise         9 participants, one row per BURST (the 5 CSV rows the feature generator
#                  emits per watch wake-up collapse to one), 6 settings, pools of ~200-330
DATASET=${DATASET:-extrasensory}

if [ "$DATASET" = "arwise" ]; then
    SETTINGS=${SETTINGS:-"Acc Gyro Att Loc Clock EF"}
    # MAPPING=1 folds the raw self-reported strings into the 12 published categories (the
    # generator repo's data/activity_mapping.csv). The released CSVs hold raw strings, so
    # without it Walk, Run, Soccer, Bike and Exercise are five separate labels. It roughly
    # doubles the eligible (label, target) pairs: 17 -> 23 at the 10/10/10 floor.
    # UNMAPPED decides the 7 strings the file does not cover: keep | drop | other.
    MAPPING=${MAPPING:-}
    UNMAPPED=${UNMAPPED:-keep}
    # labels present in >= 5 of the 9 participants; screen with
    #   $AL_PYTHON -m pooled_personalization.arwise [--label_mapping]
    if [ -n "$MAPPING" ]; then
        LABELS=${LABELS:-${LABEL:-"label:Work label:Relax label:Eat label:Exercise"}}
    else
        LABELS=${LABELS:-${LABEL:-"label:Work label:Relax label:Eat label:Walk label:Socialize label:Drive"}}
    fi
    # the pools are an order of magnitude smaller than ExtraSensory's, so the ladder starts
    # finer and 160 is already most of a participant's pool rather than 4% of it
    N_INIT=${N_INIT:-5}
    BATCH=${BATCH:-5}
    BUDGETS=${BUDGETS:-"0 5 10 20 40 80 160"}
    # 9 files and ~2.3k labelled bursts: minutes, not hours. EF is 38 columns, not 175.
    CPUS=${CPUS:-4}
    TIME=${TIME:-0-06:00}
    MEM=${MEM:-8000}
fi

SETTINGS=${SETTINGS:-"Acc Gyro WAcc Loc Aud PS EF"}
# One or more target labels. With several, the array indexes (LABEL x SETTING) pairs and each
# label gets its own results/<label>/ tree. Screen first -- most of ExtraSensory's 51 labels have
# too few eligible targets to be worth a task:
#     python -m pooled_personalization.screen_labels
#     LABELS="$(python -m pooled_personalization.screen_labels --min_targets 15 | tail -1)" \
#       ./cluster/submit_pooled_personalization.sh
LABELS=${LABELS:-${LABEL:-label:LOC_main_workplace label:LOC_home label:IN_A_MEETING label:SLEEPING label:LYING_DOWN label:COMPUTER_WORK}}
# main.py's pool strategies, minus the laplace* arms (they need the mixed-effects
# Laplace posterior, which this protocol's plain LogisticRegression does not have)
ACQ=${ACQ:-"random margin coreset typiclust probcover eer"}
SEEDS=${SEEDS:-20}
# Scored budgets. The default ladder belongs to the DEFAULT protocol (seed 10, +10/round, to
# 160). When any protocol flag is set -- N_INIT / BATCH / MAX_BUDGET / BUDGET_EVERY -- leave this
# empty so experiment.py derives a ladder that matches: passing an explicit --budgets makes it
# skip that derivation, which silently ignored MAX_BUDGET and scored the fine-grained
# incremental run at the same six coarse points as the batch-10 one.
BUDGETS=${BUDGETS:-}
# 0 = every eligible target. Set it small (with TAG) to smoke-test a submission in minutes.
MAX_TARGETS=${MAX_TARGETS:-0}
# The protocol knobs. Defaults reproduce the runs already on disk: 10 seed labels, batches of
# 10, scored at 0/10/20/40/80/160. The "incremental" variant is
#     N_INIT=2 BATCH=1 MAX_BUDGET=150 TAG=incr
# which starts from one positive and one negative and buys a single label per round. TAG is what
# keeps it in its own results/<label>_<tag>/ tree -- without it the shards would overwrite the
# existing run, which has the same filenames.
# NO_CLOCK=1 drops discrete:time_of_day from PS and EF. Always pair it with its own TAG --
# the feature set differs, so the shards are not interchangeable with a full-feature run.
NO_CLOCK=${NO_CLOCK:-}
# NO_GLOBAL=1 runs the PERSONAL arm only. The global arm is what makes a long ladder
# impossible -- its pool is 141k-249k rows, so labelling it out at 10/round is ~19,000 rounds
# against the personal pool's ~390 -- so a deep-budget run is personal-only by necessity.
# It also skips the query log, which only ever logged the global arm.
NO_GLOBAL=${NO_GLOBAL:-}
N_INIT=${N_INIT:-}
BATCH=${BATCH:-}
MAX_BUDGET=${MAX_BUDGET:-}
BUDGET_EVERY=${BUDGET_EVERY:-}
TAG=${TAG:-}

if [ -z "$BUDGETS" ] && [ -z "${N_INIT}${BATCH}${MAX_BUDGET}${BUDGET_EVERY}" ]; then
    BUDGETS="0 10 20 40 80 160"
fi

# ------------------------------------------------------------------ resources
# joblib fans out over targets inside the task, so the task needs real cores. BLAS stays at one
# thread per worker (set below) -- nested parallelism would oversubscribe and run slower.
CPUS=${CPUS:-8}
# EF is 175 columns and condition B "full" fits on ~162k rows; it dominates the wall clock.
# The single-sensor settings are closer to 20-40 min at CPUS=8.
# 12 arms (2 pools x 6 acquisitions) x 20 seeds = 240 runs per target per setting, ~8x the
# 3-acquisition/5-seed version, and typiclust/probcover/eer cost far more per round than the
# first three. EF is the one to watch. Raise this rather than let the array wall-clock out.
TIME=${TIME:-1-00:00}
# Each joblib worker gets its own pickled copy of the cohort (~340 MB of float32 features across
# all seven settings), plus the stacked source block for condition B "full".
MEM=${MEM:-32000}

[ -d pooled_personalization ] || {
    echo "run this from the repo root (no pooled_personalization/ here)" >&2; exit 1; }
: "${AL_PYTHON:?set it to your python, e.g. export AL_PYTHON=\$HOME/.conda/envs/AL2/bin/python}"

out_for() {   # label -> results folder, one tree per label
    # must match experiment.py's own default, which prefixes any non-ExtraSensory corpus so
    # two datasets sharing a label name cannot write into the same tree
    pre=""
    [ "$DATASET" != "extrasensory" ] && pre="${DATASET}_"
    echo "pooled_personalization/results/${pre}$(echo "${1#label:}" \
          | tr '[:upper:]' '[:lower:]')${TAG:+_$TAG}"
}

# ------------------------------------------------------------------ submit, or run as the job
# Nothing on the command line: this is the login-node pass, so chain the three stages.
if [ $# -eq 0 ]; then
    mkdir -p cluster/logs/pooled_personalization
    read -r -a S <<< "$SETTINGS"
    read -r -a L <<< "$LABELS"
    N=$(( ${#S[@]} * ${#L[@]} ))

    echo "dataset  : $DATASET${MAPPING:+   12-category mapping, unmapped=$UNMAPPED}"
    echo "settings : ${S[*]}"
    echo "labels   : ${#L[@]} -> ${L[*]}"
    echo "tasks    : ${#L[@]} labels x ${#S[@]} settings = $N"
    echo "protocol : seed ${N_INIT:-10} + ${BATCH:-10}/round, to ${MAX_BUDGET:-160}${NO_CLOCK:+   NO CLOCK}${NO_GLOBAL:+   PERSONAL ONLY}${TAG:+   tag=$TAG}"
    [ -n "$BUDGETS" ] && echo "budgets  : $BUDGETS"
    echo "out      : $(out_for "${L[0]}")$([ ${#L[@]} -gt 1 ] && echo " ... (one tree per label)")"
    echo

    DEP=""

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
    echo "results:  <out>/scores_long.csv, <out>/{personal,global}/figures/"
    echo "partial:  \$AL_PYTHON -m pooled_personalization.experiment --merge_only --out <out>"
    exit 0
fi

STAGE=$1

# one BLAS thread per joblib worker; otherwise each worker spawns a thread per visible CPU and
# the task oversubscribes its own allocation
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# The corpora are not in the repo; point these at them on the cluster. Each loader falls back
# to ../../Banaware_AL-2/DATA/<corpus> next to the repo, which is a laptop layout.
# export ES_DATA_DIR=/n/holylabs/.../ExtraSensory
# ARWISE_DATA_DIR is the COHORT directory holding the CSVs (c08/), not the ArWISE/ parent:
# export ARWISE_DATA_DIR=/n/holylabs/.../ArWISE/c08
# Several cohorts, comma-separated, load as ONE pooled cohort (ids keep their cohort prefix):
# export ARWISE_DATA_DIR=/n/holylabs/.../ArWISE/c09,/n/holylabs/.../ArWISE/c10
# c09 and c10 are the CONTINUOUS regime -- every row a ~60 s window stepped 1 s -- so the
# reader thins them to non-overlapping windows. That is ~60x fewer rows, but reading them
# costs real memory: c09.p002 alone is 4.5M rows, so MEM=8000 is not enough. Use MEM>=32000.
# Unset writes the parsed-cohort cache under the repo; set it to move it onto scratch.
# export PP_CACHE_DIR=/n/holyscratch01/.../pp_cache

case "$STAGE" in
  --run)
      read -r -a S <<< "$SETTINGS"
      read -r -a L <<< "$LABELS"
      i="${SLURM_ARRAY_TASK_ID:-0}"
      # row-major over (label, setting): consecutive tasks share a label, so the cohort cache
      # for that label is written once and reused by its other settings
      LABEL="${L[$(( i / ${#S[@]} ))]}"
      SETTING="${S[$(( i % ${#S[@]} ))]}"
      OUT="$(out_for "$LABEL")"
      echo "task $i: label=$LABEL setting=$SETTING cpus=${SLURM_CPUS_PER_TASK:-$CPUS} out=$OUT"
      # --resume makes a requeued or resubmitted task a no-op once its shard exists, so the
      # whole array can be resubmitted after a partial failure without redoing finished work.
      exec "$AL_PYTHON" -u -m pooled_personalization.experiment \
          --dataset "$DATASET" \
          --label "$LABEL" \
          --settings "$SETTING" \
          --acq $ACQ \
          --seeds "$SEEDS" \
          ${BUDGETS:+--budgets $BUDGETS} \
          --max_targets "$MAX_TARGETS" \
          ${N_INIT:+--n_init "$N_INIT"} \
          ${BATCH:+--batch "$BATCH"} \
          ${MAX_BUDGET:+--max_budget "$MAX_BUDGET"} \
          ${BUDGET_EVERY:+--budget_every "$BUDGET_EVERY"} \
          ${NO_CLOCK:+--no_clock} \
          ${MAPPING:+--label_mapping --unmapped "$UNMAPPED"} \
          ${NO_GLOBAL:+--no_global_pool} \
          ${TAG:+--tag "$TAG"} \
          --jobs "${SLURM_CPUS_PER_TASK:-$CPUS}" \
          --out "$OUT" \
          --resume
      ;;

  --finalize)
      read -r -a L <<< "$LABELS"
      for lab in "${L[@]}"; do
          OUT="$(out_for "$lab")"
          [ -d "$OUT/shards" ] || { echo "no shards for $lab, skipping"; continue; }
          echo "=== $lab -> $OUT ==="
          # a label whose settings all came back empty has nothing to merge; keep going rather
          # than fail the whole finalize for one unusable label
          "$AL_PYTHON" -u -m pooled_personalization.experiment --merge_only --out "$OUT" || continue
          "$AL_PYTHON" -u -m pooled_personalization.analyze "$OUT" || continue
          "$AL_PYTHON" -u -m pooled_personalization.plots "$OUT" || true
      done
      ;;

  *)
      echo "unknown stage: $STAGE (expected --run or --finalize)" >&2
      exit 1
      ;;
esac
