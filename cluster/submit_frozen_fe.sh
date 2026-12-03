#!/bin/bash
# Submit frozen_fe_al.py, one SLURM job per (label_rule, pool). Run from the REPO ROOT.
#
#   ./cluster/submit_frozen_fe.sh                  # 4 jobs, all splits inside each
#   ./cluster/submit_frozen_fe.sh --by-split       # job array: one task per split, per config
#   DRY=1 ./cluster/submit_frozen_fe.sh            # print the commands, submit nothing
#   RULES=pooled POOLS=cohort ./cluster/submit_frozen_fe.sh      # just one configuration
#   TARGET=walking BLOCK=5 ./cluster/submit_frozen_fe.sh         # any setting below is an env var
#   N_SLOPES=0 TIME=0-12:00 ./cluster/submit_frozen_fe.sh        # every feature a random slope
#   MAX_TARGETS=2 N_SPLITS=1 TAG=smoke ./cluster/submit_frozen_fe.sh   # check it runs, cheaply
#   STAGE1_COHORT=all TIME=0-01:00 ./cluster/submit_frozen_fe.sh  # one shared frozen population
#   STAGE1_COHORT=seed ./cluster/submit_frozen_fe.sh   # freeze on the 86 seed labels alone, so
#                                                      # the AL budget is all that separates arms
#
# With no argument it submits itself once per (rule, pool); SLURM then re-enters it with those
# two as $1 $2. Each configuration gets its own run folder, derived by paths.run_id from the
# settings, so no two jobs share a CSV.
#
# WHY EVERY METHOD STAYS IN ONE JOB, unlike submit_pooled_lr.sh, which splits by method:
# stage 1 is a leave-the-target-out BinomialBayesMixedGLM fit, ~16-22 s per target at
# N_SLOPES=5, and it is the run's whole cost. It does not depend on the acquisition, so
# frozen_fe_al.py fits it ONCE per target and shares it across --methods. Submitting one job
# per method would refit it five times over and multiply the bill by five for nothing. The five
# arms therefore land in ONE folder per configuration; plots/per_person_grid.py reads them from
# there directly rather than needing its sibling merge.
#
#SBATCH -n 1
#SBATCH -N 1
#SBATCH -p shared
#SBATCH -o cluster/logs/frozen_fe/%x_%j.out
#SBATCH -e cluster/logs/frozen_fe/%x_%j.err

set -euo pipefail

# ------------------------------------------------------------------ the experiment
# The 2x2 of the specification: `pooled` lets another participant's label move the target's
# deviation, `own` pays for it and ignores it; `cohort` queries everyone's rows, `personal`
# only the target's. With SEED_SOURCE=cohort all four differ from round 0.
RULES=${RULES:-"pooled own"}
POOLS=${POOLS:-"cohort personal"}
METHODS=${METHODS:-"coreset typiclust probcover uncertainty random"}
N_SPLITS=${N_SPLITS:-20}
TARGET=${TARGET:-computer_work}
BLOCK=${BLOCK:-15}
ROUNDS=${ROUNDS:-10}
BATCH=${BATCH:-3}
# 5 selected features carry a random slope (the repo's convention). 0 is every feature -- the
# literal specification, and a far slower stage 1: raise TIME with it.
N_SLOPES=${N_SLOPES:-5}
# The initial labelled set: N_SEED_PER_CLASS of EACH class from EVERY participant, the target
# included -- one positive and one negative each by default. `cohort` drops the class balance,
# `self` takes N_SEED of the target's own days instead.
SEED_SOURCE=${SEED_SOURCE:-cohort_balanced}
N_SEED_PER_CLASS=${N_SEED_PER_CLASS:-1}
N_SEED_PER_PERSON=${N_SEED_PER_PERSON:-2}
N_SEED=${N_SEED:-3}
N_SEED_POS=${N_SEED_POS:-1}
# Whose rows stage 1 fits on. `loo` is the specification: every participant except the
# target, one fit per target, ~13 min per split. `all` includes the target, so beta_hat is the
# same for everyone and is fitted ONCE per split -- minutes instead, at the price of the
# target's own training labels being in the frozen population. Only `all` is marked in the
# folder name (_s1-all), so loo folders keep the names they already have.
STAGE1_COHORT=${STAGE1_COHORT:-all}
# Stage 1's fitter. `map` is utility.fit_mixed's literal call and collapses every variance
# component on this data (see frozen_fe_al.py's docstring) -- do not change this casually.
STAGE1_FIT=${STAGE1_FIT:-vb}
FE_P=${FE_P:-1.0}
VCP_P=${VCP_P:-0.5}
SEED=${SEED:-0}
TAG=${TAG:-}
# 0 = every eligible target. Set it to 1 or 2 to smoke-test a submission in minutes before
# committing the whole array: the folder it writes is the SAME one the real run resumes into,
# so use TAG too, or delete it afterwards.
MAX_TARGETS=${MAX_TARGETS:-0}
# Passed on the sbatch COMMAND LINE, which overrides an #SBATCH directive, so a slow
# configuration does not need this file edited. One array task is 43 targets x one split:
# ~13 min at N_SLOPES=5, much longer at 0.
TIME=${TIME:-0-04:00}
MEM=${MEM:-8000}

[ -f frozen_fe_al.py ] || { echo "run this from the repo root (no frozen_fe_al.py here)" >&2;
                            exit 1; }
: "${AL_PYTHON:?set it to your python, e.g. export AL_PYTHON=\$HOME/.conda/envs/AL2/bin/python}"

# ------------------------------------------------------------------ submit, or run as the job
BY_SPLIT=0
case "${1:-}" in
    --by-split) BY_SPLIT=1; shift ;;
esac

# Nothing left on the command line: this is the login-node pass, so submit one job per config.
if [ $# -eq 0 ]; then
    mkdir -p cluster/logs/frozen_fe
    # A string, not an array: "${a[@]-}" on an empty array is one EMPTY argument, which sbatch
    # reads as the script name. Unquoted and empty, this expands to nothing.
    ARRAY=""
    [ "$BY_SPLIT" = "1" ] && ARRAY="--array=0-$((N_SPLITS - 1))"
    # paths.run_id sorts the method list into the folder name; mirror that here so the echoed
    # path is the one the job will actually write to.
    MSORT=$(printf '%s\n' $METHODS | sort | paste -sd- -)
    for rule in $RULES; do
        for pool in $POOLS; do
            # mirrors frozen_fe_al.py's own folder tag: `loo` is unmarked so the folders
            # written before --stage1_cohort existed keep their names, `all` and `seed` are
            # marked so the three designs never land in the same directory
            S1=""
            [ "$STAGE1_COHORT" = "all" ] && S1="_s1-all"
            [ "$STAGE1_COHORT" = "seed" ] && S1="_s1-seed"
            SUFFIX="${rule}-${pool}_seed-${SEED_SOURCE}${S1}${TAG:+_$TAG}"
            echo "sbatch -J ffe_${rule}-${pool} -t $TIME --mem=$MEM ${ARRAY} $0 ${rule} ${pool}" \
                "-> results/${TARGET}/frozen_fe/${TARGET}_w${BLOCK}_${MSORT}_r${ROUNDS}x${BATCH}_s${N_SLOPES}_${SUFFIX}"
            [ "${DRY:-0}" = "1" ] || sbatch -J "ffe_${rule}-${pool}" -t "$TIME" --mem="$MEM" \
                $ARRAY "$0" "${rule}" "${pool}"
        done
    done
    echo "when the queue drains:  \$AL_PYTHON paths.py --reindex"
    exit 0
fi

LABEL_RULE=$1
POOL=$2

# one core per job; BLAS would otherwise spawn a thread per visible CPU
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# The ExtraSensory CSVs are not in the repo; point this at them on the cluster.
# export ES_DATA_DIR=/n/holylabs/.../ExtraSensory
# Unset writes under the repo; set it to move the results tree onto scratch.
# export AL_RESULTS_DIR=/n/holyscratch01/.../Active_Learning_results

# An array task owns one split; a plain job walks every split itself.
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    FIRST=$SLURM_ARRAY_TASK_ID
    HOWMANY=1
else
    FIRST=0
    HOWMANY=$N_SPLITS
fi

exec "$AL_PYTHON" -u frozen_fe_al.py \
    --label_rule "$LABEL_RULE" --pool "$POOL" \
    --methods $METHODS \
    --first_split "$FIRST" --splits "$HOWMANY" \
    --target "$TARGET" --block "$BLOCK" \
    --rounds "$ROUNDS" --batch "$BATCH" \
    --n_slopes "$N_SLOPES" \
    --seed_source "$SEED_SOURCE" \
    --n_seed_per_class "$N_SEED_PER_CLASS" \
    --n_seed_per_person "$N_SEED_PER_PERSON" \
    --n_seed "$N_SEED" --n_seed_pos "$N_SEED_POS" \
    --stage1_cohort "$STAGE1_COHORT" \
    --stage1_fit "$STAGE1_FIT" \
    --fe_p "$FE_P" --vcp_p "$VCP_P" \
    --seed "$SEED" \
    --max_targets "$MAX_TARGETS" \
    ${TAG:+--tag "$TAG"} \
    --resume \
    --no_index
