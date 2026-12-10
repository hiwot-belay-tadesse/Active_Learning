# Active_Learning -- common commands.
#
#   make run METHOD=coreset SPLITS=20     one acquisition locally, no editing of cluster/run.py
#   make submit                           the whole QUEUE to SLURM
#   make submit ONLY=eu_split0            one job from the QUEUE, to test the setup
#   make submit_cohort                    cohort_al.py to SLURM, one array task per split
#   make dry_cohort                       print that sbatch line, submit nothing
#   make submit_frozen                    frozen_mixed_al.py to SLURM, split x method array
#   make dry_frozen                       print those sbatch lines, submit nothing
#   make submit_personal                  personal_al.py to SLURM, one array task per split
#   make dry_personal                     print that sbatch line, submit nothing
#   make submit_pooled                    personal pool vs shared pool, one task per sensor
#   make dry_pooled                       print those sbatch lines, submit nothing
#   make smoke_pooled                     the same, 1 seed x 5 targets x Acc -- a cheap check
#   make submit_noclock                   same, minus discrete:time_of_day, TAG=noclock
#   make submit_incremental               1 pos + 1 neg seed, +1 label/round to 150, TAG=incr
#   make dry_incremental                  print those sbatch lines, submit nothing
#   make local                            the whole QUEUE in this shell (DRYRUN path)
#   make dry                              print what would be submitted, submit nothing
#   make refs RUN=<folder>                100%-label reference models for a finished run
#   make grid                             the per-participant grid
#   make reindex                          rebuild results/index.csv from the folders on disk
#   make selftest                         verify the Laplace covariance algebra
#   make help                             this list
#
# Every variable below is overridable on the command line, e.g.
#   make run METHOD="laplace random" SPLITS=5 ROUNDS=4 TAG=quick
#
# `run` calls main.py directly, which is the quick path for one-off work: it takes flags, so
# nothing in cluster/run.py has to be commented out. Use `submit`/`local` when you want the
# whole queue, which is what the cluster array runs.

# AL_PYTHON wins (export it once on the cluster: `export AL_PYTHON=$$(which python)`), else the
# local .venv, else whatever python is active. cluster/run.py reads AL_PYTHON the same way.
# Nothing here activates anything. `make python` prints the choice; override with PY=... .
PY      ?= $(shell if [ -n "$$AL_PYTHON" ]; then echo "$$AL_PYTHON"; \
	           elif [ -x ./.venv/bin/python ]; then echo ./.venv/bin/python; \
	           else command -v python; fi)
TARGET  ?= computer_work
BLOCK   ?= 15
METHOD  ?= laplace random
SPLITS  ?= 3
FIRST   ?= 0
ROUNDS  ?= 10
BATCH   ?= 3
NSEED   ?= 3
NSEEDPOS?= 1
NSLOPES ?= 5
TAG     ?=
RUN     ?=
EXTRA   ?=
# One job instead of the whole queue: ONLY is matched against the job name `dry` prints.
#   make submit ONLY=eu_split0      one job
#   make submit ONLY=_split0        one split of every queue entry
ONLY    ?=

# cohort_al.py -- ONE mixed-effects model for the whole cohort. It is a separate entry point
# with no target, so cluster/run.py's QUEUE (which expands a grid and calls main.py) cannot
# carry it; `submit_cohort` sbatches it directly instead. One array task per SPLIT, because a
# 20-split run does not fit in one allocation: at batch 10 the labelled set reaches ~1086 rows
# by round 100 and the Laplace refit cost grows with it, so a split is ~4 h and 20 are ~80 h.
CSPLITS ?= 20
CROUNDS ?= 100
CBATCH  ?= 10
CSEEDPP ?= 2
CMETHOD ?= laplace_pool coreset typiclust probcover random
CTIME   ?= 0-12:00
CPART   ?= shared
CMEM    ?= 16000
# One sbatch per method, each an array over the splits: `squeue` then shows the methods
# separately and a slow one can be cancelled or resubmitted on its own.
NMETH   := $(words $(CMETHOD))
ARRAY   ?= 0-$(shell echo $$(( $(CSPLITS) - 1 )))
CNAME   ?= $(TARGET)_cohort_model_$(CSEEDPP)per_r$(CROUNDS)x$(CBATCH)
# Activate your env and export ES_DATA_DIR before submitting: sbatch passes the submitting
# environment to the job, so nothing here activates anything.

TAGFLAG := $(if $(TAG),--tag $(TAG),)
ONLYFLAG := $(if $(ONLY),--only $(ONLY),)
RUNFLAG := $(if $(RUN),--run $(RUN),--contains r$(ROUNDS)x$(BATCH))

.PHONY: help run submit submit_cohort dry_cohort submit_frozen dry_frozen submit_personal dry_personal local dry refs python sweep grid bar reindex selftest clean-logs

python:
	@echo $(PY)

help:
	@sed -n '2,25p' Makefile | sed 's/^# \{0,1\}//'

# -------------------------------------------------------------------- running
run:
	$(PY) main.py --target $(TARGET) --block $(BLOCK) --methods $(METHOD) \
	  --first_split $(FIRST) --splits $(SPLITS) --rounds $(ROUNDS) --batch $(BATCH) \
	  --n_seed $(NSEED) --n_seed_pos $(NSEEDPOS) --n_slopes $(NSLOPES) \
	  --resume $(TAGFLAG) $(EXTRA)

# The queue in cluster/run.py. `submit` needs DRYRUN=False there, `local` needs DRYRUN=True --
# the Makefile does not flip it for you, because which one you want is not something a target
# name should decide silently.
submit:
	$(PY) cluster/submit_batch.py $(ONLYFLAG)

local:
	$(PY) cluster/submit_batch.py $(ONLYFLAG)

dry:
	$(PY) cluster/submit_batch.py --dry $(ONLYFLAG)

# Defined once so `submit_cohort` and `dry_cohort` cannot drift and the dry run echoes the
# body verbatim. The recipes DOUBLE-quote it -- `$$M` has to expand to the loop's method -- so
# the body contains no double quotes, and SLURM's own variable is escaped (`\$$`) to survive
# into --wrap and be expanded by the job instead. BLAS is pinned to one thread (the job holds
# one core and would otherwise spawn a thread per visible CPU) and --no_index keeps concurrent
# tasks off results/index.csv -- run `make reindex` once the arrays have drained.
COHORT_WRAP = set -e; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; \
	$(PY) -u cohort_al.py --target $(TARGET) --methods $$M --rounds $(CROUNDS) \
	--batch $(CBATCH) --n_seed_per_person $(CSEEDPP) --splits 1 \
	--first_split \$$SLURM_ARRAY_TASK_ID --name $(CNAME)_$$M --resume --no_index

submit_cohort:
	@test -n "$$ES_DATA_DIR" || echo 'WARNING: ES_DATA_DIR is unset -- the job will not find the CSVs'
	@echo "submitting with $(PY)"
	@for M in $(CMETHOD); do \
	  mkdir -p cluster/logs/cohort/$$M; \
	  sbatch -J cohort_$$M --array=$(ARRAY) -n 1 -N 1 -t $(CTIME) -p $(CPART) \
	    --mem=$(CMEM) -o cluster/logs/cohort/$$M/out_%A_%a.txt \
	    -e cluster/logs/cohort/$$M/err_%A_%a.txt \
	    --wrap "$(COHORT_WRAP)"; \
	done

dry_cohort:
	@for M in $(CMETHOD); do \
	  echo "sbatch -J cohort_$$M --array=$(ARRAY) -t $(CTIME) -p $(CPART) --mem=$(CMEM) --wrap:"; \
	  echo "    $(COHORT_WRAP)"; \
	done
	@echo
	@echo '  -> $(NMETH) submissions x $(CSPLITS) splits'
	@echo '  -> results/$(TARGET)/full_global/$(CNAME)_<method>/   (one folder per method)'
	@echo '  -> after the arrays drain: make reindex'

# frozen_mixed_al.py -- mixed effects with the POPULATION FROZEN after the seed fit. Like
# cohort_al.py it is a separate entry point, so cluster/run.py's QUEUE -- which expands a grid
# and calls main.py -- cannot carry it, and `submit_frozen` sbatches it directly instead.
#
# Two dimensions, split differently on purpose: one array task per SPLIT (the unit of
# parallelism everywhere in this repo, so no two jobs touch one file), and one SUBMISSION per
# method, because run_id names the folder after the sorted method list -- so a per-method
# submission puts each arm in its own folder, which is what pooled_lr_al.py's runs already do
# and what the plotting scripts glob. It also lets one slow arm be resubmitted alone.
#
# Cost: one task is 43 targets x 11 rounds of (43 ridge GLMs x <=50 EM iterations), measured at
# ~3 min locally plus the data load, so 0-01:00 is already generous. --n_slopes 0 (every feature
# gets a random slope, the literal specification) is minutes PER TARGET in step 1 alone -- raise
# FTIME to 0-12:00 before trying that.
FSPLITS ?= 20
FROUNDS ?= 10
FBATCH  ?= 3
FSEEDPC ?= 1
FSLOPES ?= 5
FMETHOD ?= coreset typiclust probcover uncertainty random
FTIME   ?= 0-01:00
FPART   ?= shared
FMEM    ?= 8000
FARRAY  ?= 0-$(shell echo $$(( $(FSPLITS) - 1 )))
FEXTRA  ?=
NFMETH  := $(words $(FMETHOD))

# Defined once so `submit_frozen` and `dry_frozen` cannot drift, and quoted on the same terms as
# COHORT_WRAP: the recipes double-quote it, so the body holds no double quotes, and SLURM's own
# variable is escaped (\$$) to survive into --wrap and be expanded by the job.
FROZEN_WRAP = set -e; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; \
	$(PY) -u frozen_mixed_al.py --target $(TARGET) --block $(BLOCK) --methods $$M \
	--rounds $(FROUNDS) --batch $(FBATCH) --n_seed_per_class $(FSEEDPC) \
	--n_slopes $(FSLOPES) --splits 1 --first_split \$$SLURM_ARRAY_TASK_ID --resume --no_index \
	$(FEXTRA)

submit_frozen:
	@test -n "$$ES_DATA_DIR" || echo 'WARNING: ES_DATA_DIR is unset -- the job will not find the CSVs'
	@echo "submitting with $(PY)"
	@for M in $(FMETHOD); do \
	  mkdir -p cluster/logs/frozen/$$M; \
	  sbatch -J frozen_$$M --array=$(FARRAY) -n 1 -N 1 -t $(FTIME) -p $(FPART) \
	    --mem=$(FMEM) -o cluster/logs/frozen/$$M/out_%A_%a.txt \
	    -e cluster/logs/frozen/$$M/err_%A_%a.txt \
	    --wrap "$(FROZEN_WRAP)"; \
	done

dry_frozen:
	@for M in $(FMETHOD); do \
	  echo "sbatch -J frozen_$$M --array=$(FARRAY) -t $(FTIME) -p $(FPART) --mem=$(FMEM) --wrap:"; \
	  echo "    $(FROZEN_WRAP)"; \
	done
	@echo
	@echo '  -> $(NFMETH) submissions x $(FSPLITS) splits = $(shell echo $$(( $(NFMETH) * $(FSPLITS) ))) tasks'
	@echo '  -> results/$(TARGET)/$(TARGET)_w$(BLOCK)_<method>_r$(FROUNDS)x$(FBATCH)_s$(FSLOPES)_frozenmixed/'
	@echo '  -> after the arrays drain: make reindex'

# personal_al.py -- the opposite corner of main.py's design: one participant, one model, one
# pool. The active learner may query the TARGET's own unlabelled blocks and nobody else's, so
# there is no provenance question and no cohort to buy from.
#
# ONE submission, not one per method: personal_al.py loops over --methods inside a single
# process and writes them all to one folder, which is what the existing
# results/<t>/personal/<t>_20_splits run already contains. So the array is over SPLITS alone.
#
# --name is NOT optional here. personal_al.py's default folder name interpolates --splits, so
# an array task passing `--splits 1` would land in <t>_1_splits; pinning the name keeps all
# PSPLITS tasks merging into one correctly-labelled folder.
#
# Cost: the pool is one person's few hundred blocks rather than the cohort's ~11000, so a task
# is minutes plus the data load. PTIME is generous.
PSPLITS ?= 20
PROUNDS ?= 10
PBATCH  ?= 3
PNSEED  ?= 3
PNSEEDPOS ?= 1
# `uncertainty` (scikit-activeml least-confident), NOT `laplace`: pooled_lr_al.py's EU arm does
# not exist in this scope, and the two are different acquisitions -- pool_compare_grid.py drops
# the pair rather than lining them up.
PMETHOD ?= uncertainty coreset typiclust probcover random
PTIME   ?= 0-02:00
PPART   ?= shared
PMEM    ?= 8000
PARRAY  ?= 0-$(shell echo $$(( $(PSPLITS) - 1 )))
PNAME   ?= $(TARGET)_$(PSPLITS)_splits
PEXTRA  ?=

# Quoted on the same terms as COHORT_WRAP and FROZEN_WRAP: the recipes double-quote it, so the
# body holds no double quotes, and SLURM's own variable is escaped (\$$) to survive into --wrap
# and be expanded by the job rather than by make.
PERSONAL_WRAP = set -e; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; \
	$(PY) -u personal_al.py --target $(TARGET) --block $(BLOCK) --methods $(PMETHOD) \
	--rounds $(PROUNDS) --batch $(PBATCH) --n_seed $(PNSEED) --n_seed_pos $(PNSEEDPOS) \
	--splits 1 --first_split \$$SLURM_ARRAY_TASK_ID --name $(PNAME) --resume --no_index \
	$(PEXTRA)

submit_personal:
	@test -n "$$ES_DATA_DIR" || echo 'WARNING: ES_DATA_DIR is unset -- the job will not find the CSVs'
	@echo "submitting with $(PY)"
	@mkdir -p cluster/logs/personal
	sbatch -J pers_$(TARGET) --array=$(PARRAY) -n 1 -N 1 -t $(PTIME) -p $(PPART) \
	  --mem=$(PMEM) -o cluster/logs/personal/out_%A_%a.txt \
	  -e cluster/logs/personal/err_%A_%a.txt \
	  --wrap "$(PERSONAL_WRAP)"

dry_personal:
	@echo "sbatch -J pers_$(TARGET) --array=$(PARRAY) -t $(PTIME) -p $(PPART) --mem=$(PMEM) --wrap:"
	@echo "    $(PERSONAL_WRAP)"
	@echo
	@echo '  -> 1 submission x $(PSPLITS) splits = $(PSPLITS) tasks, all 5 arms in each'
	@echo '  -> results/$(TARGET)/personal/$(PNAME)/'
	@echo '  -> after the array drains: $(PY) personal_reference.py --run results/$(TARGET)/personal/$(PNAME)'
	@echo '  -> then: make reindex'

# -------------------------------------------------------------- pooled_personalization
# Personal pool vs shared pool: both arms buy the same k labels, one spending them on the target
# and one anywhere in the cohort. The submit script owns the SLURM shape (one array task per
# sensor setting, then an afterok finalize), so these targets only pass settings through -- every
# variable it reads is an env var, which is why they are exported rather than passed as flags.
# extrasensory (default) | arwise. Leave PP_SETTINGS/PP_LABELS empty to take that dataset's
# own defaults; see cluster/submit_pooled_personalization.sh.
PP_DATASET  ?= extrasensory
# arwise only: 1 folds the raw strings into the 12 published categories; keep|drop|other
# decides the 7 strings that mapping does not cover
PP_MAPPING  ?=
PP_UNMAPPED ?= keep
PP_SETTINGS ?= Acc Gyro WAcc Loc Aud PS EF
# the six target labels: workplace, home, meeting, sleeping, lying down, computer work
PP_LABELS   ?= label:LOC_main_workplace label:LOC_home label:IN_A_MEETING label:SLEEPING label:LYING_DOWN label:COMPUTER_WORK
PP_SEEDS    ?= 20
PP_CPUS     ?= 8
PP_TIME     ?= 1-00:00
PP_MEM      ?= 32000
PP_ACQ      ?= random margin coreset typiclust probcover eer
# Protocol knobs: empty = the defaults already on disk (seed 10, batch 10, to 160).
# `make submit_incremental` sets them to the one-at-a-time variant.
PP_NINIT    ?=
PP_BATCH    ?=
PP_MAXB     ?=
# Every run is tagged, so no tree is ambiguous about which protocol produced it. batch10 = the
# original (seed 10, batches of 10, to 160); submit_incremental overrides it with incr.
PP_TAG      ?= batch10
PP_NOCLOCK  ?=
# Explicit scoring ladder. Setting it makes experiment.py skip the derived ladder, so it is
# the way to score points past 160 without a 2-row-at-a-time protocol.
PP_BUDGETS  ?=
# 1 = personal arm only (no global pool, no query log)
PP_PERSONAL ?=
PP_ENV       = AL_PYTHON=$(PY) DATASET=$(PP_DATASET) \
	           SETTINGS="$(PP_SETTINGS)" LABELS="$(PP_LABELS)" \
	           SEEDS=$(PP_SEEDS) \
	           ACQ="$(PP_ACQ)" CPUS=$(PP_CPUS) TIME=$(PP_TIME) MEM=$(PP_MEM) \
	           N_INIT=$(PP_NINIT) BATCH=$(PP_BATCH) MAX_BUDGET=$(PP_MAXB) TAG=$(PP_TAG) \
	           NO_CLOCK=$(PP_NOCLOCK) NO_GLOBAL=$(PP_PERSONAL) BUDGETS="$(PP_BUDGETS)" \
	           MAPPING=$(PP_MAPPING) UNMAPPED=$(PP_UNMAPPED)

# ArWISE: the same protocol on the burst-level cohort. PP_SETTINGS/PP_LABELS are blanked so the
# submit script supplies ArWISE's own, which are not ExtraSensory's. The resources are set here
# rather than left to the script's defaults because PP_ENV always passes CPUS/TIME/MEM, so the
# script's `${CPUS:-4}` fallbacks can never fire through make. 9 files and ~2.3k labelled
# bursts against ExtraSensory's 60 files and ~340 MB of features: minutes, not hours.
PP_ARWISE = PP_DATASET=arwise PP_SETTINGS= PP_LABELS= PP_TAG=burst \
            PP_CPUS=4 PP_TIME=0-06:00 PP_MEM=8000

# the same on the 12 published categories. Its own tag, since the labels mean different
# things: mapped "Exercise" is Walk+Run+Soccer+Bike+Golf+Exercise, not raw "Exercise".
submit_arwise_mapped:
	$(MAKE) submit_pooled $(PP_ARWISE) PP_MAPPING=1 PP_TAG=mapped

dry_arwise_mapped:
	@$(MAKE) dry_pooled $(PP_ARWISE) PP_MAPPING=1 PP_TAG=mapped

submit_arwise:
	$(MAKE) submit_pooled $(PP_ARWISE)

dry_arwise:
	@$(MAKE) dry_pooled $(PP_ARWISE)

submit_pooled:
	@test -n "$$ES_DATA_DIR" || echo 'WARNING: ES_DATA_DIR is unset -- the job will not find the CSVs'
	$(PP_ENV) bash cluster/submit_pooled_personalization.sh

dry_pooled:
	@$(PP_ENV) DRY=1 bash cluster/submit_pooled_personalization.sh

# Same protocol as submit_pooled, minus discrete:time_of_day in PS and EF. Only those two
# settings change (167 cols instead of 175, 26 instead of 34); the other five are identical, so
# they act as a built-in control for the comparison.
submit_noclock:
	@test -n "$$ES_DATA_DIR" || echo 'WARNING: ES_DATA_DIR is unset -- the job will not find the CSVs'
	$(MAKE) submit_pooled PP_NOCLOCK=1 PP_TAG=noclock

dry_noclock:
	@$(MAKE) dry_pooled PP_NOCLOCK=1 PP_TAG=noclock

# The incremental protocol: 1 positive + 1 negative to start, one label per round, to 150.
# TAG=incr puts it in results/<label>_incr/ so it cannot collide with the batch-10 runs.
submit_incremental:
	@test -n "$$ES_DATA_DIR" || echo 'WARNING: ES_DATA_DIR is unset -- the job will not find the CSVs'
	$(MAKE) submit_pooled PP_NINIT=2 PP_BATCH=1 PP_MAXB=150 PP_TAG=incr

dry_incremental:
	@$(MAKE) dry_pooled PP_NINIT=2 PP_BATCH=1 PP_MAXB=150 PP_TAG=incr

# One sensor, one seed, five targets: confirms ES_DATA_DIR, the env and the two arms in minutes
# rather than finding out eight hours into the queue. Writes to a _smoke folder of its own, so
# it cannot contaminate the real run.
smoke_pooled:
	@test -n "$$ES_DATA_DIR" || echo 'WARNING: ES_DATA_DIR is unset -- the job will not find the CSVs'
	$(PP_ENV) SETTINGS=Acc SEEDS=1 MAX_TARGETS=5 TAG=smoke \
	  bash cluster/submit_pooled_personalization.sh

# -------------------------------------------------------------- after a run
# Jobs run with --no_index to keep concurrent writers off results/index.csv; this rebuilds it
# and drops rows for runs that no longer exist on disk.
reindex:
	$(PY) paths.py --reindex

refs:
	$(PY) reference_models.py --target $(TARGET) $(RUNFLAG) $(EXTRA)

sweep:
	$(PY) slope_sweep.py --target $(TARGET) $(RUNFLAG) $(EXTRA)

grid:
	$(PY) plots/per_person_grid.py --target $(TARGET) $(RUNFLAG) $(EXTRA)

bar:
	$(PY) plots/personalisation_gain_bar.py --target $(TARGET) $(RUNFLAG) $(EXTRA)

# -------------------------------------------------------------------- checks
selftest:
	$(PY) laplace_variance.py --self-test

clean-logs:
	rm -rf cluster/logs cluster/tmp
