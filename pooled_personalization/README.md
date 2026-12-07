# Pooled personalisation: does sharing other participants' labels help each person?

Pool-based active learning on ExtraSensory, leave-one-participant-out. Every participant is the
target once; the others are sources. **Every result is kept per target participant**, because the
averaged answer is exactly the one that hides the people whom sharing makes worse.

Everything here lives under `pooled_personalization/`. Nothing outside it is modified.

## Protocol

| | |
|---|---|
| Target label | `label:COMPUTER_WORK` (`data.LABELS` is a list -- add more and everything loops) |
| Split | per participant, sorted by timestamp: first **70 %** = query pool, next **60 minutes** dropped as a gap, remainder = test |
| Model | `LogisticRegression(C=1.0, class_weight="balanced")`, no tuning |
| Metric | balanced accuracy |
| Budgets | k = 0, 10, 20, 40, 80, 160 target labels |
| Start | 10 randomly chosen target labels (counted in the budget), batches of 10, retrain after each batch |
| Seeds | 5 |
| Acquisition | `random`, `margin` (uncertainty), `coreset` (k-center greedy) |

### Sensor settings (Adaimi & Thomaz 2019), run separately end to end

`Acc` (raw_acc, 26) · `Gyro` (proc_gyro, 26) · `WAcc` (watch_acceleration, 46) ·
`Loc` (location + location_quick_features, 17) · `Aud` (audio_naive, 26) ·
`PS` (discrete, 34) · `EF` (the six concatenated, 175).

Single-sensor settings **drop** rows with any NaN in that sensor and never impute; `EF` keeps
every row and fills missing values with the **training** mean. Standardisation is always fitted
on training rows only.

### Conditions

| | Trained on, besides the target's queried labels |
|---|---|
| **A** Individual | nothing |
| **B** Fully shared | all other participants |
| **C** Similar-only | the N nearest in the distance matrix |
| **D** Random neighbours | N randomly chosen others (redrawn per seed) |

N = 3, 5, 10 are **all reported side by side**; N = 5 is the pre-declared main setting. C and D
draw only from participants who have data for the current sensor setting. The distance matrix is
`stream/similarity_results/mmd_global_combined.csv`, computed from unlabelled features, and the
same matrix is used for every sensor setting.

Source labels come in two variants, both reported:
- **budget-matched** -- each source contributes only k labels, picked by the same acquisition
  function from that source's own pool (its own personal AL trajectory).
- **full** -- each source contributes its entire pool portion. Upper bound on sharing.

Source participants' **test** portions are never used for training.

## Judgement calls (made in advance, not tuned)

1. **`Loc` = `location` + `location_quick_features`.** Both derive from GPS; keeping one half
   would discard features of the same sensor.
2. **`Aud` = `audio_naive` only.** `audio_properties` is recording gain and the normalisation
   multiplier -- microphone metadata, not sound content.
3. **The 70 % boundary is computed over label-carrying rows**, not raw file rows. Rows with a
   NaN label are unlabelled and are excluded everywhere (never counted as negatives), and that
   exclusion is identical across sensor settings, so the boundary is too.
4. **The gap is 60 minutes of wall clock**, not 60 rows. Temporal autocorrelation leaks over
   elapsed time, and a participant's rows are not always contiguous minutes.
5. **The coreset distance space is standardised with the target's pool statistics only** --
   label-free and test-free, and fixed across rounds so the geometry does not drift with the
   training set. It is deliberately not the model's scaler, which is refitted every round.
6. **`max_iter=2000`.** A solver iteration cap, not a hyperparameter: lbfgs reaches the same
   optimum, it just needs more than 100 steps on 175 standardised columns.
7. **`keep_empty_features=True`** on the EF imputer, so a column that is entirely missing inside
   one training subset becomes a constant rather than being dropped, which would silently change
   the matrix width between conditions.
8. **Seeds are derived with `zlib.crc32`, not `hash()`** -- Python salts string hashing per
   process, so `hash()` would make a resumed run stitch together replicates from different
   distributions.

### Caveat: `PS` is mostly a clock

Personal models on PS sub-blocks, full pool, held-out test, 34 participants:

| features | mean bal. acc | median | max |
|---|---|---|---|
| `discrete:time_of_day` only (8 cols) | **0.671** | 0.711 | 0.904 |
| PS minus `time_of_day`/`app_state` (22 cols) | 0.610 | 0.622 | 0.899 |
| `discrete:app_state` only (4 cols) | 0.507 | 0.500 | 0.572 |
| PS, all 34 | 0.713 | 0.717 | 0.951 |

Eight binary hour buckets outscore the other 22 phone-state columns combined. COMPUTER_WORK falls
in the 12-18 bucket 48 % of the time against 25 % of other minutes, and in 0-6 only 5 % against
27 %. The model learns "daytime" -- which predicts the activity through the participant's
schedule, not through evidence that it is occurring. It would score well on someone whose sensor
stream was all zeros, and conditions B/C/D can gain on PS merely because donors share a daily
rhythm with the target. **Read PS results with that in mind.** `data.PS_CONTEXT_PREFIXES` names
the columns if you want a variant without them.

`discrete:app_state` was checked for the same problem and **does not have it** (0.507 mean, 0.500
median -- chance): the app is `is_background` or `missing` 98 % of the time, so there is nothing
to exploit. This repo's `load_data.DROP_CONTEXT` drops it for other targets; that prior does not
hold for this label.

## Files

| | |
|---|---|
| `data.py` | loading, sensor groups, the timestamp split, eligibility, disk cache |
| `acquisition.py` | `acq_random`, `acq_margin`, `acq_coreset`, one function each |
| `conditions.py` | `cond_A_individual` … `cond_D_random`, the 15 (condition, N, variant) arms |
| `model.py` | the pipeline and `fit_score` |
| `experiment.py` | the AL loop, the per-target driver, the CLI |
| `analyze.py` | gain table, summary, C-vs-D, crossover, participant table, Table 2 |
| `plots.py` | learning curves and per-target gain bars, one panel per sensor setting |

## Eligibility

A participant is skipped **as a target** for a sensor setting if, after that sensor's NaN rows are
dropped, the test set has < 30 positives or < 30 negatives, or the pool has < 30 positives. A
participant with no usable rows for a sensor is skipped as a source too. All skips are logged
per setting in `participants.csv` / `participants_by_setting.csv`.

For `COMPUTER_WORK`, 45 of the 60 files carry the label at all. Eligible targets per setting:

| Acc | Gyro | WAcc | Loc | Aud | PS | EF |
|---|---|---|---|---|---|---|
| 34 | 32 | 28 | **5** | 33 | 34 | 34 |

`Loc` is thin because location features are missing for most minutes. The dominant skip reason
elsewhere is **zero positives in the last 30 %**: for many participants COMPUTER_WORK is
concentrated early in their recording, which a temporal split exposes and a random split would
have hidden.

## The donor-distance matrix

Conditions C and D need a way to rank donors. `similarity.py` builds it **inside this subfolder**,
from each participant's pool rows only, reading no label column anywhere (`assert_label_free`
enforces it). The pool mask comes straight from `data.Person`, so the split used here is the same
object the AL experiment splits on and the two cannot drift apart.

Recipe: three feature groups (motion = `raw_acc`+`proc_gyro`+`watch_acceleration`, audio =
`audio_naive`, location = `location`+`location_quick_features`); global z-score; PCA to 90 %
variance capped at 50; equal sample size per participant stratified by hour of day, 5 seeds;
MMD² with an RBF kernel at the median-heuristic bandwidth; each group min-max scaled then
averaged over the groups **both** participants have.

Coverage differs by group -- motion 36/45 participants, audio 44/45, location 21/45 -- so 88 of
1980 pairs have no shared group with >= 500 pool minutes and come out NaN. Those pairs are dropped
from donor ranking rather than treated as distant.

### Two modes, because they answer different questions

| `--distance` | What C means |
|---|---|
| `similarity/mmd_global_combined.csv` (**default**, the protocol's choice) | one matrix for all seven settings. Donor choice is a property of the *person*, so a difference between the Acc and Gyro results is attributable to the sensor alone -- the donors did not move underneath it. |
| `similarity/per_setting/` (a directory, `--per_setting`) | similarity measured in the same features the classifier trains on. C then really means "nearest in the space this model uses", at the cost of the donor list co-varying with the setting, which confounds "which sensor" with "which donors" when settings are compared. |

Under the shared matrix, note that **Acc, Gyro and WAcc get an identical donor list** (all three
are folded into the one `motion` group) and **PS is ranked on evidence it never trains on**
(phone state is in no similarity group at all).

## Running

```bash
python -m pooled_personalization.similarity                    # the donor matrix, ~4 min
python -m pooled_personalization.similarity --per_setting      # one matrix per sensor setting
python -m pooled_personalization.experiment --smoke --jobs 5   # Acc, 5 targets, 1 seed
python -m pooled_personalization.experiment --jobs 9           # everything
python -m pooled_personalization.analyze  pooled_personalization/results/computer_work
python -m pooled_personalization.plots    pooled_personalization/results/computer_work
```

### On the cluster

`cluster/submit_pooled_personalization.sh` chains three stages with `--dependency`, so a failure
upstream stops the rest:

| stage | shape | cost |
|---|---|---|
| `--similarity` | 1 job | ~4 min |
| `--run` | array `0-6`, one **sensor setting** per task | 20-40 min each, EF ~1-1.5 h |
| `--finalize` | 1 job | merge + tables + figures, ~2 min |

```bash
export AL_PYTHON=$HOME/.conda/envs/AL2/bin/python
export ES_DATA_DIR=/n/holylabs/.../ExtraSensory

./cluster/submit_pooled_personalization.sh                       # the whole thing
DRY=1 ./cluster/submit_pooled_personalization.sh                 # print, submit nothing
SETTINGS="Acc EF" ./cluster/submit_pooled_personalization.sh     # a subset
DISTANCE_MODE=per_setting ./cluster/submit_pooled_personalization.sh
SEEDS=1 MAX_TARGETS=5 SETTINGS=Acc TAG=smoke ./cluster/submit_pooled_personalization.sh
```

One array task per sensor setting, not per target or per seed: the seven settings are seven
independent experiments and each writes its own shard at `<out>/shards/scores_<Setting>.csv`, so
no two tasks ever touch the same file. Splitting finer would not help -- within a setting the
cohort is loaded once and the per-source query sequences are computed **once** and reused by
every target, which is most of the saving.

`--resume` makes a task whose shard already exists a no-op, so the array can be resubmitted after
a partial failure without redoing finished work. Shards are written via `os.replace`, so a killed
job never leaves half a file. To inspect a partially finished array:

```bash
python -m pooled_personalization.experiment --merge_only --out <out>
```

## Outputs (per run directory)

| File | What |
|---|---|
| `scores_long.csv` | one row per (setting, target, condition, N, variant, acquisition, budget, seed) |
| `gain_per_target.csv` | seed-mean gain over A and its sd across seeds, per target |
| `summary_by_setting.csv` | median / worst gain, share negative, share of real losses, Wilcoxon vs A |
| `c_vs_d.csv` | similar donors vs random donors, paired per target |
| `crossover.csv` | smallest k at which A matches or beats each pooled arm, `none` if never |
| `participants.csv`, `participants_by_setting.csv` | counts and skip reasons |
| `table2_*.csv` | Adaimi & Thomaz Table 2 layout: conditions x sensors at k = 20 and k = 80 |
| `figures/` | learning curves and sorted per-target gain bars |

Figure palette: categorical slots 1/2/3 of the validated default palette (blue `#257de0`,
orange `#f47230`, aqua `#00b894`), which pass the all-pairs CVD and normal-vision floors in light
mode (worst pair deutan dE 12.6, normal dE 23.0 -- checked with the validator, not by eye).
Condition A is drawn in text ink rather than taking a categorical slot. Orange and aqua sit below
3:1 contrast on white, so every series carries a direct label as well as a legend entry.
