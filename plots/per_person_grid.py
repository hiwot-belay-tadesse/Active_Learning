"""The per-participant grid: one panel per target, the acquisition against random.

    python plots/per_person_grid.py                                  # newest computer_work run
    python plots/per_person_grid.py --run results/computer_work/<run folder> --rows 4
    python plots/per_person_grid.py --metric auprc --band sd         # one figure, not four

One call writes all four figures -- metric x band -- as grid_<metric>_<band>.png in the run's
figures/ dir:

    grid_auroc_se.png   grid_auroc_sd.png   grid_auprc_se.png   grid_auprc_sd.png

Narrow it with --metric and/or --band, rename the stem with --out.

Panels are ordered by the acquisition-random gap at the last round; the split-half rank
correlation printed to stdout says whether that ordering means anything. Dashed reference lines
come from analysis/reference_auroc.csv (reference_models.py), fitted on 100% of the labels.

Exactly ONE reference is drawn: the run's own estimator on 100% of the data it may see, scored
per target -- so the vertical distance to it is budget alone, with the model class held fixed.
Override with --ref_models.
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402
from matplotlib.ticker import FormatStrFormatter, MaxNLocator  # noqa: E402
import numpy as np                                                       # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import (RESULTS_ROOT, figure_path, find_run, load_run,        # noqa: E402
                   read_config)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from palette import METHOD_COLORS                                        # noqa: E402

COL = dict(METHOD_COLORS)

ORDER = ["laplace", "laplace_pool", "laplace_people", "laplace_var", "coreset",
         "typiclust", "probcover", "uncertainty", "eer", "random"]

# Display names
LABEL = {"laplace": "EU", "laplace_var": "EU (own variance)",
         "laplace_pool": "EU (cohort, per row)", "laplace_people": "EU (cohort, per person)"}
# short names for the reference models, for the panel titles
SHORT = {"mixed_full": "mixed", "global_prior": "prior", "global_sklearn": "global",
         "personal_full": "personal",
         "global_full": "unpen"}


def bal_acc_dir(run):
    """-> where bal_acc_backfill.py put this run's files: a tree MIRRORING the run's path.

    The backfill writes outside the run folder on purpose, so a finished run stays
    byte-identical. The column therefore does not live in the CSV the curves come from, and
    this is the one place that knows where to look instead. Kept as plain path arithmetic
    rather than an import, so a plot never pulls in the modelling stack.
    """
    full = os.path.abspath(os.path.normpath(run))
    root = os.path.abspath(RESULTS_ROOT)
    rel = (os.path.relpath(full, root) if full.startswith(root + os.sep)
           else os.path.basename(full))
    return os.path.join(RESULTS_ROOT, "bal_acc_backfill", rel)


def attach_bal_acc(D, run, verbose=True):
    """Join `bal_acc` onto a per-round frame when the run itself did not write it. -> frame.

    A run from after the metric existed already has the column and is left alone. An older one
    gets it from the backfill tree, or from <run>/analysis/ for a backfill run with --in_run.
    Joined on (split, target, method, round), so a partial backfill leaves NaN rather than
    silently shifting a curve.
    """
    if "bal_acc" in D.columns and D.bal_acc.notna().any():
        return D
    import pandas as pd
    for where in (bal_acc_dir(run), os.path.join(run, "analysis")):
        parts = sorted(glob.glob(os.path.join(where, "bal_acc_split*.csv")))
        if parts:
            B = pd.concat([pd.read_csv(x) for x in parts], ignore_index=True)
            KEY = ["split", "target", "method", "round"]
            D = D.drop(columns=["bal_acc"], errors="ignore").merge(
                B[KEY + ["bal_acc"]], on=KEY, how="left")
            if verbose:
                print(f"  bal_acc: merged {len(parts)} backfill file(s) from {where}")
            return D
    return D


def load_refs(runs, extra=()):
    """-> (frame, where) for the first run that has reference models, else (None, None).

    Searches the primary run then every --also run, and merges per-split CSVs inline.

    ``extra`` are further runs (or reference CSVs outright) whose rows are CONCATENATED onto
    that frame rather than competing with it, so one figure can carry references fitted by
    different scripts -- personal_reference.py's `personal_full`, pooled_lr_al.py's
    `pooled_full`, this run's own ceiling. They are comparable only if they were scored on the
    same test rows; ``check_refs_comparable`` is what establishes that, not this function.
    """
    import pandas as pd
    base, where = _refs_of_run(runs)
    if base is None or not extra:
        return base, where
    frames, srcs = [base], [where]
    for e in extra:
        R, w = ((pd.read_csv(e), e) if e.endswith(".csv") and os.path.isfile(e)
                else _refs_of_run([e]))
        if R is None:
            print(f"references: no reference file under {e} -- skipping")
            continue
        frames.append(R)
        srcs.append(w)
    M = (pd.concat(frames, ignore_index=True)
           .drop_duplicates(["split", "target", "model"], keep="first"))
    print(f"references: merged {len(frames)} source(s), models "
          f"{sorted(M.model.unique())}")
    def _tag(x):
        # .../<run>/analysis/reference_auroc.csv -> <run>: three "reference_auroc.csv" in a
        # row name nothing, and which RUN a reference came from is the whole question
        d = os.path.dirname(x)
        return os.path.basename(os.path.dirname(d) if os.path.basename(d) == "analysis" else d)
    return M, " + ".join(_tag(x) for x in srcs)


def _refs_of_run(runs):
    """-> (frame, where) for the first of ``runs`` that has reference models."""
    import pandas as pd
    for run in runs:
        whole = os.path.join(run, "analysis", "reference_auroc.csv")
        if os.path.exists(whole):
            return pd.read_csv(whole), whole
        # Both spellings: reference_models.py writes reference_auroc_split<k>.csv, while
        # personal_al.py / personal_reference.py write reference_auroc_personal_split<k>.csv so
        # as not to clobber those COHORT-level files when both live in one analysis/ dir. A
        # personal run has only the second, and globbing just the first left it with no ceiling
        # AND no chance line, since the test prevalence is read from this file too.
        parts = sorted(glob.glob(os.path.join(run, "analysis",
                                              "reference_auroc_split*.csv"))
                       + glob.glob(os.path.join(run, "analysis",
                                                "reference_auroc_personal_split*.csv")))
        if parts:
            R = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True) \
                  .drop_duplicates(["split", "target", "model"], keep="last")
            try:
                R.to_csv(whole, index=False)
            except OSError:                       # read-only tree: use it, just do not cache
                pass
            print(f"merged {len(parts)} per-split reference file(s) from "
                  f"{os.path.basename(run)}")
            return R, whole
    return None, None


def save_legend(handles, labels, path, lw=3.6, fontsize=14, ncol=3):
    """Write the figure's key as its own image, with strokes thick enough to read. -> path.

    The grid draws at 1.1-1.4pt because a 44-panel figure has no room for anything heavier,
    which makes the shared legend the hardest thing on the page to read -- exactly backwards,
    since it is the part a reader consults first. So the swatches are REBUILT here rather than
    reused: same colour, same dash pattern, four times the width. Only the stroke changes, so
    the key still says what the panels show.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    thick = []
    for h in handles:
        if isinstance(h, Line2D):
            thick.append(Line2D([], [], color=h.get_color(), linestyle=h.get_linestyle(),
                                linewidth=lw, marker=h.get_marker(),
                                markersize=h.get_markersize()))
        else:                                   # the +-1 SE band: a filled patch, not a stroke
            try:
                fc = h.get_facecolor()
                fc = fc[0] if np.ndim(fc) > 1 else fc
            except Exception:                   # pragma: no cover - matplotlib version drift
                fc = "lightsteelblue"
            # the band is drawn at alpha 0.12 so 44 panels of it stay quiet; at swatch size
            # that is invisible, so the key shows it at a legible opacity
            a0 = getattr(h, "get_alpha", lambda: None)() or 0.12
            thick.append(Patch(facecolor=fc, alpha=max(a0, 0.45), linewidth=0))
    nrow = int(np.ceil(len(labels) / max(ncol, 1)))
    fig = plt.figure(figsize=(3.6 * min(ncol, len(labels)), 0.46 * nrow + 0.3))
    fig.legend(thick, labels, loc="center", ncol=ncol, frameon=False, fontsize=fontsize,
               handlelength=3.2, handletextpad=0.9, columnspacing=2.2, labelspacing=0.75)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def check_refs_comparable(RAW, home):
    """-> RAW with any model scored on DIFFERENT test rows removed.

    Merging references across runs is only legitimate when every run split the days the same
    way, which is a property of the split seed and the block width, not of anything recorded in
    the reference file. The test set itself is the witness: ``n_test`` and ``n_pos_test`` are
    written per (split, target) by every reference script, so a model that disagrees with this
    run's own references on either number was scored on different rows and its line would be a
    comparison between two day splits dressed up as a comparison between two models.

    ``home`` is the model whose rows define the test sets; models missing those columns are
    kept with a warning, since the older reference files predate them.
    """
    cols = {"n_test", "n_pos_test"}
    if RAW is None or not cols <= set(RAW.columns) or home not in set(RAW.model):
        return RAW
    key = ["split", "target"]
    # renamed before the join rather than suffixed during it: join's lsuffix/rsuffix are
    # deprecated in pandas 3 and its `suffixes` does not exist in the versions this repo pins
    ref = (RAW[RAW.model == home][key + ["n_test", "n_pos_test"]]
           .drop_duplicates(key).set_index(key)
           .rename(columns={"n_test": "n_test_home", "n_pos_test": "n_pos_test_home"}))
    drop = []
    for m in sorted(set(RAW.model) - {home}):
        M = RAW[RAW.model == m].drop_duplicates(key).set_index(key)
        J = M.join(ref, how="inner").dropna(
            subset=["n_test", "n_test_home", "n_pos_test", "n_pos_test_home"])
        if not len(J):
            print(f"references: {m} shares no (split, target) with {home} -- dropping")
            drop.append(m)
            continue
        bad = ((J.n_test != J.n_test_home) | (J.n_pos_test != J.n_pos_test_home)).sum()
        if bad:
            print(f"references: {m} disagrees with {home} on the test rows of {bad}/{len(J)} "
                  f"(split, target) pairs -- a DIFFERENT day split, not a different model. "
                  f"Dropping it; re-run that reference with the same --seed and --block.")
            drop.append(m)
        else:
            print(f"references: {m} checked against {home} -- identical test rows on all "
                  f"{len(J)} (split, target) pairs")
    return RAW[~RAW.model.isin(drop)] if drop else RAW


# ONE reference per figure: the run's OWN estimator fitted on 100% of the data that estimator
# is allowed to see, scored on the same per-target test rows. The distance from it then reads
# as "how much of this model's ceiling the budget bought" and nothing else moves. Drawing
# several ceilings at once invites reading a gap that mixes estimator with budget -- a pooled
# LR curve sitting under `personal_full` says nothing about the acquisition.
MATCHED = {("sklearn_logistic", "target_only"): "personal_full",         # personal_al.py
           ("sklearn_logistic", "cohort"): "pooled_full",                # pooled_lr_al.py
           ("one_mixed_effects_cohort", "whole_cohort"): "mixed_full",   # cohort_al.py
           # frozen_mixed_al.py. NOT mixed_full: that refits the population on every label,
           # where this run's population is frozen after step 1 and never moves again.
           ("frozen_mixed_effects", "cohort"): "frozen_full",
           # frozen_fe_al.py, all four (label_rule x pool) configurations. The ceiling is
           # written per run and already honours that run's own rule and pool, so one name
           # covers them: within a folder it is always this estimator on every label that
           # folder's acquisition could have reached.
           ("frozen_fe_pooled", "cohort"): "frozen_fe_full",
           ("frozen_fe_pooled", "target_only"): "frozen_fe_full",
           ("frozen_fe_own", "cohort"): "frozen_fe_full",
           ("frozen_fe_own", "target_only"): "frozen_fe_full"}


def matched_ref(cfg):
    """-> the reference model matching this run's estimator, or None if unrecognised."""
    key = (cfg.get("model"), cfg.get("pool"))
    if key in MATCHED:
        return MATCHED[key]
    # main.py predates the `model` key: a mixed-effects run is the only one carrying n_slopes
    # and fe_p, and its matched ceiling is the same mixed model on every label.
    if cfg.get("model") is None and {"n_slopes", "fe_p"} <= set(cfg):
        return "mixed_full"
    return None


def split_half_rho(G, n=200, seed=0):
    """Mean Spearman between per-person gaps on two disjoint halves of the splits."""
    from scipy.stats import spearmanr
    cols = list(G.columns)
    if len(cols) < 4:
        return np.nan
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        p = rng.permutation(cols)
        a, b = G[list(p[:len(p) // 2])].mean(axis=1), G[list(p[len(p) // 2:])].mean(axis=1)
        m = a.notna() & b.notna()
        if m.sum() > 2:
            out.append(spearmanr(a[m], b[m]).statistic)
    return float(np.mean(out)) if out else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None, help="path to a run folder; default = newest indexed")
    ap.add_argument("--target", default="computer_work", help="used when --run is omitted")
    ap.add_argument("--contains", default=None, help="narrow the run lookup by folder substring")
    ap.add_argument("--also", nargs="*", default=None,
                    help="other run folders whose methods to overlay. Omit it and every "
                         "SIBLING of the primary run -- the other folders beside it that "
                         "agree on target, block, slopes, priors, seeds, rounds and batch -- "
                         "is picked up automatically, which is what the cluster fan-out "
                         "produces (one folder per method). Naming folders explicitly turns "
                         "that off and a mismatch is then an error rather than a skip. "
                         "Overlaying is only legitimate for runs that agree on those keys: "
                         "the seed sets are keyed on (seed, split, participant), so such "
                         "curves are paired, not independent. Methods already in the primary "
                         "run are skipped, so `random` is taken from there if present.")
    ap.add_argument("--methods", nargs="+", default=None,
                    help="draw only these methods, by their real name in the per-round CSVs "
                         "(random is always kept -- every gap in the figure is measured "
                         "against it). Use it to drop an arm that is redundant with another, "
                         "e.g. --methods laplace laplace_people to show one cohort arm.")
    ap.add_argument("--no_siblings", action="store_true",
                    help="plot the primary run alone; do not look for sibling folders")
    ap.add_argument("--rows", type=int, default=4, help="panel rows; columns follow")
    ap.add_argument("--order_by", default=None,
                    help="method whose gap over random orders the panels (default: the first "
                         "non-random method present)")
    ap.add_argument("--refs", default=None,
                    help="reference CSV; default = <run>/analysis/reference_auroc.csv if present")
    ap.add_argument("--no_refs", action="store_true", help="draw the curves only")
    ap.add_argument("--no_pi_title", action="store_true",
                    help="leave the test prevalence out of the panel titles. The chance line "
                         "already shows where pi sits, so the number is redundant once the "
                         "line is drawn -- but it is the only place the VALUE is written, so "
                         "this is off by default.")
    ap.add_argument("--figsize", nargs=2, type=float, default=None, metavar=("W", "H"),
                    help="figure size in INCHES, overriding the default 2.15 x 2.4 per panel. "
                         "For a full text block: --rows 8 --figsize 7 9.5, which gives 8 rows "
                         "x 6 columns on a page-width figure.")
    ap.add_argument("--font_size", type=float, default=8.0,
                    help="base point size for titles and axis labels; ticks sit one point "
                         "under it and the legend one over, so one number rescales the whole "
                         "figure's type (default 8). Needed with --figsize: shrinking the "
                         "canvas without shrinking the type is what makes panels collide.")
    ap.add_argument("--ext", default="png", choices=["png", "pdf", "svg"],
                    help="output format (default png). pdf/svg are vector, so a page-sized "
                         "figure stays sharp in a paper at any zoom.")
    ap.add_argument("--legend", action="store_true",
                    help="also write the key as its own image, legend_<metric>.png, with "
                         "thicker strokes than the 44-panel grid can carry")
    ap.add_argument("--legend_ncol", type=int, default=3,
                    help="columns in that standalone legend (default 3)")
    ap.add_argument("--ref_runs", nargs="*", default=None, metavar="RUN_OR_CSV",
                    help="further runs (or reference CSVs) whose reference rows are merged in "
                         "alongside this run's own, so one figure can compare model classes: "
                         "`--ref_runs results/<t>/personal/<t>_20_splits "
                         "results/<t>/global_lr/<run>` adds personal_full and pooled_full. "
                         "Name them with --ref_models too; the merged rows are checked against "
                         "this run's own references for identical test rows first.")
    ap.add_argument("--show_unpenalised", action="store_true",
                    help="also draw global_full, the unpenalised pooled fit")
    ap.add_argument("--band", default="both", choices=["se", "sd", "both"],
                    help="shaded band over splits: se, sd, or both (default, two figures)")
    ap.add_argument("--ref_models", nargs="*", default=None,
                    help="draw these reference models instead of the matched one, e.g. "
                         "`--ref_models pooled_full personal_full`. Default: exactly ONE, the "
                         "ceiling of this run's own estimator -- personal_full for a per-person "
                         "LR, pooled_full for the cohort-pool LR, mixed_full for a "
                         "mixed-effects run, frozen_full for a frozen-population one.")
    ap.add_argument("--keep_tails", action="store_true",
                    help="draw a target whose own pool runs out to the last round ANY of its "
                         "splits reached, instead of cutting every split back to the first "
                         "round one of them ran dry. The tail then averages fewer splits than "
                         "the head -- the count is printed per round -- so the band narrows "
                         "for a reason that has nothing to do with the acquisition.")
    ap.add_argument("--no_chance", action="store_true",
                    help="drop the dotted prevalence line that AUPRC otherwise carries")
    ap.add_argument("--order", default="gap", choices=["gap", "personalisation", "id"],
                    help="what orders the panels. gap = the acquisition's lead over random at "
                         "the last round (default). personalisation = mixed_full minus the "
                         "pooled global model, both on 100%% of the labels -- i.e. how much "
                         "this participant gains from having a model of their own at all, "
                         "which is a property of the PERSON and not of the acquisition. id = "
                         "numeric participant order.")
    ap.add_argument("--metric", nargs="+", default=["auroc", "auprc"],
                    choices=["auroc", "auprc", "bal_acc"],
                    help="score columns to draw -- auroc and auprc by default, so one "
                         "invocation writes all four figures (metric x band). Both are written "
                         "by main.py for every round, so this only changes what is read -- no "
                         "refitting. AUPRC is the honest one "
                         "for a rare label: it moves with the positive rate, which is why the "
                         "chance line below is per target rather than a flat 0.5. `bal_acc` is "
                         "balanced accuracy at the DEFAULT 0.5 threshold, so unlike the other "
                         "two it reads the fit's calibration and not only its ranking -- its "
                         "chance level is a flat 0.5 for every target. A run from before that "
                         "metric existed does not carry the column; it is read from "
                         "bal_acc_backfill.py's output tree instead, and a run with neither is "
                         "named rather than drawn empty.")
    ap.add_argument("--share_y", default="auto", choices=["auto", "yes", "no"],
                    help="auto = share the y axis for AUROC, free it for AUPRC. A shared axis "
                         "lets you read panels against each other, but AUPRC's floor is the "
                         "target's own prevalence and that runs 0.00-0.64 here, so one shared "
                         "axis squashes most panels into a band.")
    ap.add_argument("--out", default=None,
                    help="stem replacing `grid` in the filenames: --out pooled_vs_personal "
                         "writes pooled_vs_personal_auroc_se.png and its three siblings. It "
                         "is not a whole filename -- one call writes several figures.")
    a = ap.parse_args()

    run = a.run or find_run(a.target, a.contains)
    D = load_run(run, "per_round")
    if "bal_acc" in a.metric:
        D = attach_bal_acc(D, run)
    cfg = read_config(run) if os.path.exists(os.path.join(run, "config.json")) else {}

    # `first_split` is deliberately NOT here
    # `model` and `pool` matter because a sibling folder holding a DIFFERENT estimator would
    # otherwise merge in under the same method names -- which frozen_fe_al.py makes easy to hit:
    # its four (label_rule x pool) folders sit side by side, agree on everything numeric, and
    # each carries all five arms. `label_rule` and `stage1_cohort` are None for every other
    # script, so adding them changes nothing outside that family.
    SAME = ["target", "block", "n_slopes", "fe_p", "vcp_p", "n_seed", "n_seed_pos",
            "rounds", "batch", "seed", "_seeding",
            "model", "pool", "label_rule", "stage1_cohort"]
    # `_seeding` is derived, not stored: where the initial labels come from must match
    def seeding(c):
        src = c.get("seed_source", "self")
        return (src, c.get("n_seed_per_person") if src != "self" else None)

    cfg["_seeding"] = seeding(cfg)
    explicit = a.also is not None
    if explicit:
        others = list(a.also)
    elif a.no_siblings:
        others = []
    else:
        # Everything beside the primary run
        others = [d for d in sorted(glob.glob(os.path.join(os.path.dirname(run), "*")))
                  if os.path.isdir(d) and os.path.abspath(d) != os.path.abspath(run)
                  and os.path.exists(os.path.join(d, "config.json"))]
    merged, used = [], []
    # Folders that pass the comparability gate but are NOT drawn (usually
    ref_only = []
    for other in others:
        try:
            ocfg = read_config(other)
        except Exception as e:
            # One folder on disk has a malformed config.json (two concatenated objects)
            if explicit:
                raise SystemExit(f"{os.path.basename(other)}: config.json unreadable ({e})")
            print(f"  skipped {os.path.basename(other)}: config unreadable "
                  f"({type(e).__name__})")
            continue
        ocfg["_seeding"] = seeding(ocfg)
        bad = [k for k in SAME if cfg.get(k) != ocfg.get(k)]
        if bad:
            # A folder the caller named is a mistake worth stopping for; one we found
            if explicit:
                raise SystemExit(f"{os.path.basename(other)} differs on {bad}; curves would "
                                 f"not be comparable")
            continue
        try:
            E = load_run(other, "per_round")
        except FileNotFoundError as e:
            # a config with no per-round CSVs: launched and cancelled, or still running
            if explicit:
                raise SystemExit(f"{os.path.basename(other)}: {e}")
            print(f"  skipped {os.path.basename(other)}: no per-round output")
            continue
        shared = sorted(set(D.split) & set(E.split))
        if set(D.split) != set(E.split):
            # Every arm has to be averaged over the SAME splits or the gap is not paired
            if not explicit:
                print(f"  skipped {os.path.basename(other)}: has splits "
                      f"{sorted(set(E.split))}, the run has {sorted(set(D.split))}; "
                      f"name it with --also to include it and shorten every arm to the "
                      f"{len(shared)} shared")
                ref_only.append(other)
                continue
            print(f"  note: {os.path.basename(other)} has splits {sorted(set(E.split))} vs "
                  f"{sorted(set(D.split))} here; restricting both to the {len(shared)} shared")
            if not shared:
                raise SystemExit(f"{os.path.basename(other)} shares no split with the run")
            D = D[D.split.isin(shared)]
            E = E[E.split.isin(shared)]
        E = E[~E.method.isin(set(D.method))]
        if len(E) and "bal_acc" in a.metric:
            E = attach_bal_acc(E, other, verbose=False)
        if len(E):
            import pandas as pd
            D = pd.concat([D, E], ignore_index=True)
            merged += sorted(set(E.method))
            used.append(other)
    if merged:
        print(f"overlaid {', '.join(merged)} from {len(used)} other run(s): "
              + ", ".join(os.path.basename(u) for u in used))
    # fixed order, so the legend reads the same whatever order the sibling runs merged in
    methods = sorted(D.method.unique(), key=lambda m: ORDER.index(m) if m in ORDER
                     else len(ORDER))
    if a.methods:
        keep_m = set(a.methods) | {"random"}       # the baseline every gap is measured against
        gone = sorted(set(methods) - keep_m)
        missing = sorted(keep_m - set(methods))
        if missing:
            raise SystemExit(f"--methods named {missing}, not in the run; have {sorted(methods)}")
        D = D[D.method.isin(keep_m)]
        methods = [m for m in methods if m in keep_m]
        if gone:
            print(f"  --methods: dropped {gone}")
    alt = a.order_by or next((m for m in methods if m != "random"), None)
    if alt is None or "random" not in methods:
        raise SystemExit(f"need an acquisition and random in the run; found {methods}")
    # A participant can exhaust their OWN pool before the budget is spent
    cut = D.groupby(["target", "split"])["round"].max().groupby("target").min()
    R = D["round"].max()
    short = cut[cut < R]
    if len(short) and not a.keep_tails:
        print("  pool exhausted -- every split cut to the first round it ran out: "
              + ", ".join(f"{t} at round {int(r)}" for t, r in short.items()))
        D = D[D["round"] <= D.target.map(cut)]
    elif len(short):
        # --keep_tails: the curve runs as far as any split got, on fewer splits at the tail
        for t, r in short.items():
            n = (D[(D.target == t) & (D.method == "random")]
                 .groupby("round").split.nunique())
            tail = n[n < n.iloc[0]]
            print(f"  {t}: pool runs out from round {int(r) + 1}; splits behind each round "
                  f"{dict(zip(tail.index.tolist(), tail.values.tolist()))} of {int(n.iloc[0])}")
    nsplit = D.split.nunique()
    if len(short):
        n_per_round = D[D.method == "random"].groupby("round").target.nunique()
        thin = n_per_round[n_per_round < D.target.nunique()]
        if len(thin):
            print(f"  MEAN panel: rounds {list(thin.index)} average "
                  f"{sorted(set(thin.values))} targets, not {D.target.nunique()}")

    for metric in a.metric:
        MET = {"auroc": "AUROC", "auprc": "AUPRC", "bal_acc": "balanced accuracy"}[metric]
        if metric not in D.columns or not D[metric].notna().any():
            raise SystemExit(
                f"no {metric} in the per-round data for {os.path.basename(run)}"
                + (f", nor in {bal_acc_dir(run)}\n  compute it without rerunning the "
                   f"acquisition:\n    python bal_acc_backfill.py --run {run}"
                   if metric == "bal_acc" else ""))
        if D[metric].isna().any():
            miss = sorted(set(D.loc[D[metric].isna(), "method"]))
            print(f"  {metric}: no values for {', '.join(miss)} -- those arms are drawn from "
                  f"the rounds that have it, or not at all")
        # gap per (target, split) at that target's last round -> ordering, and the stability check
        last = D.groupby("target")["round"].transform("max")
        W = (D[D["round"] == last].pivot_table(index=["target", "split"], columns="method",
                                               values=metric))
        gapts = (W[alt] - W["random"]).rename("gap").reset_index()
        G = gapts.pivot(index="target", columns="split", values="gap")
        gap = G.mean(axis=1).sort_values(ascending=False)
        rho = split_half_rho(G)

        REF = None
        # No reference shares a colour with an acquisition: saddlebrown is EU's.
        #
        # TWO COLOURS ARE FIXED BY MEANING, not by what else is on the figure, so that one
        # colour means one thing in every figure in the paper: RED is always the model trained
        # on the TARGET'S OWN data, BLACK is always the model trained on EVERYONE'S. Anything
        # else moves out of their way rather than the other way round -- which is why
        # global_sklearn, the other pooled LR, took darkred when pooled_full took black.
        REFCOL = {"mixed_full": "crimson", "global_prior": "navy",
                  "global_sklearn": "darkred",
                  # pooled_lr_al.py writes this itself: its own LR on 100% of the labels, so it
                  # is the matched ceiling where global_sklearn drops the penalty. BLACK: the
                  # cohort-trained reference.
                  "pooled_full": "black",
                  # the target's own rows, 100% of their labels: the personal-run ceiling. RED:
                  # the target-trained reference.
                  "personal_full": "red",
                  # frozen_mixed_al.py's own: the same FROZEN population, every label
                  "frozen_full": "darkslateblue",
                  # frozen_fe_al.py's own: the frozen offset with `b` fitted on every label
                  # that run's rule and pool could have reached. BROWN: red and black are
                  # spoken for by the two trained-on-whose-data references it is read against,
                  # and brown is the one saturated hue no arm in a frozen_fe run uses (coreset
                  # seagreen, typiclust purple, probcover dodgerblue, uncertainty steelblue,
                  # random darkorange, chance mediumblue). It collides with laplace's
                  # saddlebrown only in figures that draw an EU arm, which these do not.
                  "frozen_fe_full": "saddlebrown"}
        # Drawn only when named in --ref_models; the pooled prior crowds the panels.
        OFF_BY_DEFAULT = {"global_prior"}
        # What a reference is CALLED on the figure, where the CSV's model id is jargon. The id
        # stays the id -- it is what --ref_models takes and what the CSV holds -- so renaming
        # here cannot desynchronise the two.
        REFLABEL = {"pooled_full": "global"}
        # Distinct dash patterns as well as colours
        REFLS = {"personal_full": "--", "mixed_full": (0, (6, 2, 1, 2)),
                 "pooled_full": (0, (5, 1)), "frozen_full": (0, (8, 2)),
                 "frozen_fe_full": (0, (7, 1, 1, 1)),
                 "global_prior": (0, (4, 3)), "global_sklearn": (0, (1, 2)),
                 "global_full": (0, (3, 1, 1, 1))}
        if a.show_unpenalised:
            REFCOL["global_full"] = "olive"
        if a.ref_models is not None:
            keep = set(a.ref_models)
            unknown = keep - set(REFCOL)
            if unknown:
                raise SystemExit(f"unknown reference model(s) {sorted(unknown)}; "
                                 f"choose from {sorted(REFCOL)}")
            REFCOL = {k: v for k, v in REFCOL.items() if k in keep}
        else:
            want = matched_ref(cfg)
            if want is None:
                keep = set(REFCOL) - OFF_BY_DEFAULT
                print("reference: this run's estimator is not one matched_ref knows, so every "
                      "reference in the CSV is drawn. Name one with --ref_models.")
            else:
                keep = {want} | ({"global_full"} if a.show_unpenalised else set())
            REFCOL = {k: v for k, v in REFCOL.items() if k in keep}
        if not a.no_refs:
            if a.refs:                                # an explicit file still wins
                import pandas as pd
                RAW, rpath = pd.read_csv(a.refs), a.refs
            else:
                # never `others`: a sibling that failed the comparability gate cannot supply refs
                RAW, rpath = load_refs([run] + used + ref_only, extra=a.ref_runs or ())
            if RAW is not None and "split" in RAW.columns:
                # The curves are averaged over set(D.split); a reference averaged over any other
                want = set(D.split)
                RAW = RAW[RAW.split.isin(want)]
                missing = sorted(want - set(RAW.split))
                if missing:
                    print(f"references: {os.path.basename(rpath)} covers splits "
                          f"{sorted(set(RAW.split))} but the figure needs {sorted(want)}; "
                          f"not drawing them (missing {missing})")
                    RAW = None
            if RAW is None:
                print("references: none found -- run the AL jobs with --refs, or pass --refs "
                      "<reference_auroc.csv>; drawing curves only")
            elif metric not in RAW.columns:
                # pooled_full/personal_full written before the metric existed hold auroc and
                # auprc only. Better no ceiling than a ceiling from the wrong column.
                print(f"references: {os.path.basename(rpath)} has no {metric} column "
                      f"(it holds {sorted(set(RAW.columns) & {'auroc', 'auprc', 'bal_acc'})}); "
                      f"drawing curves only. `--refs_only` on the run that wrote it adds it.")
                RAW = None
            if RAW is not None and a.ref_runs:
                RAW = check_refs_comparable(RAW, matched_ref(cfg))
            if RAW is not None and REF is None and metric in RAW.columns:
                REF = RAW.pivot_table(index="target", columns="model", values=metric)
                # The references are split averages exactly like the curves
                _n = RAW.pivot_table(index="target", columns="model", values=metric,
                                     aggfunc="count")
                _sd = RAW.pivot_table(index="target", columns="model", values=metric,
                                      aggfunc="std")
                REFSE = _sd / np.sqrt(_n)
                # MEAN panel: average over targets within a split, then SE across splits
                _ps = RAW.pivot_table(index="split", columns="model", values=metric)
                REFM, REFMSE = _ps.mean(), _ps.std(ddof=1) / np.sqrt(_ps.notna().sum())
                if "global_prior" not in REF and "global_full" in REF:     # older runs
                    REFCOL["global_full"] = REFCOL.pop("global_prior", "navy")
                drawn = [m for m in REF.columns if m in REFCOL]
                if not drawn:
                    print(f"reference: {sorted(REFCOL)} not in {rpath} "
                          f"(it holds {sorted(REF.columns)}); drawing curves only")
                print(f"references drawn: {', '.join(drawn)}"
                      + (f"  (in the CSV but off: "
                         f"{', '.join(m for m in REF.columns if m not in REFCOL)})"
                         if set(REF.columns) - set(REFCOL) else "")
                      + f" over {RAW.split.nunique()} split(s) from {rpath}")

        # Chance for AUPRC is the positive rate of the test set, not 0.5
        PREV = PLO = PHI = PSD = None
        if metric == "auprc" and not a.no_chance:
            # The reference CSV is the usual source, but the per-round CSVs carry the same two
            # columns for the same (split, target) test sets, so a run with no references (a
            # fan-out whose ceiling was never fitted) still gets its floor drawn.
            SRC = (RAW if REF is not None and {"n_pos_test", "n_test"} <= set(RAW.columns)
                   else D if {"n_pos_test", "n_test"} <= set(D.columns) else None)
            if SRC is not None:
                pv = SRC.drop_duplicates(["split", "target"])
                gp = pv.groupby("target")
                # POOLED, not the mean of per-split ratios
                PREV = gp.n_pos_test.sum() / gp.n_test.sum()
                # The floor itself moves between splits
                r = (pv.n_pos_test / pv.n_test).groupby(pv.target)
                _pse = r.std(ddof=1) / np.sqrt(r.count())
                PLO, PHI = PREV - _pse, PREV + _pse
                # SE across splits, printed beside pi in the title
                PSD = _pse
            else:
                print("chance line: needs n_pos_test/n_test, in neither the reference CSV "
                      "nor the per-round CSVs; drawing none")
        # Balanced accuracy's chance level is FIXED: any constant predictor scores (TPR+TNR)/2
        # = 0.5 whatever the prevalence, so the floor is one line for every panel rather than a
        # per-target one. A curve below it is worse than answering the same thing every time.
        CHANCE = 0.5 if (metric == "bal_acc" and not a.no_chance) else None

        # default: best acquisition gap first; `personalisation` ranks by headroom instead
        if a.order == "personalisation":
            base = next((c for c in ("global_sklearn", "global_prior") if REF is not None
                         and c in REF.columns), None)
            if REF is None or "mixed_full" not in getattr(REF, "columns", []) or base is None:
                raise SystemExit("--order personalisation needs mixed_full and a pooled global "
                                "model in the reference CSV; found "
                                f"{list(getattr(REF, 'columns', []))}")
            pers = (REF["mixed_full"] - REF[base]).dropna().sort_values(ascending=False)
            seen = set(D.target)
            order = [t for t in pers.index if t in seen]
            order += [t for t in gap.index if t not in set(order)]      # any target without refs
            print(f"panel order: mixed_full - {base}, "
                  f"{pers.iloc[0]:+.3f} ({pers.index[0]}) .. {pers.iloc[-1]:+.3f} "
                  f"({pers.index[-1]})")
            order = order + ["MEAN"]
        elif a.order == "id":
            order = sorted(gap.index, key=lambda z: int(z[1:])) + ["MEAN"]
        else:
            order = list(gap.index) + ["MEAN"]
        # One knob for the type: a page-sized canvas needs smaller text, and hard-coded
        # point sizes are exactly what makes a shrunk figure illegible.
        FS = a.font_size
        bands, saved = (["se", "sd"] if a.band == "both" else [a.band]), []
        nrow = a.rows
        ncol = int(np.ceil(len(order) / nrow))
        # bal_acc shares auroc's bounded, directly comparable scale, so it shares its axis
        shy = {"yes": True, "no": False}.get(a.share_y, metric in ("auroc", "bal_acc"))
        for band in bands:
            fsz = tuple(a.figsize) if a.figsize else (2.15 * ncol, 2.4 * nrow)
            # A page-sized canvas gives each panel barely an inch, where the title and the
            # reference values -- sized for the 2.15in default -- run into their neighbours.
            # Precision is therefore spent in the order it is worth: full numbers while they
            # fit, then two decimals, then the +-SE goes last and only when even two decimals
            # collide. Nothing is dropped that the figure does not carry elsewhere: every SE
            # is in analysis/reference_auroc.csv.
            panel_w = fsz[0] / ncol
            tight = panel_w < 1.6               # 2dp, tighter padding, SEs still shown
            # The reference values WRAP rather than shrink or lose their SE. What fits on one
            # line is the axes width divided by the rendered label width; three of them do not
            # fit at 5 columns, so they go on two lines and the title lifts to make room.
            # Measured: "0.50+-0.01" renders 0.450in at 6pt, 0.370in at 5pt -- about
            # 0.0082in per point per character. The axes are narrower than the panel cell by
            # the y tick labels, hence the 0.34in allowance; budgeting against the full cell
            # is what let three labels overprint at 1.40in.
            n_ref = sum(1 for m in REFCOL if REF is not None and m in REF)
            _lab_w = 0.0082 * max(FS - 1, 1.0) * 10          # "0.50+-0.01" is 10 chars
            ref_per_line = max(1, min(n_ref, int((panel_w - 0.34) / max(_lab_w, 1e-6))))
            ref_lines = int(np.ceil(max(n_ref, 1) / ref_per_line))
            very_tight = False                               # wrapping replaced dropping
            fig, axes = plt.subplots(nrow, ncol, figsize=fsz,
                                     sharex=True, sharey=shy, squeeze=False)
            for ax, tgt in zip(axes.ravel(), order):
                d = D if tgt == "MEAN" else D[D.target == tgt]
                for m in methods:
                    g = d[d.method == m]
                    # Average within a split first, so the SE is across splits in the MEAN panel too
                    per = g.pivot_table(index="split", columns="round", values=metric)
                    mu = per.mean()
                    sd = per.std(ddof=1)
                    band_v = sd if band == "sd" else sd / np.sqrt(per.notna().sum())
                    # x stays "labels acquired"
                    xs = g.groupby("round").acquired.mean().reindex(mu.index)
                    ax.plot(xs.values, mu.values, color=COL.get(m, "grey"), lw=1.4,
                            label=LABEL.get(m, m))
                    ax.fill_between(xs.values, mu - band_v, mu + band_v, color=COL.get(m, "grey"),
                                    alpha=0.18, lw=0)
                reftxt = []
                if REF is not None:
                    for model, colour in REFCOL.items():
                        if model not in REF:
                            continue
                        if tgt == "MEAN":
                            v, se = REFM.get(model, np.nan), REFMSE.get(model, np.nan)
                        else:
                            v, se = REF[model].get(tgt, np.nan), REFSE[model].get(tgt, np.nan)
                        if np.isfinite(v):
                            ax.axhline(v, color=colour, lw=1.1, ls=REFLS.get(model, "--"),
                                       label=(f"{REFLABEL.get(model, model)} (100% labels)"
                                              if tgt == order[0] else None))
                            # SE in the title, not a band: a band is unreadable at this panel size
                            reftxt.append((colour, f"{v:.2f}" + (
                                "" if very_tight else
                                (f"$\\pm${se:.2f}" if np.isfinite(se) and se > 0 else ""))))
                pi = np.nan
                if PREV is not None:
                    pi = PREV.mean() if tgt == "MEAN" else PREV.get(tgt, np.nan)
                    if np.isfinite(pi):
                        # distinct from every other series: EU black, random orange, refs dashed
                        ax.axhline(pi, color="mediumblue", lw=1.1, ls=":",
                                   label=(r"chance ($\pi$, pooled)" if tgt == order[0] else None))
                    if PLO is not None:
                        lo_, hi_ = ((PLO.mean(), PHI.mean()) if tgt == "MEAN"
                                    else (PLO.get(tgt, np.nan), PHI.get(tgt, np.nan)))
                        if np.isfinite(lo_) and np.isfinite(hi_) and hi_ > lo_:
                            ax.axhspan(lo_, hi_, color="mediumblue", alpha=0.12, lw=0,
                                       label=(r"$\pi$ $\pm$1 SE over splits" if tgt == order[0]
                                              else None))
                if CHANCE is not None:
                    ax.axhline(CHANCE, color="mediumblue", lw=1.1, ls=":",
                               label=("chance (0.5)" if tgt == order[0] else None))
                # sd of pi across splits, for the title
                sd = np.nan
                if PSD is not None and np.isfinite(pi):
                    sd = PSD.mean() if tgt == "MEAN" else PSD.get(tgt, np.nan)
                sdt = "" if very_tight else (
                    (f"$\\pm${sd:.2f}" if tight else f"$\\pm${sd:.3f}")
                    if np.isfinite(sd) else "")
                pfmt = "%.2f" if tight else "%.3f"
                # one line of values needs the old pad; each extra line lifts the title further
                pad = ((8 if tight else 14) + (ref_lines - 1) * (FS + 0.5)) if reftxt else None
                # pi is a SUFFIX on the title, never the title itself: whether it is shown
                # is one decision, and which panel this is is another.
                pit = ""
                if not a.no_pi_title and np.isfinite(pi):
                    pit = (f"  $\\pi$={pfmt % pi}{sdt}" if tgt == "MEAN"
                           else f"  ($\\pi$={pfmt % pi}{sdt})")
                if tgt == "MEAN":
                    ax.set_title(f"MEAN (n={D.target.nunique()}){pit}", fontsize=FS,
                                 fontweight="bold", pad=pad)
                else:
                    # the signed gap is not printed: the panels are already ordered by it
                    ax.set_title(f"{tgt}{pit}", fontsize=FS, pad=pad)
                # Each 100%-label reference's value is written in ITS OWN line colour
                for j, (colour, txt) in enumerate(reftxt):
                    row_, col_ = divmod(j, ref_per_line)
                    # offset in POINTS from the axes top, so the spacing is the type's own and
                    # does not change with the panel's height
                    ax.annotate(txt, xy=((col_ + 0.5) / ref_per_line, 1.0),
                                xycoords="axes fraction", textcoords="offset points",
                                xytext=(0, 1.5 + (ref_lines - 1 - row_) * (FS + 0.5)),
                                ha="center", va="bottom", fontsize=FS - 1, color=colour)
                if metric == "auprc":
                    # a free AUPRC axis produces three-decimal ticks, so it is left shared
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                ax.tick_params(labelsize=FS - 1)
            for ax in axes.ravel()[len(order):]:
                ax.axis("off")
            for ax in axes[-1]:
                ax.set_xlabel("labels acquired", fontsize=FS)
            for ax in axes[:, 0]:
                ax.set_ylabel(f"test {MET}", fontsize=FS)
            # The legend sits across the top of the figure, where a suptitle would otherwise go
            rho_txt = "n/a (<4 splits)" if not np.isfinite(rho) else f"{rho:+.2f}"
            handles, labels = axes[0, 0].get_legend_handles_labels()
            # One row of entries only fits a figure wide enough to hold them. On a page-sized
            # canvas it does not, and because the figure is saved with bbox_inches="tight" the
            # overflow does not get clipped -- it WIDENS the saved page, silently undoing the
            # size that was asked for. So the legend wraps to whatever the width affords, and
            # the space reserved for it grows with the number of rows it took.
            # width of the LONGEST entry, not an average: the legend lays out on a uniform
            # column, so "personal_full (100% labels)" sets the pitch for every column
            per_entry = (0.60 * max(len(t) for t in labels) + 5.0) * (FS + 1) / 72.0
            leg_ncol = max(1, min(len(labels), int(fsz[0] / per_entry)))
            leg_rows = int(np.ceil(len(labels) / leg_ncol))
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0),
                       ncol=leg_ncol, fontsize=FS + 1, frameon=False)
            top = 1.0 - leg_rows * (FS + 1) / 72.0 * 2.2 / fsz[1]
            # h_pad opens the gap between grid ROWS. The reference values are ax.text artists in axes
            fig.tight_layout(rect=[0, 0, 1, top], h_pad=0.9 if tight else 2.4)
            # grid_<metric>_<band>.png, one short predictable name per figure. Whether siblings
            # were merged is NOT in the name -- stdout already lists the folders overlaid, and a
            # name that changes with what happens to be on disk is a name you cannot script.
            sfx = f"_by{a.order[:4]}" if a.order != "gap" else ""
            out = figure_path(run, f"{a.out or 'grid'}_{metric}_{band}{sfx}.{a.ext}")
            fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            saved.append(out)
            if a.legend and band == bands[0]:      # identical across bands, metric-specific
                saved.append(save_legend(handles, labels,
                                         figure_path(run, f"legend_{metric}.{a.ext}"),
                                         ncol=a.legend_ncol))
        print(f"{nsplit} split(s), {D.target.nunique()} targets, rounds 0-{R}")
        print(f"mean {MET} gap {gap.mean():+.4f} "
              f"(SE {gap.std(ddof=1) / np.sqrt(len(gap)):.4f}), "
              f"{alt} better on {int((gap > 0).sum())}/{len(gap)}; split-half rho {rho_txt}")
        for f in saved:
            print("saved", f)


if __name__ == "__main__":
    main()
