"""Turn the long score table into the five reported tables.

Every comparison here is *paired*: a pooled condition is only ever compared with condition A
on the same target, the same acquisition function, the same seed and the same budget, because
the whole question is per participant. Averaging first and differencing second would hide the
participants that sharing hurts, which is the thing being measured.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .conditions import MAIN_N, N_VALUES, VARIANTS
from .data import SETTINGS

KEY = ["setting", "target", "acquisition", "budget", "seed"]
ARM = ["condition", "n_neighbors", "source_variant"]
BASE = "A_individual"


# ----------------------------------------------------------------- 2. per-target gain table
def gain_table(long):
    """One row per (setting, target, arm, acquisition, budget): seed-mean gain over A and its
    standard deviation across seeds.

    The gain is differenced within a seed first. The sd is therefore the spread of the *paired
    difference*, which is what tells you whether a negative gain for one participant is a real
    loss or just seed noise.
    """
    a = (long[long.condition == BASE]
         .set_index(KEY)["bal_acc"].rename("acc_A"))
    p = long[long.condition != BASE].copy()
    p = p.join(a, on=KEY)
    p["gain"] = p.bal_acc - p.acc_A
    g = (p.groupby(["setting", "target", *ARM, "acquisition", "budget"], dropna=False)
          .agg(acc=("bal_acc", "mean"), acc_A=("acc_A", "mean"),
               gain_mean=("gain", "mean"), gain_sd=("gain", "std"),
               n_seeds=("gain", "size"), n_source_rows=("n_source_rows", "mean"),
               n_test=("n_test", "first"), n_test_pos=("n_test_pos", "first"))
          .reset_index())
    g["gain_sd"] = g.gain_sd.fillna(0.0)
    # a loss that is larger than this participant's own seed-to-seed spread is not noise
    g["real_loss"] = (g.gain_mean < 0) & (g.gain_mean.abs() > g.gain_sd)
    return g


# ----------------------------------------------------------------- 3. summary per setting
def _wilcoxon(x):
    """Signed-rank p-value, or NaN when the test is not defined (n < 2 or all-zero diffs)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2 or np.allclose(x, 0):
        return np.nan, np.nan
    try:
        s, p = wilcoxon(x, zero_method="wilcox", alternative="two-sided")
        return float(s), float(p)
    except ValueError:
        return np.nan, np.nan


def summary(long, gains=None):
    """Per (setting, arm, acquisition, budget): the distribution of per-target gains.

    `share_negative` is the fraction of target participants whom this pooled condition makes
    worse; `share_real_loss` is the fraction whose loss exceeds their own seed sd. Those two
    columns, not the median, are the answer to "does pooling hurt anyone".
    """
    g = gain_table(long) if gains is None else gains
    rows = []
    for keys, sub in g.groupby(["setting", *ARM, "acquisition", "budget"], dropna=False):
        s, p = _wilcoxon(sub.gain_mean)
        rows.append(dict(zip(["setting", *ARM, "acquisition", "budget"], keys),
                         n_targets=len(sub), mean_gain=sub.gain_mean.mean(),
                         median_gain=sub.gain_mean.median(), worst_gain=sub.gain_mean.min(),
                         best_gain=sub.gain_mean.max(),
                         share_negative=float((sub.gain_mean < 0).mean()),
                         share_real_loss=float(sub.real_loss.mean()),
                         wilcoxon_stat_vs_A=s, wilcoxon_p_vs_A=p,
                         mean_acc=sub.acc.mean(), mean_acc_A=sub.acc_A.mean()))
    return pd.DataFrame(rows).sort_values(
        ["setting", "budget", "condition", "n_neighbors", "source_variant", "acquisition"]
    ).reset_index(drop=True)


def c_vs_d(long, gains=None):
    """C (similar donors) against D (random donors), paired per target at the same N and variant.

    This is the test that isolates the value of the *similarity measure* rather than the value
    of pooling: both arms hand the model the same number of donors and the same number of
    labels, and differ only in how the donors were chosen.
    """
    g = gain_table(long) if gains is None else gains
    idx = ["setting", "target", "n_neighbors", "source_variant", "acquisition", "budget"]
    c = g[g.condition == "C_similar"].set_index(idx)["acc"]
    d = g[g.condition == "D_random"].set_index(idx)["acc"]
    j = pd.concat([c.rename("acc_C"), d.rename("acc_D")], axis=1, join="inner").reset_index()
    j["diff_C_minus_D"] = j.acc_C - j.acc_D
    rows = []
    for keys, sub in j.groupby(["setting", "n_neighbors", "source_variant", "acquisition",
                                "budget"], dropna=False):
        s, p = _wilcoxon(sub.diff_C_minus_D)
        rows.append(dict(zip(["setting", "n_neighbors", "source_variant", "acquisition",
                              "budget"], keys),
                         n_targets=len(sub), mean_diff=sub.diff_C_minus_D.mean(),
                         median_diff=sub.diff_C_minus_D.median(),
                         share_C_better=float((sub.diff_C_minus_D > 0).mean()),
                         wilcoxon_stat=s, wilcoxon_p=p))
    return pd.DataFrame(rows).sort_values(["setting", "budget", "n_neighbors",
                                           "source_variant", "acquisition"]).reset_index(drop=True)


# ----------------------------------------------------------------- 4. crossover budget
def crossover(long):
    """The smallest budget at which the target's own labels alone match or beat the pooled arm.

    "none" means pooling was still ahead at the largest budget tested -- i.e. within the range
    of this experiment, that participant never stops benefiting from other people's labels.
    Computed on seed-means, per target and arm.
    """
    m = (long.groupby(["setting", "target", *ARM, "acquisition", "budget"], dropna=False)
             ["bal_acc"].mean().reset_index())
    a = m[m.condition == BASE].set_index(
        ["setting", "target", "acquisition", "budget"])["bal_acc"].rename("acc_A")
    p = m[m.condition != BASE].join(a, on=["setting", "target", "acquisition", "budget"])
    rows = []
    for keys, sub in p.groupby(["setting", "target", *ARM, "acquisition"], dropna=False):
        sub = sub.sort_values("budget")
        hit = sub[(sub.acc_A >= sub.bal_acc) & (sub.budget > 0)]
        rows.append(dict(zip(["setting", "target", *ARM, "acquisition"], keys),
                         crossover_budget=int(hit.budget.iloc[0]) if len(hit) else -1,
                         crossover="none" if not len(hit) else str(int(hit.budget.iloc[0])),
                         max_budget=int(sub.budget.max())))
    return pd.DataFrame(rows).sort_values(
        ["setting", *ARM, "acquisition", "target"]).reset_index(drop=True)


# ----------------------------------------------------------------- 6. participants per setting
def participant_summary(el):
    """Per sensor setting: how many participants were skipped and why, with the label counts."""
    el = el.copy()
    el["reason_kind"] = np.where(el.eligible_target, "eligible",
                                 el.reason.str.split(";").str[0].str.split("<").str[0].str.strip())
    counts = (el.groupby(["setting", "reason_kind"]).size().rename("n_participants")
                .reset_index())
    tot = el.groupby("setting").agg(n_carrying_label=("uuid", "size"),
                                    n_eligible=("eligible_target", "sum"),
                                    n_usable_as_source=("usable_as_source", "sum")).reset_index()
    counts["n_skipped"] = counts.setting.map(
        tot.set_index("setting").n_carrying_label - tot.set_index("setting").n_eligible)
    return counts.merge(tot, on="setting"), el


# ----------------------------------------------------------------- 7. cross-sensor Table 2
def table2(long, budgets=(20, 80), acq=None):
    """Adaimi & Thomaz Table 2 layout: rows are conditions, columns are the seven sensor sets.

    Reported once per acquisition function and once averaged over all three, so that no single
    acquisition function has to stand in for the others.
    """
    d = long if acq is None else long[long.acquisition == acq]
    d = d[d.budget.isin(budgets)]
    d = d.assign(arm=d.condition + np.where(d.n_neighbors > 0, "_N" + d.n_neighbors.astype(str),
                                            "") + np.where(d.source_variant == "none", "",
                                                           "_" + d.source_variant))
    t = (d.pivot_table(index="arm", columns=["budget", "setting"], values="bal_acc",
                       aggfunc="mean"))
    cols = [(b, s) for b in budgets for s in SETTINGS if (b, s) in t.columns]
    return t.reindex(columns=pd.MultiIndex.from_tuples(cols, names=["budget", "setting"]))


# ----------------------------------------------------------------- driver
def run(out, long=None, el=None):
    """Write every table into `out`. Reads scores_long.csv / participants.csv if not passed."""
    long = pd.read_csv(os.path.join(out, "scores_long.csv")) if long is None else long
    el = pd.read_csv(os.path.join(out, "participants.csv")) if el is None else el
    g = gain_table(long)
    s = summary(long, g)
    cd = c_vs_d(long, g)
    x = crossover(long)
    pc, el2 = participant_summary(el)
    g.to_csv(os.path.join(out, "gain_per_target.csv"), index=False)
    s.to_csv(os.path.join(out, "summary_by_setting.csv"), index=False)
    cd.to_csv(os.path.join(out, "c_vs_d.csv"), index=False)
    x.to_csv(os.path.join(out, "crossover.csv"), index=False)
    pc.to_csv(os.path.join(out, "participants_by_setting.csv"), index=False)
    el2.to_csv(os.path.join(out, "participants.csv"), index=False)
    for a in [None, *sorted(long.acquisition.unique())]:
        t = table2(long, acq=a)
        t.to_csv(os.path.join(out, f"table2_{a or 'all_acq'}.csv"))
    with open(os.path.join(out, "tables.txt"), "w") as f:
        for name, t in [("TABLE 2 (mean balanced accuracy, all acquisitions)", table2(long)),
                        ("SUMMARY (N=5, main setting)",
                         s[(s.n_neighbors.isin([0, MAIN_N]))]),
                        ("C vs D", cd[cd.n_neighbors == MAIN_N])]:
            f.write(f"\n{'=' * 100}\n{name}\n{'=' * 100}\n{t.to_string()}\n")
    return dict(gain=g, summary=s, c_vs_d=cd, crossover=x, participants=pc, table2=table2(long))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    a = ap.parse_args()
    r = run(a.out)
    print(r["table2"].round(3).to_string())
