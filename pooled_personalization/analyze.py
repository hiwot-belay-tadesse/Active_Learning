"""Turn the long score table into the reported tables: global pool against personal pool.

Every comparison is paired -- same target, same sensor setting, same acquisition, same seed,
same budget -- because the question is per participant. Averaging first and differencing second
would hide the people for whom querying the cohort is worse than querying themselves.

`gain` throughout means GLOBAL minus PERSONAL at the same budget. Both arms bought the same
number of labels, so it is a like-for-like difference and not a head start.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .data import SETTINGS

KEY = ["setting", "target", "acquisition", "budget", "seed"]
BASE = "personal"


# ----------------------------------------------------------------- per-target gain
def gain_table(long):
    """One row per (setting, target, acquisition, budget): seed-mean gain and its sd."""
    a = long[long.pool == BASE].set_index(KEY)["bal_acc"].rename("acc_personal")
    s = long[long.pool == "global"].join(a, on=KEY)
    s["gain"] = s.bal_acc - s.acc_personal
    g = (s.groupby(["setting", "target", "acquisition", "budget"], dropna=False)
          .agg(acc_global=("bal_acc", "mean"), acc_personal=("acc_personal", "mean"),
               gain_mean=("gain", "mean"), gain_sd=("gain", "std"), n_seeds=("gain", "size"),
               self_share=("self_share", "mean"), n_from_target=("n_from_target", "mean"),
               n_test=("n_test", "first"), n_test_pos=("n_test_pos", "first"))
          .reset_index())
    g["gain_sd"] = g.gain_sd.fillna(0.0)
    # a loss bigger than this participant's own seed-to-seed spread is not noise
    g["real_loss"] = (g.gain_mean < 0) & (g.gain_mean.abs() > g.gain_sd)
    return g


def _wilcoxon(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2 or np.allclose(x, 0):
        return np.nan, np.nan
    try:
        st, p = wilcoxon(x, zero_method="wilcox", alternative="two-sided")
        return float(st), float(p)
    except ValueError:
        return np.nan, np.nan


def summary(long, gains=None):
    """Per (setting, acquisition, budget): the distribution of per-target gains.

    `share_negative` is the fraction of targets the global pool made worse; `share_real_loss`
    the fraction whose loss exceeds their own seed sd. Those columns, not the median, are the
    answer to "does querying the cohort hurt anyone".
    """
    g = gain_table(long) if gains is None else gains
    rows = []
    for keys, sub in g.groupby(["setting", "acquisition", "budget"], dropna=False):
        st, p = _wilcoxon(sub.gain_mean)
        rows.append(dict(zip(["setting", "acquisition", "budget"], keys),
                         n_targets=len(sub), mean_gain=sub.gain_mean.mean(),
                         median_gain=sub.gain_mean.median(), worst_gain=sub.gain_mean.min(),
                         best_gain=sub.gain_mean.max(),
                         share_negative=float((sub.gain_mean < 0).mean()),
                         share_real_loss=float(sub.real_loss.mean()),
                         wilcoxon_stat=st, wilcoxon_p=p,
                         mean_acc_global=sub.acc_global.mean(),
                         mean_acc_personal=sub.acc_personal.mean(),
                         mean_self_share=sub.self_share.mean()))
    return pd.DataFrame(rows).sort_values(["setting", "budget", "acquisition"]
                                          ).reset_index(drop=True)


def self_share_table(long):
    """How often the global arm came back to the target, per setting / acquisition / budget.

    The null expectation is the target's share of the global pool: if the acquisition were
    indifferent it would buy the target's rows at roughly that rate. Anything above it is the
    acquisition preferring the target's own data without being told to.
    """
    s = long[(long.pool == "global") & (long.budget > 0)]
    if s.empty:
        return pd.DataFrame()
    return (s.groupby(["setting", "acquisition", "budget"])
             .agg(self_share=("self_share", "mean"), self_share_sd=("self_share", "std"),
                  n_from_target=("n_from_target", "mean"), n_pool=("n_pool", "first"),
                  n_targets=("target", "nunique")).reset_index())


# ----------------------------------------------------------------- who supplied the labels
def contributors(q, cumulative=True):
    """Per (setting, target, acquisition, round): who the global arm bought from.

    Counts are pooled across seeds, so a donor that only wins under one seed does not read as
    this target's supplier. `cumulative` counts every purchase up to and including the round,
    which is what matters for "whose data is this model made of"; set it False for the marginal
    picks of that round alone.

    Reported per round: the top contributor and their share, the target's own share, and the
    share held by the top three -- a concentration measure, because "one donor supplied 40 %"
    and "forty donors supplied 1 % each" are different findings with the same mean.
    """
    if q is None or not len(q):
        return pd.DataFrame(), pd.DataFrame()
    g = ["setting", "target", "acquisition"]
    rounds = sorted(q["round"].unique())
    per_round, tops = [], []
    for keys, sub in q.groupby(g, dropna=False):
        for r in rounds:
            part = sub[sub["round"] <= r] if cumulative else sub[sub["round"] == r]
            if not len(part):
                continue
            c = part.owner.value_counts()
            tot = int(c.sum())
            self_n = int(c.get(keys[1], 0))
            top_owner = c.index[0]
            for owner, n in c.items():
                per_round.append(dict(zip(g, keys), round=r, owner=owner, n=int(n),
                                      share=n / tot, is_self=bool(owner == keys[1])))
            tops.append(dict(zip(g, keys), round=r, n_labels=tot,
                             top_owner=top_owner, top_n=int(c.iloc[0]),
                             top_share=float(c.iloc[0] / tot),
                             top_is_self=bool(top_owner == keys[1]),
                             self_n=self_n, self_share=self_n / tot,
                             top3_share=float(c.iloc[:3].sum() / tot),
                             n_distinct_donors=int((c.index != keys[1]).sum())))
    return pd.DataFrame(per_round), pd.DataFrame(tops)


def contributor_summary(tops):
    """Cohort view: per setting / acquisition / round, how concentrated the buying was."""
    if tops is None or not len(tops):
        return pd.DataFrame()
    return (tops.groupby(["setting", "acquisition", "round"])
                .agg(n_targets=("target", "nunique"), mean_self_share=("self_share", "mean"),
                     share_top_is_self=("top_is_self", "mean"),
                     mean_top_share=("top_share", "mean"),
                     mean_top3_share=("top3_share", "mean"),
                     mean_distinct_donors=("n_distinct_donors", "mean"),
                     mean_labels=("n_labels", "mean")).reset_index())


def crossover(long):
    """Smallest budget at which the personal pool matches or beats the global pool.

    "none" means the global pool was still ahead at the largest budget tested -- within this
    experiment's range, that participant never stops benefiting from being able to query others.
    """
    m = (long.groupby(["setting", "target", "pool", "acquisition", "budget"])["bal_acc"]
             .mean().reset_index())
    piv = m.pivot_table(index=["setting", "target", "acquisition", "budget"],
                        columns="pool", values="bal_acc").reset_index()
    if "global" not in piv or BASE not in piv:
        return pd.DataFrame()
    rows = []
    for keys, sub in piv.groupby(["setting", "target", "acquisition"]):
        sub = sub.sort_values("budget")
        hit = sub[(sub[BASE] >= sub["global"]) & (sub.budget > 0)]
        rows.append(dict(zip(["setting", "target", "acquisition"], keys),
                         crossover_budget=int(hit.budget.iloc[0]) if len(hit) else -1,
                         crossover="none" if not len(hit) else str(int(hit.budget.iloc[0])),
                         max_budget=int(sub.budget.max())))
    return pd.DataFrame(rows).sort_values(["setting", "acquisition", "target"]
                                          ).reset_index(drop=True)


def participant_summary(el):
    """Per sensor setting: how many participants were skipped and why."""
    el = el.copy()
    el["reason_kind"] = np.where(el.eligible_target, "eligible",
                                 el.reason.str.split(";").str[0].str.split("<").str[0].str.strip())
    counts = el.groupby(["setting", "reason_kind"]).size().rename("n_participants").reset_index()
    tot = el.groupby("setting").agg(n_carrying_label=("uuid", "size"),
                                    n_eligible=("eligible_target", "sum"),
                                    n_usable_as_source=("usable_as_source", "sum")).reset_index()
    return counts.merge(tot, on="setting"), el


def table2(long, budgets=(20, 80)):
    """Adaimi & Thomaz Table 2 layout: rows are (pool, acquisition), columns the sensor sets."""
    d = long[long.budget.isin(budgets)]
    d = d.assign(arm=d.pool + " / " + d.acquisition)
    t = d.pivot_table(index="arm", columns=["budget", "setting"], values="bal_acc",
                      aggfunc="mean")
    cols = [(b, s) for b in budgets for s in SETTINGS if (b, s) in t.columns]
    return t.reindex(columns=pd.MultiIndex.from_tuples(cols, names=["budget", "setting"]))


POOLS = ("personal", "global")


def per_pool(out, long, ceil=None):
    """Write each model's own summary into its subfolder.

    The top level keeps everything that COMPARES the two arms -- a gain, a crossover and a
    Wilcoxon test only exist as a pair. Each subfolder gets the one-arm view: its curves
    averaged over targets, and its own 100 %-label ceiling.
    """
    made = []
    for pool in POOLS:
        sub = long[long.pool == pool]
        if not len(sub):
            continue
        d = os.path.join(out, pool)
        os.makedirs(d, exist_ok=True)
        curve = (sub.groupby(["setting", "acquisition", "budget"])
                    .agg(bal_acc=("bal_acc", "mean"), sd_across_targets=("bal_acc", "std"),
                         n_targets=("target", "nunique"), one_class=("one_class", "mean"))
                    .reset_index())
        curve.to_csv(os.path.join(d, "curves.csv"), index=False)
        per_t = (sub.groupby(["setting", "target", "acquisition", "budget"])
                    .agg(bal_acc=("bal_acc", "mean"), sd_across_seeds=("bal_acc", "std"))
                    .reset_index())
        per_t.to_csv(os.path.join(d, "per_target.csv"), index=False)
        if ceil is not None and len(ceil):
            c = ceil[ceil.pool == pool]
            if len(c):
                c.to_csv(os.path.join(d, "ceilings.csv"), index=False)
        made.append(d)
    return made


def run(out, long=None, el=None, q=None):
    long = pd.read_csv(os.path.join(out, "scores_long.csv")) if long is None else long
    el = pd.read_csv(os.path.join(out, "participants.csv")) if el is None else el
    qpath = os.path.join(out, "queries_long.csv")
    if q is None and os.path.exists(qpath):
        q = pd.read_csv(qpath)
    cpath = os.path.join(out, "ceilings.csv")
    ceil = pd.read_csv(cpath) if os.path.exists(cpath) else None
    per_pool(out, long, ceil)
    g = gain_table(long)
    s = summary(long, g)
    ss = self_share_table(long)
    x = crossover(long)
    pc, el2 = participant_summary(el)
    g.to_csv(os.path.join(out, "gain_per_target.csv"), index=False)
    s.to_csv(os.path.join(out, "summary_by_setting.csv"), index=False)
    ss.to_csv(os.path.join(out, "self_share.csv"), index=False)
    x.to_csv(os.path.join(out, "crossover.csv"), index=False)
    pc.to_csv(os.path.join(out, "participants_by_setting.csv"), index=False)
    el2.to_csv(os.path.join(out, "participants.csv"), index=False)
    t2 = table2(long)
    t2.to_csv(os.path.join(out, "table2.csv"))
    per_round, tops = contributors(q)
    csum = contributor_summary(tops)
    if len(tops):
        per_round.to_csv(os.path.join(out, "contributors_per_round.csv"), index=False)
        tops.to_csv(os.path.join(out, "top_contributor.csv"), index=False)
        csum.to_csv(os.path.join(out, "contributor_summary.csv"), index=False)
    with open(os.path.join(out, "tables.txt"), "w") as f:
        for name, t in [("TABLE 2 - mean balanced accuracy (global vs personal pool)", t2),
                        ("SUMMARY - global minus personal, per target", s),
                        ("SELF SHARE - how much of the global budget went to the target", ss),
                        ("WHO SUPPLIED THE LABELS - concentration per round", csum)]:
            f.write(f"\n{'=' * 100}\n{name}\n{'=' * 100}\n{t.to_string()}\n")
    return dict(gain=g, summary=s, self_share=ss, crossover=x, participants=pc, table2=t2,
                contributors=per_round, top_contributor=tops, contributor_summary=csum)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    a = ap.parse_args()
    print(run(a.out)["table2"].round(3).to_string())
