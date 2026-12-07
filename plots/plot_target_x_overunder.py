"""Target x round AUPRC heatmaps over a source x target over/under-querying matrix.

    python plots/plot_target_x_overunder.py --method laplace
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm      # noqa: E402
from matplotlib.gridspec import GridSpec                                 # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from load_data import get_target, load                                   # noqa: E402
from preprocess_data import canonical_ids, prepare_one                   # noqa: E402

METHOD = "laplace"
BASELINE = "random"
ROOT = "results/computer_work/global/cluster_result/computer_work"
RUN = os.path.join(ROOT, "computer_work_w15_{m}_r100x3_s5")
COHORT = "results/computer_work/full_global/computer_work_cohort_model_2per_r100x10_{m}"


from paths import read_config                                           # noqa: E402


def per_round(run):
    """-> {split: DataFrame} of the run's per-round rows."""
    out = {}
    for f in sorted(glob.glob(os.path.join(run, "per_round_split*.csv"))):
        d = pd.read_csv(f)
        out[int(d["split"].iloc[0])] = d
    return out


def queries(run):
    out = {}
    for f in sorted(glob.glob(os.path.join(run, "queries_split*.csv"))):
        d = pd.read_csv(f)
        out[int(d["split"].iloc[0])] = d
    return out


def pools_and_pi(cfg, splits):
    """-> pool sizes (n_runs, n_sources) and pi, each run's TEST prevalence averaged over runs."""
    data, cols = load(get_target(cfg["target"]), verbose=False)
    ids, pool, pos = canonical_ids(data), {}, {}
    for k in splits:
        sp, ids, _ = prepare_one(data, cols, seed=int(k), W=cfg["block"], ids=ids)
        pool[k] = pd.Series(sp.owner).map(sp.ids).value_counts()
        pos[k] = pd.Series({sp.ids[u]: float(np.mean(sp.yte[u])) for u in sp.users
                            if len(sp.yte[u])})
    return pd.DataFrame(pool).T, pd.DataFrame(pos).mean(axis=1)


def pi_markers(ax, M, pi):
    """A rule at the last round whose AUPRC is still at or below pi: above it is above chance."""
    for i in range(M.shape[0]):
        v = M[i]
        if not np.isfinite(v[0]):
            continue
        below = np.flatnonzero(v <= pi[i])
        # above chance from the start -> the crossing is round 0, drawn at the panel floor
        y = below[-1] + 0.5 if len(below) else -0.5
        ax.plot([i - 0.5, i + 0.5], [y, y], color="white", lw=4.0, zorder=3,
                solid_capstyle="butt")
        ax.plot([i - 0.5, i + 0.5], [y, y], color="#111", lw=2.0, zorder=4,
                solid_capstyle="butt")


def synthetic_check():
    """Per-run differences, then average -- never the other way round."""
    q = np.array([[1., 4., 1.], [1., 2., 3.]])
    pool = np.array([[50., 30., 20.], [40., 60., 100.]])
    per_run = ((q / q.sum(axis=1, keepdims=True))
               - (pool / pool.sum(axis=1, keepdims=True))).mean(axis=0)
    pooled = (q.sum(0) / q.sum()) - (pool.sum(0) / pool.sum())
    assert np.allclose(per_run, [-0.18, 0.20, -0.02], atol=5e-3), per_run
    assert np.allclose(pooled, [-0.13, 0.20, -0.07], atol=5e-3), pooled
    print(f"synthetic: per-run {np.round(per_run, 3)}, pooled-first {np.round(pooled, 3)}")


def cohort_figure(a):
    """Cohort run: one stream for everybody, so panel 3 is source x round."""
    fmt = a.run_fmt or COHORT
    run_e, run_r = fmt.format(m=a.method), fmt.format(m=a.baseline)
    cfg = read_config(run_e)
    Re, Rr, Qe = per_round(run_e), per_round(run_r), queries(run_e)
    splits = sorted(set(Re) & set(Rr) & set(Qe))
    pool_df, pi = pools_and_pi(cfg, splits)

    ids = list(pi.sort_values(ascending=False).index)
    nt, nr = len(ids), int(max(Re[splits[0]]["round"])) + 1
    pos = {p: i for i, p in enumerate(ids)}
    nbin = int(np.ceil((nr - 1) / a.bins))

    E = np.full((len(splits), nt, nr), np.nan)
    R = np.full((len(splits), nt, nr), np.nan)
    for arr, src in ((E, Re), (R, Rr)):
        for k_i, k in enumerate(splits):
            w = src[k].pivot_table(index="target", columns="round", values="auprc")
            for tg, row in w.iterrows():
                arr[k_i, pos[tg]] = row.reindex(range(nr)).values

    P = pool_df[ids].values.astype(float)
    Dk = np.full((len(splits), nbin, nt), np.nan)
    for k_i, k in enumerate(splits):
        q = Qe[k].copy()
        q["bin"] = ((q["round"] - 1) // a.bins).astype(int)
        C = (q.groupby(["bin", "owner"]).size().unstack("owner")
             .reindex(index=range(nbin), columns=ids).fillna(0.0).values)
        tot = C.sum(axis=1)
        qs = np.divide(C, tot[:, None], out=np.full_like(C, np.nan), where=tot[:, None] > 0)
        assert np.allclose(np.nansum(qs[tot > 0], axis=1), 1.0)
        ps = P[k_i] / P[k_i].sum()
        assert np.isclose(ps.sum(), 1.0)
        Dk[k_i] = qs - ps[None, :]
    D = np.nanmean(Dk, axis=0)
    Em, Rm = np.nanmean(E, axis=0), np.nanmean(R, axis=0)
    print(f"shapes: E {E.shape}, R {R.shape}, D {D.shape}, pool {P.shape}, pi {pi.shape}")

    pi_v = pi[ids].values
    assert pi_v.shape == (nt,), pi_v.shape
    lo, hi = np.nanpercentile(np.concatenate([Em.ravel(), Rm.ravel()]), [2, 98])
    fig = plt.figure(figsize=(15, 15.5), facecolor="white")
    gs = GridSpec(3, 1, figure=fig, height_ratios=[0.85, 0.85, 3], hspace=0.06)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    ax2 = fig.add_subplot(gs[2], sharex=ax0)

    for ax, M, lab, col in ((ax0, Em, "EU (cohort)\nAL round", "#2b2b2b"),
                            (ax1, Rm, f"{a.baseline}\nAL round", "#e08214")):
        im = ax.imshow(M.T, origin="lower", extent=(-0.5, nt - 0.5, -0.5, nr - 0.5),
                       aspect="auto", interpolation="nearest", cmap="viridis",
                       vmin=lo, vmax=hi)
        pi_markers(ax, M, pi_v)
        ax.set_yticks([0, (nr - 1) // 2, nr - 1])
        ax.tick_params(labelsize=10, length=0, colors="#666", labelbottom=False)
        ax.set_ylabel(lab, fontsize=13, fontweight="bold", color=col, labelpad=8)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=[ax0, ax1], fraction=0.025, pad=0.015, aspect=18)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=10, colors="#666")
    cb.set_label("target test AUPRC\n— = $\pi$", fontsize=12, color="#333")

    cmap = LinearSegmentedColormap.from_list("ou", ["#2166ac", "#f2f2f2", "#b2182b"])
    norm = TwoSlopeNorm(vmin=min(np.nanmin(D), -1e-3), vcenter=0.0,
                        vmax=max(np.nanmax(D), 1e-3))
    im2 = ax2.imshow(D, origin="lower", aspect="auto", interpolation="nearest",
                     extent=(-0.5, nt - 0.5, -0.5, nbin - 0.5), cmap=cmap, norm=norm)
    ax2.set_xticks(np.arange(nt))
    ax2.set_xticklabels(ids, rotation=90, fontsize=9, fontweight="bold", color="#222")
    ax2.set_yticks(np.arange(nbin))
    ax2.set_yticklabels([f"{i * a.bins + 1}-{(i + 1) * a.bins}" for i in range(nbin)],
                        fontsize=9, fontweight="bold", color="#222")
    ax2.tick_params(length=0, labelbottom=True)
    ax2.set_xlabel("source  (whose labels were bought)", fontsize=13, color="#333", labelpad=8)
    ax2.set_ylabel("AL round", fontsize=13, color="#333", labelpad=8)
    for g_ in np.arange(4.5, nt - 1, 5):
        ax2.axvline(g_, color="white", lw=1.2)
    for g_ in np.arange(0.5, nbin - 1, 1):
        ax2.axhline(g_, color="white", lw=1.2)
    for s in ax2.spines.values():
        s.set_visible(False)
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.025, pad=0.015, aspect=40)
    cb2.outline.set_visible(False)
    cb2.ax.tick_params(labelsize=10, colors="#666")
    cb2.set_label("query share - pool share\n" + r"$\leftarrow$ under-queried"
                  "    " r"over-queried $\rightarrow$", fontsize=12, color="#333")

    out = a.out or os.path.join(run_e, "figures")
    os.makedirs(out, exist_ok=True)
    png = os.path.join(out, f"cohort_{a.method}_rounds_overunder.png")
    fig.savefig(png, dpi=170, bbox_inches="tight", facecolor="white")
    npz = os.path.join(run_e, "analysis", "D_overunder_rounds.npz")
    os.makedirs(os.path.dirname(npz), exist_ok=True)
    np.savez(npz, D=D, Dk=Dk, ids=np.array(ids), splits=np.array(splits))
    print(f"saved {png}\nsaved {npz}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--baseline", default=BASELINE)
    ap.add_argument("--out", default=None)
    ap.add_argument("--run_fmt", default=None, help="run-folder pattern with {m}")
    ap.add_argument("--scope", default="global", choices=["global", "full_global"],
                    help="full_global: the cohort run, whose panel 3 is source x round")
    ap.add_argument("--bins", type=int, default=10, help="full_global: rounds per panel-3 row")
    a = ap.parse_args()
    if a.scope == "full_global":
        return cohort_figure(a)
    synthetic_check()

    fmt = a.run_fmt or RUN
    run_e, run_r = fmt.format(m=a.method), fmt.format(m=a.baseline)
    cfg = read_config(run_e)
    Re, Rr, Qe = per_round(run_e), per_round(run_r), queries(run_e)
    splits = sorted(set(Re) & set(Rr) & set(Qe))
    pool_df, pi = pools_and_pi(cfg, splits)

    ids = list(pi.sort_values(ascending=False).index)                    # pi orders both axes
    nt, nr = len(ids), int(max(Re[splits[0]]["round"])) + 1
    pos = {p: i for i, p in enumerate(ids)}

    E = np.full((len(splits), nt, nr), np.nan)
    R = np.full((len(splits), nt, nr), np.nan)
    for arr, src in ((E, Re), (R, Rr)):
        for k_i, k in enumerate(splits):
            w = src[k].pivot_table(index="target", columns="round", values="auprc")
            for t, row in w.iterrows():
                arr[k_i, pos[t]] = row.reindex(range(nr)).values

    nacq = nr - 1
    Q = np.zeros((len(splits), nt, nt, nacq))
    for k_i, k in enumerate(splits):
        g = Qe[k].groupby(["target", "owner", "round"]).size()
        for (t, s, rd), v in g.items():
            Q[k_i, pos[t], pos[s], int(rd) - 1] = v

    P = pool_df[ids].values.astype(float)                                # (n_runs, n_sources)
    print(f"shapes: E {E.shape}, R {R.shape}, Q {Q.shape}, pool {P.shape}, pi {pi.shape}")
    assert E.shape == R.shape == (len(splits), nt, nr)
    assert Q.shape == (len(splits), nt, nt, nacq) and P.shape == (len(splits), nt)

    # per run, then average: pools differ between runs, so pooling first mismatches them
    Dk = np.full((len(splits), nt, nt), np.nan)
    for k_i in range(len(splits)):
        C = Q[k_i].sum(axis=-1)                                          # (target, source)
        tot = C.sum(axis=1)
        qs = np.divide(C, tot[:, None], out=np.full_like(C, np.nan), where=tot[:, None] > 0)
        assert np.allclose(np.nansum(qs[tot > 0], axis=1), 1.0)
        ps = P[k_i] / P[k_i].sum()
        assert np.isclose(ps.sum(), 1.0)
        Dk[k_i] = (qs - ps[None, :]).T                                   # (source, target)
    D = np.nanmean(Dk, axis=0)
    Em, Rm = np.nanmean(E, axis=0), np.nanmean(R, axis=0)

    pi_v = pi[ids].values
    assert pi_v.shape == (nt,), pi_v.shape
    lo, hi = np.nanpercentile(np.concatenate([Em.ravel(), Rm.ravel()]), [2, 98])
    fig = plt.figure(figsize=(15, 15.5), facecolor="white")
    gs = GridSpec(3, 1, figure=fig, height_ratios=[0.85, 0.85, 3], hspace=0.06)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    ax2 = fig.add_subplot(gs[2], sharex=ax0)

    for ax, M, lab, col in ((ax0, Em, f"{a.method.upper()}\nAL round", "#2b2b2b"),
                            (ax1, Rm, f"{a.baseline}\nAL round", "#e08214")):
        im = ax.imshow(M.T, origin="lower", extent=(-0.5, nt - 0.5, -0.5, nr - 0.5),
                       aspect="auto", interpolation="nearest", cmap="viridis",
                       vmin=lo, vmax=hi)
        pi_markers(ax, M, pi_v)
        ax.set_yticks([0, (nr - 1) // 2, nr - 1])
        ax.tick_params(labelsize=10, length=0, colors="#666", labelbottom=False)
        ax.set_ylabel(lab, fontsize=13, fontweight="bold", color=col, labelpad=8)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=[ax0, ax1], fraction=0.025, pad=0.015, aspect=18)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=10, colors="#666")
    cb.set_label("target test AUPRC\n— = $\pi$", fontsize=12, color="#333")

    cmap = LinearSegmentedColormap.from_list("ou", ["#2166ac", "#f2f2f2", "#b2182b"])
    # asymmetric on purpose: under-querying can only go as far as minus the pool share
    norm = TwoSlopeNorm(vmin=-(P / P.sum(axis=1, keepdims=True)).mean(axis=0).max(),
                        vcenter=0.0, vmax=0.25)
    im2 = ax2.imshow(D, aspect="auto", interpolation="nearest",
                     extent=(-0.5, nt - 0.5, nt - 0.5, -0.5), cmap=cmap, norm=norm)
    ax2.set_xticks(np.arange(nt))
    ax2.set_xticklabels(ids, rotation=90, fontsize=9, fontweight="bold", color="#222")
    ax2.set_yticks(np.arange(nt))
    ax2.set_yticklabels(ids, fontsize=9, fontweight="bold", color="#222")
    ax2.tick_params(length=0, labelbottom=True)
    ax2.set_xlabel("target  (whose model)", fontsize=13, color="#333", labelpad=8)
    ax2.set_ylabel("source", fontsize=13, color="#333", labelpad=8)
    for g_ in np.arange(4.5, nt - 1, 5):
        ax2.axhline(g_, color="white", lw=1.2)
        ax2.axvline(g_, color="white", lw=1.2)
    for s in ax2.spines.values():
        s.set_visible(False)
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.025, pad=0.015, aspect=40, extend="max",
                       ticks=[-0.05, 0, 0.1, 0.2])
    cb2.outline.set_visible(False)
    cb2.ax.tick_params(labelsize=10, colors="#666")
    cb2.set_label("query share - pool share\n" + r"$\leftarrow$ under-queried"
                  "    " r"over-queried $\rightarrow$", fontsize=12, color="#333")

    out = a.out or os.path.join(run_e, "figures")
    os.makedirs(out, exist_ok=True)
    png = os.path.join(out, f"target_x_{a.method.upper()}_rounds_overunder.png")
    fig.savefig(png, dpi=170, bbox_inches="tight", facecolor="white")
    npz = os.path.join(run_e, "analysis", "D_overunder.npz")
    os.makedirs(os.path.dirname(npz), exist_ok=True)
    np.savez(npz, D=D, Dk=Dk, ids=np.array(ids), splits=np.array(splits))
    print(f"saved {png}\nsaved {npz}")


if __name__ == "__main__":
    main()
