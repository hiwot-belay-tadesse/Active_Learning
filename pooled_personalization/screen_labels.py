"""Which of ExtraSensory's 51 labels can this experiment actually run on?

Most cannot. The protocol needs, per target participant and per sensor setting, >= 30 positives
and >= 30 negatives in the test window and >= 30 positives in the pool -- and the test window is
the LAST 30 % of that person's labelled rows, so a label that someone reported only early in
their recording contributes nothing even if it is common overall.

Submitting all 51 blind would queue 357 array tasks, most of which exit immediately with "no
eligible targets" after paying the cohort-loading cost. This does one pass over the files,
reading timestamps, the label block and the per-sensor NaN masks (never the feature values), and
writes the eligible-target count for every (label, sensor setting) pair.

    python -m pooled_personalization.screen_labels --out label_screen.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

from .data import (DATA_DIR, MIN_POOL_POS, MIN_TEST_NEG, MIN_TEST_POS, SETTINGS,
                   participant_files, sensor_columns, split_by_time, uuid_of)


def label_columns(columns):
    """The 51 'label:' columns. `label_source` starts with 'label' but is NOT one of them."""
    return [c for c in columns if c.startswith("label:")]


def screen_one(path, labels, sensor_idx, verbose=False):
    """-> list of (label, setting, eligible) for one participant.

    The split is computed per LABEL, because it is defined over that label's non-NaN rows and
    different labels are reported at different times by the same person.
    """
    df = pd.read_csv(path)
    df = df.sort_values("timestamp", kind="stable")
    ts = df["timestamp"].to_numpy(float)
    # one finite-mask per setting, computed once; EF keeps every row by construction
    ok = {}
    for s in SETTINGS:
        cols = sensor_idx[s]
        ok[s] = (np.ones(len(df), bool) if s == "EF"
                 else np.isfinite(df[cols].to_numpy(np.float32)).all(axis=1))
    out = []
    for lab in labels:
        if lab not in df.columns:
            continue
        y = df[lab].to_numpy()
        keep = ~pd.isna(y)
        if keep.sum() < 2:
            continue
        yy = y[keep].astype(int)
        pool, _, test = split_by_time(ts[keep])
        for s in SETTINGS:
            v = ok[s][keep]
            pp = int(((yy == 1) & pool & v).sum())
            tp = int(((yy == 1) & test & v).sum())
            tn = int(((yy == 0) & test & v).sum())
            out.append((lab, s, bool(tp >= MIN_TEST_POS and tn >= MIN_TEST_NEG
                                     and pp >= MIN_POOL_POS)))
    return out


def screen(data_dir=DATA_DIR, out=None, limit=0, verbose=True):
    files = participant_files(data_dir)
    if limit:
        files = files[:limit]
    head = pd.read_csv(files[0], nrows=0)
    labels = label_columns(head.columns)
    sensor_idx = {s: sensor_columns(head.columns, s) for s in SETTINGS}
    if verbose:
        print(f"{len(labels)} label columns, {len(files)} files")
    tally = {}
    for i, f in enumerate(files, 1):
        for lab, s, elig in screen_one(f, labels, sensor_idx):
            tally[(lab, s)] = tally.get((lab, s), 0) + int(elig)
        if verbose:
            print(f"  [{i:2d}/{len(files)}] {uuid_of(f)[:8]}", flush=True)
    rows = [dict(label=lab, setting=s, n_eligible=n) for (lab, s), n in tally.items()]
    t = (pd.DataFrame(rows).pivot(index="label", columns="setting", values="n_eligible")
           .reindex(columns=list(SETTINGS)).fillna(0).astype(int))
    t["max"] = t.max(axis=1)
    t = t.sort_values("max", ascending=False)
    if out:
        t.to_csv(out)
        if verbose:
            print(f"\nwrote {out}")
    return t


def viable(screen_table, min_targets=10, settings=SETTINGS):
    """Labels with at least `min_targets` eligible participants in at least one setting."""
    t = screen_table
    return list(t[t[list(settings)].max(axis=1) >= min_targets].index)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default=DATA_DIR)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "label_screen.csv"))
    ap.add_argument("--limit", type=int, default=0, help="first N files only, for a quick check")
    ap.add_argument("--min_targets", type=int, default=10,
                    help="a label is viable if some setting has this many eligible targets")
    a = ap.parse_args(argv)
    t = screen(a.data_dir, a.out, a.limit)
    print()
    print(t.to_string())
    v = viable(t, a.min_targets)
    print(f"\n{len(v)} labels with >= {a.min_targets} eligible targets in some setting:")
    print(" ".join(v))
    return t


if __name__ == "__main__":
    main()
