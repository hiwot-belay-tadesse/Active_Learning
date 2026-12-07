"""One panel per DOMINO participant: an inertial signal over the session, with the labels.

    python plots/domino_person_grid.py
    python plots/domino_person_grid.py --signal smartphone_acc --bin 5
    python plots/domino_person_grid.py --signal smartwatch_gyr --out figures/domino_gyr.png

DOMINO CARRIES NO HEART RATE. The watch was an LG G-watch R and only its accelerometer,
gyroscope and magnetometer were logged -- there is no PPG channel, so no HR, HRV or any other
physiological signal exists in the release. What this plots instead is the vector magnitude
|(x, y, z)| of one of the six inertial streams, which is the signal that actually separates
DOMINO's activities and the closest analogue of the ExtraSensory `watch_acceleration` features
the rest of this repo models.

WHAT A PANEL SHOWS
    The line is the magnitude averaged into `--bin`-second means (raw data is ~100 Hz, so a
    whole session is ~500k samples per stream and plotting it unaveraged renders a solid band).
    The dotted line is 9.81 m/s^2: a still accelerometer reads gravity alone, so the line sits
    on it when the person is not moving and departs from it when they are. For a gyroscope or
    magnetometer stream that reference is meaningless and is not drawn.

    The ribbon under each line is the ground truth from activity_labels.csv, which is EPISODES
    (ts_start, ts_end, label) rather than per-sample labels. Gaps in the ribbon are time no
    episode covers.

THE X AXIS IS RECORDED TIME, NOT WALL-CLOCK TIME
    7 of the 25 users were logged across several sittings days apart: user-1's accelerometer
    spans 21 days and holds 72 minutes of labelled activity. Plotted against wall-clock time
    those panels are a single spike with nothing readable in it, so any gap longer than
    ``--gap`` seconds is collapsed and the axis counts only recorded minutes. A dashed vertical
    rule marks each collapsed gap, and the panel title gives the number of sittings -- the one
    thing the compression would otherwise hide.

THE LABEL GROUPING
    DOMINO has 14 activities plus TRANSITION. Fourteen categorical colours cannot be told
    apart, so the ribbon groups them into the eight families below and TRANSITION is drawn in
    neutral grey -- it marks the gaps between activities, not an activity. The grouping is for
    this overview only; nothing downstream should read it as a label set. SITTING, STANDING and
    LYING in particular are three distinct activities sharing one colour here.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
from matplotlib.lines import Line2D                                      # noqa: E402
from matplotlib.patches import Patch                                     # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_DIR = os.environ.get("DOMINO_DATA_DIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..", "Banaware_AL-2", "DATA", "DOMINO")

SIGNALS = ("smartwatch_acc", "smartwatch_gyr", "smartwatch_mag",
           "smartphone_acc", "smartphone_gyr", "smartphone_mag")

# Eight families, validated for colour-vision deficiency with the repo's own plots.palette._lab
# plus a Vienot dichromat simulation: smallest pairwise CIELAB distance 33.0 normal vision,
# 8.7 protanopia, 9.6 deuteranopia -- all above the dE >= 8 floor, L* held to 38-66.
GROUPS = {
    "SITTING": "stationary", "STANDING": "stationary", "LYING": "stationary",
    "WALKING": "walking",
    "STAIRS_UP": "stairs", "STAIRS_DOWN": "stairs",
    "ELEVATOR_UP": "elevator", "ELEVATOR_DOWN": "elevator",
    "MOVING_BY_CAR": "transport", "SITTING_ON_TRANSPORT": "transport",
    "STANDING_ON_TRANSPORT": "transport",
    "RUNNING": "running",
    "CYCLING": "cycling",
    "BRUSHING_TEETH": "brushing teeth",
}
COLORS = {"stationary": "#4363d8", "walking": "#3cb44b", "stairs": "#f58231",
          "elevator": "#911eb4", "transport": "#9a6324", "running": "#e6194b",
          "cycling": "#0f9ba8", "brushing teeth": "#808000"}
ORDER = ["stationary", "walking", "stairs", "elevator", "transport", "running",
         "cycling", "brushing teeth"]
TRANSITION = "#c2c2c2"
INK, MUTED, LINE = "#1a1a1a", "#6b6b6b", "#2b2b2b"
G = 9.80665


def users(root):
    """-> the user ids present on disk, numerically sorted (user-2 before user-10)."""
    found = [d for d in os.listdir(root) if d.startswith("user-")]
    return sorted((int(d.split("-")[1]) for d in found))


def read_signal(root, uid, signal, bin_s):
    """-> (minutes since session start, mean magnitude in that bin, t0 in ms).

    Binned rather than decimated: a decimated 100 Hz stream would alias a 2 Hz walking cadence
    into whatever the sampling step happens to beat against, while the mean of |(x, y, z)| over
    a bin is a genuine summary of the movement in it.
    """
    f = os.path.join(root, f"user-{uid}", f"{signal}.csv")
    df = pd.read_csv(f, usecols=["ts", "x", "y", "z"],
                     dtype={"ts": np.int64, "x": np.float32, "y": np.float32, "z": np.float32})
    mag = np.sqrt(df.x.to_numpy() ** 2 + df.y.to_numpy() ** 2 + df.z.to_numpy() ** 2)
    ts = df.ts.to_numpy()
    t0 = int(ts[0])
    b = (ts - t0) // int(bin_s * 1000)
    s = pd.Series(mag).groupby(b).mean()
    return s.index.to_numpy() * bin_s / 60.0, s.to_numpy(), t0


def read_labels(root, uid, t0):
    """-> DataFrame(start_min, dur_min, label, group) for one user, relative to t0."""
    f = os.path.join(root, f"user-{uid}", "activity_labels.csv")
    L = pd.read_csv(f)
    L["start_min"] = (L.ts_start - t0) / 60000.0
    L["dur_min"] = (L.ts_end - L.ts_start) / 60000.0
    L["group"] = L.label.map(GROUPS)              # NaN for TRANSITION, drawn in grey
    return L


def collect(root, ids, signal, bin_s, cache=None):
    """-> {uid: (minutes, magnitude, labels)}, reading the cache when it is already written."""
    if cache and os.path.exists(cache):
        C = pd.read_csv(cache)
        print(f"read {cache} ({len(C)} binned samples)")
        out = {}
        for uid, g in C.groupby("user"):
            out[int(uid)] = (g.minute.to_numpy(), g.mag.to_numpy(),
                             read_labels(root, int(uid), int(g.t0.iloc[0])))
        return out
    out, frames = {}, []
    for n, uid in enumerate(ids, 1):
        minute, mag, t0 = read_signal(root, uid, signal, bin_s)
        out[uid] = (minute, mag, read_labels(root, uid, t0))
        frames.append(pd.DataFrame(dict(user=uid, t0=t0, minute=minute, mag=mag)))
        print(f"  [{n}/{len(ids)}] user-{uid}: {len(mag)} bins, "
              f"{minute[-1]:.0f} min", flush=True)
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        pd.concat(frames, ignore_index=True).to_csv(cache, index=False)
        print("cached", cache)
    return out


def compress(minute, gap_s):
    """-> (recorded-minute axis, boundary positions) with every gap > gap_s collapsed.

    The map is piecewise linear and monotone, so label episodes are placed on the same axis by
    interpolating their raw minute through it -- the ribbon cannot drift away from the line it
    annotates.
    """
    g = gap_s / 60.0
    step = np.diff(minute, prepend=minute[0])
    big = step > g
    step[big] = 0.0
    x = np.cumsum(step)
    return x, x[big]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=DATA_DIR, help="the DOMINO folder (or $DOMINO_DATA_DIR)")
    ap.add_argument("--signal", default="smartwatch_acc", choices=SIGNALS,
                    help="which inertial stream's magnitude to draw (default smartwatch_acc)")
    ap.add_argument("--bin", type=float, default=1.0, dest="bin_s",
                    help="seconds averaged into one plotted point (default 1)")
    ap.add_argument("--cols", type=int, default=5, help="panels per row")
    ap.add_argument("--gap", type=float, default=60.0,
                    help="seconds of silence that count as a break between sittings and are "
                         "collapsed out of the x axis (default 60; 0 keeps wall-clock time)")
    ap.add_argument("--hi", type=float, default=99.5,
                    help="percentile that sets the shared upper y limit, so one jolt does not "
                         "flatten every panel (default 99.5)")
    ap.add_argument("--lo", type=float, default=0.5,
                    help="percentile that sets the shared LOWER y limit. A worn accelerometer "
                         "never reads near zero -- it reads gravity -- so anchoring the axis "
                         "at 0 spends two thirds of every panel on empty space (default 0.5)")
    ap.add_argument("--cache", default=None,
                    help="CSV of the binned series; written if absent, read if present "
                         "(default results/domino/analysis/<signal>_<bin>s.csv)")
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    root = os.path.abspath(a.root)
    if not os.path.isdir(root):
        raise SystemExit(f"no DOMINO folder at {root} -- pass --root or set DOMINO_DATA_DIR")
    ids = users(root)
    cache = None if a.no_cache else (
        a.cache or f"results/domino/analysis/{a.signal}_{a.bin_s:g}s.csv")
    D = collect(root, ids, a.signal, a.bin_s, cache)

    unit = "m/s$^2$" if a.signal.endswith("_acc") else (
        "rad/s" if a.signal.endswith("_gyr") else "$\\mu$T")
    allmag = np.concatenate([v[1] for v in D.values()])
    top, bot = float(np.percentile(allmag, a.hi)), float(np.percentile(allmag, a.lo))
    span = max(top - bot, 1e-9)
    lo, hi = bot - 0.04 * span, top + 0.04 * span
    ribbon = (lo - 0.115 * span, 0.075 * span)                # (y0, height) under the line

    rows = int(np.ceil(len(ids) / a.cols))
    fig, axes = plt.subplots(rows, a.cols, figsize=(3.4 * a.cols, 2.05 * rows),
                             sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, uid in zip(axes, ids):
        minute, mag, L = D[uid]
        if a.gap > 0:
            x, bounds = compress(minute, a.gap)
        else:
            x, bounds = minute, np.array([])
        ax.plot(x, mag, lw=0.55, color=LINE, zorder=3)
        if a.signal.endswith("_acc"):
            ax.axhline(G, lw=0.8, ls=":", color="#b5503f", zorder=2)
        # the episodes ride the same monotone map as the line, so the two cannot disagree
        s = np.interp(L.start_min.to_numpy(), minute, x)
        e = np.interp((L.start_min + L.dur_min).to_numpy(), minute, x)
        for (_, r), s0, e0 in zip(L.iterrows(), s, e):
            c = TRANSITION if pd.isna(r.group) else COLORS[r.group]
            ax.broken_barh([(s0, max(e0 - s0, 0.02))], ribbon, facecolors=c, lw=0, zorder=4)
        for b in bounds:
            ax.axvline(b, lw=0.6, ls=(0, (2, 2)), color="#9a9a9a", zorder=1)
        n_act = int(L.group.notna().sum())
        sit = f", {len(bounds) + 1} sittings" if len(bounds) else ""
        ax.set_title(f"user-{uid}   {x[-1]:.0f} min, {n_act} episodes{sit}",
                     fontsize=8, color=INK, pad=3)
        ax.set_ylim(ribbon[0] - 0.03 * span, hi)
        ax.set_xlim(0, x[-1])
        ax.tick_params(labelsize=7, colors=MUTED, length=2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.93", lw=0.6)
    for ax in axes[len(ids):]:
        ax.set_visible(False)
    for i, ax in enumerate(axes[:len(ids)]):
        if i % a.cols == 0:
            ax.set_ylabel(unit, fontsize=8, color=MUTED)
        if i >= len(ids) - a.cols:
            ax.set_xlabel("recorded minutes", fontsize=8, color=MUTED)

    handles = [Patch(facecolor=COLORS[g], label=g) for g in ORDER]
    handles.append(Patch(facecolor=TRANSITION, label="transition"))
    handles.append(Line2D([], [], color=LINE, lw=1.1,
                          label=f"|(x,y,z)|, {a.bin_s:g}-s mean"))
    if a.signal.endswith("_acc"):
        handles.append(Line2D([], [], color="#b5503f", lw=1.0, ls=":", label="gravity, 9.81"))
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.004))
    fig.suptitle(f"DOMINO: {a.signal.replace('_', ' ')} magnitude per participant "
                 f"({len(ids)} users; DOMINO has no heart-rate channel)",
                 fontsize=11.5, color=INK, y=0.999)
    fig.tight_layout(rect=(0, 0.035, 1, 0.985))

    out = a.out or f"figures/domino_person_grid_{a.signal}.png"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out)
    print(f"{len(ids)} users, {len(allmag)} binned samples, "
          f"median recorded {np.median([compress(v[0], a.gap)[0][-1] for v in D.values()]):.0f} min")


if __name__ == "__main__":
    main()
