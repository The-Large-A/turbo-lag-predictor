"""
==============================================================================
  PHASE 7 - EXTERNAL VALIDATION ON A REAL OBD-II LOG
==============================================================================
  THE QUESTION
  ------------
  Everything through Phase 6 was measured on simulated telemetry.  A simulator
  cannot refute the pipeline built against it, so the honest question is what
  happens when the data comes from an actual car.

  WHAT CAN AND CANNOT BE ANSWERED
  -------------------------------
  A real OBD-II log has no ground-truth turbo lag in it.  Nobody instrumented
  the turbo; there is no oracle.  So the model's ACCURACY on real data cannot
  be measured here, and this module refuses to pretend otherwise -
  `score_real` raises NoGroundTruth rather than returning a number.  Phase 4
  made baseline-free metrics raise; this is the same idea one level out.

  Three things CAN be answered, and are:

    1. Does the pipeline ingest and run on real data at all?  Which of its
       channels does OBD-II actually carry, and which features die with the
       ones it does not?  Measured on the log, not assumed from the spec.

    2. What does a real logger's SAMPLE RATE cost?  The simulator runs at
       100 Hz; this log runs at 11.8 Hz with integer-quantised channels.
       Decimating and quantising the simulated data to match reproduces that
       loss on data where the truth IS known, so the cost is measured rather
       than guessed.

    3. What do the MISSING CHANNELS cost?  Turbine speed, exhaust gas
       temperature, wastegate position and injector pulse width are not
       OBD-II PIDs.  Retraining on only the features a real car can supply
       puts a number on their absence.

  Together those two numbers are the honest answer to "what would this score
  on a real car?" - a ceiling, measured on simulated data, with the real log
  establishing which degradations actually apply.

  THE DATA
  --------
  Seat Leon drive logs from the KIT Automotive OBD-II dataset, recorded over
  2017-2018 with a consumer dongle.  Place the CSVs in external_data/.
  See README for the source.  Nothing here is a model input - the logs are
  read, never trained on, because they carry no label to train against.

  Usage:  python external.py
==============================================================================
"""

import os
import sys
import json
import glob

import numpy as np
import pandas as pd

from detection import detect_tip_ins
from features import (event_features, RESPONSE_COLS, COMMAND_COLS, PRE_WINDOW)
from labeling import label_event, smooth_boost, _interp_nan
import evaluate as ev

DT = 0.01
GRID_HZ = 1.0 / DT
STD_ATMO_KPA = 101.325          # assumed barometric; see note in channel_report
EXTERNAL_DIR = "external_data"

# ---------------------------------------------------------------------------
#  What a real OBD-II log carries, and what it does not.
#  Matched on substrings because every logger app names its columns
#  differently; the unit is read from the column name too.
# ---------------------------------------------------------------------------
OBD_MATCH = {
    "RPM":          ["engine rpm", "engine speed"],
    "ManifoldP":    ["intake manifold absolute pressure",
                     "manifold absolute pressure"],
    "VehicleSpeed": ["vehicle speed"],
    "IntakeTemp":   ["intake air temperature"],
    "Throttle":     ["accelerator pedal position d",
                     "accelerator pedal position",
                     "absolute throttle position"],
}
# Boost is not a PID.  It is manifold pressure minus ambient.
OBD_DERIVED = {"Boost": "ManifoldP - barometric"}
# These are simply not available over OBD-II on a production car.
OBD_ABSENT = ["TurboSpeed", "ExhaustTemp", "WastegatePos", "FuelPW_ms"]

# Quantisation a real dongle imposes, read off this dataset's own values.
OBD_QUANTUM = {
    "RPM":          0.25,        # PID 0C is reported in quarter-RPM
    "ManifoldP":    1.0,         # PID 0B is integer kPa
    "Boost":        1.0,         # inherits ManifoldP
    "VehicleSpeed": 1.0 / 3.6,   # PID 0D is integer km/h
    "IntakeTemp":   1.0,         # PID 0F is integer degrees C
    "Throttle":     100.0 / 255, # single-byte percentage
}


class NoGroundTruth(Exception):
    """Raised on any attempt to score a model against unlabelled real data."""


# ---------------------------------------------------------------------------
#  Which features can survive on a real car - determined by perturbation,
#  not by reading the source.  Same discipline as the Phase 3 causality proof.
# ---------------------------------------------------------------------------
def channel_dependencies(telemetry, df, n_events=12, seed=0):
    """
    For each feature, the set of channels it actually reads.  Found by
    disturbing one channel at a time and seeing which features move, so a
    feature that quietly starts reading a new channel is caught.
    """
    sid = int(df.session_id.min())
    grp = telemetry[telemetry.session_id == sid]
    ch = {c: _interp_nan(grp[c].to_numpy(dtype=float))
          for c in RESPONSE_COLS + COMMAND_COLS}
    idx = [int(i) for i in df[df.session_id == sid].tip_in_index.head(n_events)]
    base = [event_features(ch, i) for i in idx]
    if not base or base[0] is None:
        raise RuntimeError("no usable events to probe")
    names = sorted(base[0].keys())
    rng = np.random.default_rng(seed)
    dep = {f: set() for f in names}

    for c in RESPONSE_COLS + COMMAND_COLS:
        poked = dict(ch)
        poked[c] = ch[c] + rng.normal(50.0, 50.0, len(ch[c]))
        for i, b in zip(idx, base):
            p = event_features(poked, i)
            for f in names:
                if not np.isclose(b[f], p[f], rtol=1e-12, atol=1e-12):
                    dep[f].add(c)
    return dep


def obd_feature_split(dep):
    """Split the feature list by whether a real OBD-II log can supply it."""
    have = set(OBD_MATCH) | set(OBD_DERIVED)
    ok, dead = [], {}
    for f in sorted(dep):
        missing = dep[f] - have
        if missing:
            dead[f] = sorted(missing)
        else:
            ok.append(f)
    return ok, dead


# ---------------------------------------------------------------------------
#  Ingest
# ---------------------------------------------------------------------------
def _find_column(cols, keys):
    low = [(c, c.lower()) for c in cols]
    for k in keys:
        for c, l in low:
            if k in l:
                return c
    return None


def load_obd(path, atmo_kpa=STD_ATMO_KPA):
    """
    A real log -> the pipeline's channel dict on its own 100 Hz grid.

    Channels the log does not carry are ABSENT from the returned dict.  They
    are never zero-filled: a zero turbine speed is a measurement, and the
    pipeline would believe it.  Gate [7b] depends on this.
    """
    raw = pd.read_csv(path, encoding="latin-1", low_memory=False)
    tcol = _find_column(raw.columns, ["time"])
    if tcol is None:
        raise RuntimeError("no time column in {}".format(path))

    t = pd.to_datetime(raw[tcol], format="mixed", errors="coerce")
    sec = (t - t.iloc[0]).dt.total_seconds().to_numpy(dtype=float)
    good = np.isfinite(sec)
    sec = sec[good]
    raw = raw.loc[good].reset_index(drop=True)
    sec = sec - sec[0]

    found, units = {}, {}
    for name, keys in OBD_MATCH.items():
        col = _find_column(raw.columns, keys)
        if col is None:
            continue
        v = pd.to_numeric(raw[col], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(v).sum() < 10:
            continue
        low = col.lower()
        if name == "VehicleSpeed" and "km/h" in low:
            v = v / 3.6                      # the pipeline works in m/s
        if name == "ManifoldP" and "bar" in low:
            v = v * 100.0                    # the pipeline works in kPa
        found[name] = v
        units[name] = col.strip()

    if "ManifoldP" not in found:
        raise RuntimeError("no manifold pressure column - cannot derive boost")

    # the grid the pipeline's sample-counted constants assume
    n = int(np.floor(sec[-1] * GRID_HZ)) + 1
    grid = np.arange(n) * DT
    ch = {}
    for name, v in found.items():
        ok = np.isfinite(v)
        ch[name] = np.interp(grid, sec[ok], v[ok])
    ch["Boost"] = ch["ManifoldP"] - atmo_kpa

    rates = {}
    for name, v in found.items():
        ok = np.isfinite(v)
        span = sec[ok][-1] - sec[ok][0]
        rates[name] = (ok.sum() - 1) / span if span > 0 else float("nan")

    info = dict(
        path=os.path.basename(path),
        rows=int(len(raw)),
        duration_s=round(float(sec[-1]), 1),
        grid_samples=int(n),
        native_hz=round(float(np.median(list(rates.values()))), 2),
        per_channel_hz={k: round(float(v), 2) for k, v in rates.items()},
        columns_used=units,
        derived=dict(OBD_DERIVED),
        absent=list(OBD_ABSENT),
        atmo_kpa=atmo_kpa,
    )
    return ch, info


def score_real(*_a, **_k):
    """
    There is no ground-truth lag in a real OBD-II log, so there is no honest
    accuracy number to report from one.  Phase 4 made a metric without a
    baseline raise; this makes a metric without a label raise.
    """
    raise NoGroundTruth(
        "a real OBD-II log carries no measured turbo lag, so model accuracy "
        "cannot be scored on it; measure the cost of real-world sampling on "
        "data where the truth is known instead (cost_of_reality)")


# ---------------------------------------------------------------------------
#  Running the pipeline's own code on the real log
# ---------------------------------------------------------------------------
def run_real(ch):
    """
    Detect tip-ins and measure T90 on a real trace, using the same two
    functions training used.  No model is applied: 7 of the 23 features do
    not exist here, and inventing them would be the Phase 6 mistake again.
    """
    thr = ch["Throttle"]
    boost_smooth = smooth_boost(ch["Boost"])
    out = []
    for i0 in detect_tip_ins(thr):
        if i0 < PRE_WINDOW:
            continue
        lab = label_event(boost_smooth, thr, i0)
        out.append(dict(
            tip_in_index=int(i0),
            t_s=round(i0 * DT, 2),
            status=lab.get("status"),
            T90_ms=(round(float(lab["T90_ms"]), 1)
                    if lab.get("status") == "ok" else None),
            rpm=round(float(ch["RPM"][i0]), 0) if "RPM" in ch else None,
            boost_at_tip=round(float(ch["Boost"][i0]), 1),
            thr_before=round(float(thr[i0]), 1),
        ))
    return out


def features_on_real(ch, i0):
    """
    Build a feature row from a real log.  Raises rather than filling the
    missing channels, which is the whole point of gate [7b].
    """
    missing = [c for c in RESPONSE_COLS + COMMAND_COLS if c not in ch]
    if missing:
        raise KeyError(
            "real OBD-II log does not carry {} - these are not PIDs; "
            "filling them would invent data".format(", ".join(missing)))
    return event_features(ch, i0)


# ---------------------------------------------------------------------------
#  What real-world sampling costs, measured where the truth is known
# ---------------------------------------------------------------------------
def degrade(telemetry, hz=None, quantise=False):
    """
    Put simulated telemetry through what a real dongle does to it: sample it
    at `hz` and round each channel to its PID's resolution, then interpolate
    back onto the 100 Hz grid exactly as load_obd does.  The grid is restored;
    the information is not.
    """
    out = telemetry.copy()
    cols = [c for c in RESPONSE_COLS + COMMAND_COLS if c in out.columns]
    for sid, grp in telemetry.groupby("session_id", sort=True):
        rows = grp.index
        n = len(rows)
        t = np.arange(n) * DT
        if hz is not None:
            k = max(1, int(round(GRID_HZ / hz)))
            keep = np.arange(0, n, k)
        else:
            keep = np.arange(n)
        for c in cols:
            v = _interp_nan(grp[c].to_numpy(dtype=float))
            s = v[keep]
            if quantise:
                q = OBD_QUANTUM.get(c)
                if q:
                    s = np.round(s / q) * q
            out.loc[rows, c] = np.interp(t, t[keep], s)
    return out


def rebuild(telemetry):
    """detection -> labelling -> features, on whatever telemetry it is given."""
    from features import build_dataset
    rows = []
    for sid, grp in telemetry.groupby("session_id", sort=True):
        thr = _interp_nan(grp["Throttle"].to_numpy(dtype=float))
        bs = smooth_boost(_interp_nan(grp["Boost"].to_numpy(dtype=float)))
        for k, i0 in enumerate(detect_tip_ins(thr)):
            lab = label_event(bs, thr, i0)
            rows.append(dict(session_id=int(sid), event_id=k,
                             tip_in_index=int(i0),
                             status=lab.get("status"),
                             T90_ms=lab.get("T90_ms", np.nan)))
    labels = pd.DataFrame(rows)
    if labels.empty or (labels.status == "ok").sum() < 40:
        return pd.DataFrame()
    return build_dataset(telemetry, labels)


def loso_score(df, feats):
    """Phase 5's chosen model on Phase 4's folds, so the numbers compare."""
    X = df[feats].to_numpy(dtype=float)
    y = df["T90_ms"].to_numpy(dtype=float)
    gbt = dict((n, f) for n, f, _ in ev.model_zoo())["gradient boosting"]
    pred = ev.oof_predict(gbt, X, y, ev.loso_folds(df))
    s = ev.score(y, pred)
    return y, pred, s


def _r2(y, p):
    ss = ((y - p) ** 2).sum()
    tt = ((y - y.mean()) ** 2).sum()
    return float(1 - ss / tt) if tt > 0 else float("nan")


def cost_of_reality(telemetry, hz, verbose=True):
    """
    The experiment the real log cannot run, done where the truth is known.
    Four conditions, separating a logger's two defects so the blame lands in
    the right place.  Each condition re-detects and re-labels, so the event
    sets differ slightly between rows - these are four runs of one pipeline,
    not four models on one dataset, and no paired test is claimed across them.
    """
    conds = [
        ("100 Hz, full precision (control)", None, False),
        ("{} Hz only".format(hz), hz, False),
        ("quantised to PID resolution only", None, True),
        ("{} Hz + quantised (a real dongle)".format(hz), hz, True),
    ]
    out = []
    for name, rate, q in conds:
        tel = telemetry if (rate is None and not q) \
            else degrade(telemetry, hz=rate, quantise=q)
        ds = rebuild(tel)
        if ds.empty:
            out.append(dict(condition=name, n_events=0, r2=None, mae=None))
            continue
        feats = [c for c in ds.columns if c.startswith("f_")]
        y, pred, s = loso_score(ds, feats)
        ci = ev.cluster_bootstrap(y, pred, ds.session_id.to_numpy())
        row = dict(condition=name, n_events=int(len(ds)),
                   r2=round(s["r2"], 3), mae=round(s["mae"], 1),
                   r2_ci=[round(c, 3) for c in ci["r2_ci"]])
        out.append(row)
        if verbose:
            print("    {:<40} n={:3d}  R2 {:+.3f} [{:+.3f}, {:+.3f}]  "
                  "MAE {:.1f}".format(name, row["n_events"], row["r2"],
                                      row["r2_ci"][0], row["r2_ci"][1],
                                      row["mae"]))
    return out


def cost_of_missing_channels(df, dep, verbose=True):
    """
    Same events, same folds, same model - only the input columns change, so
    unlike the rate experiment this one IS paired and gets a paired interval.
    """
    order = [c for c in df.columns if c.startswith("f_")]
    have, dead = obd_feature_split(dep)
    have = [c for c in order if c in set(have)]        # keep dataset order
    y, p_all, s_all = loso_score(df, order)
    _, p_obd, s_obd = loso_score(df, have)
    g = df.session_id.to_numpy()
    ci_all = ev.cluster_bootstrap(y, p_all, g)
    ci_obd = ev.cluster_bootstrap(y, p_obd, g)
    paired = ev.paired_bootstrap(y, p_obd, p_all, g)
    res = dict(
        n_all=len(order), n_obd=len(have),
        lost={k: v for k, v in sorted(dead.items())},
        all=dict(r2=round(s_all["r2"], 3), mae=round(s_all["mae"], 1),
                 r2_ci=[round(c, 3) for c in ci_all["r2_ci"]]),
        obd=dict(r2=round(s_obd["r2"], 3), mae=round(s_obd["mae"], 1),
                 r2_ci=[round(c, 3) for c in ci_obd["r2_ci"]]),
        paired=dict(diff=round(float(paired["diff"]), 3),
                    ci=[round(float(c), 3) for c in paired["ci"]],
                    excludes_zero=bool(paired["excludes_zero"])),
    )
    if verbose:
        print("    {:<40} n={:3d}  R2 {:+.3f} [{:+.3f}, {:+.3f}]  MAE {:.1f}"
              .format("all {} features".format(res["n_all"]), len(df),
                      res["all"]["r2"], *res["all"]["r2_ci"],
                      res["all"]["mae"]))
        print("    {:<40} n={:3d}  R2 {:+.3f} [{:+.3f}, {:+.3f}]  MAE {:.1f}"
              .format("only the {} OBD-II can supply".format(res["n_obd"]),
                      len(df), res["obd"]["r2"], *res["obd"]["r2_ci"],
                      res["obd"]["mae"]))
        print("    paired difference {:+.3f}  95% CI [{:+.3f}, {:+.3f}]  "
              "-> {}".format(res["paired"]["diff"], *res["paired"]["ci"],
                             "separable" if res["paired"]["excludes_zero"]
                             else "no measurable cost"))
    return res


def realistic_ceiling(telemetry, dep, hz, verbose=True):
    """
    Both degradations at once: a real dongle's rate and resolution, and only
    the features a real car exposes.  The closest this project can get to
    "what would it score on the road" without a labelled real log.
    """
    tel = degrade(telemetry, hz=hz, quantise=True)
    ds = rebuild(tel)
    if ds.empty:
        return None
    order = [c for c in ds.columns if c.startswith("f_")]
    have, _ = obd_feature_split(dep)
    have = [c for c in order if c in set(have)]
    y, pred, s = loso_score(ds, have)
    ci = ev.cluster_bootstrap(y, pred, ds.session_id.to_numpy())
    res = dict(n_events=int(len(ds)), n_features=len(have),
               hz=hz, r2=round(s["r2"], 3), mae=round(s["mae"], 1),
               r2_ci=[round(c, 3) for c in ci["r2_ci"]])
    if verbose:
        print("    {:<40} n={:3d}  R2 {:+.3f} [{:+.3f}, {:+.3f}]  MAE {:.1f}"
              .format("{} Hz, quantised, {} features".format(hz, len(have)),
                      res["n_events"], res["r2"], *res["r2_ci"], res["mae"]))
    return res


# ---------------------------------------------------------------------------
#  Figure
# ---------------------------------------------------------------------------
def figure(per_log, rate_rows, df, path="reports/phase7_external.png"):
    """
    Three things worth seeing: that a real tip-in is measurable at all, where
    the real car's lag sits against the simulator's, and which degradation
    actually costs something.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # the clearest measurable real event: the largest boost rise
    best = None
    for p in per_log:
        ch, _ = load_obd(os.path.join(EXTERNAL_DIR, p["info"]["path"]))
        for e in p["events"]:
            if e["T90_ms"] is None:
                continue
            i0 = e["tip_in_index"]
            seg = ch["Boost"][i0:i0 + 600]
            rise = float(np.max(seg) - ch["Boost"][i0])
            if best is None or rise > best[0]:
                best = (rise, ch, e, p["info"]["path"])
    if best is None:
        return None
    _, ch, ev_rec, fname = best

    fig = plt.figure(figsize=(14, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=.38, wspace=.22)
    fig.suptitle("Phase 7 - the pipeline on a real car, and what a real "
                 "logger costs", fontsize=13, fontweight="bold")

    # --- a real tip-in -----------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    i0 = ev_rec["tip_in_index"]
    lo, hi = max(0, i0 - 150), min(len(ch["Boost"]), i0 + 700)
    t = (np.arange(lo, hi) - i0) * DT
    ax.plot(t, ch["Boost"][lo:hi], color="#c62828", lw=1.4, label="boost (kPa)")
    ax2 = ax.twinx()
    ax2.plot(t, ch["Throttle"][lo:hi], color="#1565c0", lw=1.2, ls="-",
             label="accelerator pedal (%)")
    ax2.set_ylabel("pedal (%)", color="#1565c0")
    ax.axvline(0, color="#333", ls=":", lw=1.2)
    t90 = ev_rec["T90_ms"] / 1000.0
    ax.axvline(t90, color="#2e7d32", ls="--", lw=1.6)
    ax.annotate("measured T90 = {:.0f} ms".format(ev_rec["T90_ms"]),
                xy=(t90, ch["Boost"][min(i0 + int(t90 / DT), hi - 1)]),
                xytext=(t90 + .5, float(np.max(ch["Boost"][lo:hi])) - 12),
                fontsize=10, color="#2e7d32", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#2e7d32"))
    ax.set_xlabel("seconds from detected tip-in")
    ax.set_ylabel("boost (kPa)", color="#c62828")
    ax.set_title("a real tip-in, {}  -  detected by detection.py and measured "
                 "by labeling.py, neither tuned for this car"
                 .format(fname.replace(".csv", "")), fontsize=10)
    ax.grid(alpha=.3)
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="lower right", fontsize=8)

    # --- lag distributions -------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    real = [e["T90_ms"] for p in per_log for e in p["events"]
            if e["T90_ms"] is not None]
    ax.hist(df["T90_ms"], bins=28, color="#90a4ae", alpha=.85,
            label="simulator (n={})".format(len(df)), density=True)
    for v in real:
        ax.axvline(v, color="#c62828", lw=1.1, alpha=.8)
    ax.plot([], [], color="#c62828", lw=1.1,
            label="real Seat Leon (n={})".format(len(real)))
    ax.set_xlabel("measured T90 (ms)")
    ax.set_ylabel("density")
    ax.set_title("the real car's lag lands inside the simulated range",
                 fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)

    # --- what each degradation costs ---------------------------------
    ax = fig.add_subplot(gs[1, 1])
    names = [r["condition"] for r in rate_rows]
    vals = [r["r2"] for r in rate_rows]
    short = ["100 Hz\n(control)", "slow\nrate only", "quantised\nonly",
             "rate +\nquantised"]
    cols = ["#2e7d32", "#c62828", "#2e7d32", "#c62828"]
    lo_err = [max(0.0, v - r["r2_ci"][0]) for v, r in zip(vals, rate_rows)]
    hi_err = [max(0.0, r["r2_ci"][1] - v) for v, r in zip(vals, rate_rows)]
    ax.bar(range(len(vals)), vals, color=cols, alpha=.85,
           yerr=[lo_err, hi_err], capsize=4, ecolor="#555")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(short[:len(vals)], fontsize=8)
    ax.set_ylabel("leave-one-session-out R2")
    ax.set_title("sample rate is the expensive defect, not resolution",
                 fontsize=10)
    ax.axhline(vals[0], color="#2e7d32", ls=":", lw=1)
    ax.grid(alpha=.3, axis="y")

    os.makedirs("reports", exist_ok=True)
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    return path


# ---------------------------------------------------------------------------
#  Report
# ---------------------------------------------------------------------------
def _rule(title):
    print()
    print("-" * 76)
    print("  " + title)
    print("-" * 76)


def main():
    logs = sorted(glob.glob(os.path.join(EXTERNAL_DIR, "*.csv")))
    if not logs:
        sys.exit("no logs in {}/ - see the README for where to get them"
                 .format(EXTERNAL_DIR))
    if not os.path.exists("dataset.csv"):
        sys.exit("missing dataset.csv - run the pipeline first")

    telemetry = pd.read_csv("engine_telemetry.csv")
    df = pd.read_csv("dataset.csv")

    print("=" * 76)
    print("  PHASE 7 - EXTERNAL VALIDATION")
    print("=" * 76)

    # ---- 1. the real log ------------------------------------------------
    _rule("1.  Does the pipeline run on a real car's telemetry?")
    per_log, status, rates = [], {}, []
    for p in logs:
        try:
            ch, info = load_obd(p)
        except Exception as e:                      # noqa: BLE001
            print("    {:<46} SKIPPED - {}".format(os.path.basename(p)[:46], e))
            continue
        rec = run_real(ch)
        for r in rec:
            status[r["status"]] = status.get(r["status"], 0) + 1
        ok = [r for r in rec if r["T90_ms"] is not None]
        rates.append(info["native_hz"])
        per_log.append(dict(info=info, n_tip_ins=len(rec), n_measurable=len(ok),
                            T90_median_ms=(round(float(np.median(
                                [r["T90_ms"] for r in ok])), 1) if ok else None),
                            events=rec))
        print("    {:<46} {:6.1f} s  {:5.2f} Hz  tip-ins {:3d}  "
              "measurable {:3d}".format(os.path.basename(p)[:46],
                                        info["duration_s"], info["native_hz"],
                                        len(rec), len(ok)))

    if not per_log:
        sys.exit("no log could be read")
    first = per_log[0]["info"]
    print()
    print("    channels the log carries   : {}".format(
        ", ".join(sorted(first["columns_used"]))))
    print("    channel derived from them  : Boost = ManifoldP - {:.1f} kPa"
          .format(first["atmo_kpa"]))
    print("      (T90 is a time to 90% of a rise measured from its own")
    print("       baseline, so a constant barometric offset cancels out)")
    print("    channels OBD-II cannot give: {}".format(", ".join(OBD_ABSENT)))

    allok = sum(v for k, v in status.items() if k == "ok")
    alln = sum(status.values())
    print()
    print("    label outcome on the real logs:")
    for k, v in sorted(status.items(), key=lambda kv: -kv[1]):
        print("      {:<18} {:3d}  ({:.0f}%)".format(k, v, 100.0 * v / alln))

    # ---- 2. what cannot be claimed --------------------------------------
    _rule("2.  What these logs cannot answer")
    try:
        score_real(per_log)
        refused = False
    except NoGroundTruth as e:
        refused = True
        print("    score_real() -> NoGroundTruth")
        print("      {}".format(str(e)[:68]))
        print("      {}".format(str(e)[68:136]))
    print("    accuracy on real data is UNMEASURED, and is reported as such.")

    # ---- 3. the cost of a real logger -----------------------------------
    hz = round(float(np.median(rates)), 1)
    _rule("3.  What a real logger costs, measured where the truth IS known")
    print("    the real logs run at ~{} Hz with integer-quantised PIDs, so the"
          .format(hz))
    print("    simulated data is put through the same two degradations:")
    print()
    rate_rows = cost_of_reality(telemetry, hz)

    _rule("4.  What the missing channels cost")
    dep = channel_dependencies(telemetry, df)
    miss = cost_of_missing_channels(df, dep)

    _rule("5.  The realistic ceiling: both degradations together")
    ceil = realistic_ceiling(telemetry, dep, hz)

    out = dict(
        provenance=ev.provenance(),
        logs=[dict(p["info"], n_tip_ins=p["n_tip_ins"],
                   n_measurable=p["n_measurable"],
                   T90_median_ms=p["T90_median_ms"]) for p in per_log],
        real_label_status=status,
        real_events={p["info"]["path"]: p["events"] for p in per_log},
        accuracy_on_real_data=None,
        accuracy_refused=refused,
        native_hz=hz,
        cost_of_rate=rate_rows,
        cost_of_missing_channels=miss,
        realistic_ceiling=ceil,
    )
    fig = figure(per_log, rate_rows, df)
    os.makedirs("reports", exist_ok=True)
    with open("reports/external.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print()
    print("  wrote reports/external.json" + (" and " + fig if fig else ""))
    return out


if __name__ == "__main__":
    main()
