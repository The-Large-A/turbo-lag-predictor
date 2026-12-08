"""
==============================================================================
  PHASE 3 - ONE ROW PER EVENT, STRICTLY CAUSAL FEATURES
==============================================================================
  Turns telemetry + detected tip-ins into the modelling table: one row per
  event, ~20 physically-chosen features, target T90_ms.  No zero class - the
  question "did an event occur" belongs to detection.py, not to the regressor.

  WHAT WAS WRONG BEFORE
  ---------------------
  v1 built its feature window and its label window over the same 50 samples.
  The boost rise that *defined* the label was visible inside the model's own
  input in 73.6% of non-zero windows, so the model could read the answer off
  its features.  Making the window strictly causal dropped R2 from 0.414 to
  0.082 - about 80% of v1's headline number was that overlap.  v2 fixed the
  window but inherited a target that was 58.8% exact zeros, which turned a
  regression score into a mostly-unmeasured classification score.

  THE FEATURE CONTRACT
  --------------------
  Causality here is not "no sample after i0".  It is about *which channel*:

    RESPONSE channels - Boost, ManifoldP, TurboSpeed, RPM, ExhaustTemp,
    IntakeTemp, WastegatePos, FuelPW_ms - may only be read at or before i0.
    These carry the turbo's answer, and T90 is measured from exactly that
    answer.  Reading them past i0 is reading the label.

    COMMAND channel - Throttle - may be read to i0 + CMD_HORIZON (300 ms).
    This is the driver's demand, not the engine's response.  It is causally
    upstream of the lag, and in deployment the detector cannot even announce
    the event until it has seen this much of it.  Excluding it would not make
    the model more honest, only less informed: how hard the pedal went down is
    half the physics.

  CMD_HORIZON is deliberately equal to the detector's own trigger window.
  Letting the throttle channel run further would start to encode when the
  driver lifted off, which is the bound labeling.py uses to find the plateau -
  a back door to the label through a channel that looks innocent.

  Every feature is prefixed f_ so model code can select the matrix by prefix
  and cannot pick up the target or an oracle column by accident.

  Usage:  python features.py            ->  dataset.csv
==============================================================================
"""

import sys
import os
import numpy as np
import pandas as pd

from labeling import _interp_nan

PRE_WINDOW  = 200    # samples (2 s) of history before the tip-in
SHORT       = 100    # samples (1 s) for the "recent" statistics
CMD_HORIZON = 30     # samples (300 ms) the Throttle channel may look ahead
LOW_THROTTLE = 20.0  # percent, below which the turbo is spooling down

RESPONSE_COLS = ["RPM", "Boost", "ManifoldP", "TurboSpeed", "VehicleSpeed",
                 "IntakeTemp", "ExhaustTemp", "WastegatePos", "FuelPW_ms"]
COMMAND_COLS  = ["Throttle"]


def _slope(y: np.ndarray) -> float:
    """Least-squares slope per sample. Flat/degenerate windows give 0."""
    n = y.size
    if n < 3:
        return 0.0
    x = np.arange(n, dtype=float)
    xm = x.mean()
    denom = float(((x - xm) ** 2).sum())
    if denom <= 0:
        return 0.0
    return float(((x - xm) * (y - y.mean())).sum() / denom)


def event_features(ch: dict, i0: int) -> dict | None:
    """
    Features for one event at sample i0.

    ch maps column name -> full interpolated array for that session.
    Returns None if there is not enough history before i0.
    """
    if i0 < PRE_WINDOW:
        return None

    pre = slice(i0 - PRE_WINDOW, i0 + 1)     # inclusive of i0
    rec = slice(i0 - SHORT, i0 + 1)

    rpm   = ch["RPM"][pre]
    bst   = ch["Boost"][pre]
    man   = ch["ManifoldP"][pre]
    tur   = ch["TurboSpeed"][pre]
    exh   = ch["ExhaustTemp"][pre]
    thr   = ch["Throttle"][pre]

    rpm_now = float(np.median(ch["RPM"][i0 - 4:i0 + 1]))
    tur_now = float(np.median(ch["TurboSpeed"][i0 - 4:i0 + 1]))
    bst_now = float(np.median(ch["Boost"][i0 - 4:i0 + 1]))
    spd_now = float(np.median(ch["VehicleSpeed"][i0 - 4:i0 + 1]))
    man_now = float(np.median(ch["ManifoldP"][i0 - 4:i0 + 1]))

    # ── command channel: the only one allowed past i0 ────────────────────
    cmd = ch["Throttle"][i0 + 1:i0 + 1 + CMD_HORIZON]
    thr_before = float(np.median(ch["Throttle"][i0 - 9:i0 + 1]))
    thr_after  = float(np.median(cmd)) if cmd.size else thr_before

    f = {
        # --- driveline: which gear the car is in ------------------------
        # rpm / road speed IS the gear ratio, and the gear decides how fast
        # the engine can climb after the tip-in, which decides how long the
        # exhaust stays weak, which is the lag.  A tall gear cannot be undone
        # by throttle, so this is the strongest physical determinant there is.
        "f_speed"          : spd_now,
        "f_gear_ratio"     : rpm_now / max(spd_now, 1.0),
        "f_accel"          : _slope(ch["VehicleSpeed"][rec]) * 100.0,

        # --- engine state: where the engine is starting from -------------
        "f_rpm"            : rpm_now,
        "f_rpm_slope_1s"   : _slope(ch["RPM"][rec]),
        "f_rpm_std_1s"     : float(np.std(ch["RPM"][rec])),

        # --- turbo state: how much of the spool-up is already done -------
        "f_turbo"          : tur_now,
        "f_turbo_slope_1s" : _slope(ch["TurboSpeed"][rec]),
        # how far the shaft has decayed from its recent best: the single
        # clearest signature of a lug-then-tip-in, the worst-lag case
        "f_turbo_decay"    : tur_now / max(float(np.max(tur)), 1.0),
        # shaft speed per unit engine speed - a dimensionless spool ratio
        "f_spool_ratio"    : tur_now / max(rpm_now, 1.0),

        # --- pressure state ---------------------------------------------
        "f_boost"          : bst_now,
        "f_boost_mean_1s"  : float(np.mean(ch["Boost"][rec])),
        "f_boost_slope_1s" : _slope(ch["Boost"][rec]),
        "f_manifold"       : man_now,
        # manifold lags boost through the charge cooler; the gap says how
        # much of the intake volume is still to fill
        "f_fill_gap"       : bst_now - man_now,

        # --- exhaust energy: what actually drives the turbine ------------
        "f_exhaust_t"      : float(np.median(ch["ExhaustTemp"][i0 - 4:i0 + 1])),
        "f_fuel_pw"        : float(np.median(ch["FuelPW_ms"][i0 - 4:i0 + 1])),
        "f_wastegate"      : float(np.median(ch["WastegatePos"][i0 - 4:i0 + 1])),

        # --- ambient / operating point -----------------------------------
        "f_intake_t"       : float(np.median(ch["IntakeTemp"][i0 - 4:i0 + 1])),

        # --- recent driving history: the spool-down story ----------------
        "f_thr_mean_2s"    : float(np.mean(thr)),
        "f_low_thr_frac"   : float(np.mean(thr < LOW_THROTTLE)),

        # --- the demand itself (command channel) -------------------------
        "f_thr_before"     : thr_before,
        "f_thr_step"       : thr_after - thr_before,
    }
    return f


FEATURES = None   # filled on first build, so there is one source of truth


def build_dataset(telemetry: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """
    One row per usable labelled event.  `labels` needs session_id,
    tip_in_index, status and T90_ms (labels.csv or labels_detected.csv).
    """
    global FEATURES
    ok = labels[labels["status"] == "ok"]
    rows = []

    for sid, grp in telemetry.groupby("session_id", sort=True):
        ch = {c: _interp_nan(grp[c].to_numpy(dtype=float))
              for c in RESPONSE_COLS + COMMAND_COLS}
        for ev in ok[ok["session_id"] == sid].itertuples():
            f = event_features(ch, int(ev.tip_in_index))
            if f is None:
                continue
            rows.append(dict(session_id=int(sid), event_id=int(ev.event_id),
                             tip_in_index=int(ev.tip_in_index),
                             T90_ms=float(ev.T90_ms), **f))

    df = pd.DataFrame(rows)
    FEATURES = [c for c in df.columns if c.startswith("f_")]
    return df


def feature_cols(df: pd.DataFrame) -> list:
    """The model matrix: every f_ column, and nothing else, ever."""
    return [c for c in df.columns if c.startswith("f_")]


def main():
    detected = "--oracle" not in sys.argv
    src = "labels_detected.csv" if detected else "labels.csv"
    if not os.path.exists(src):
        sys.exit(f"missing {src} - run labeling.py first")

    telemetry = pd.read_csv("engine_telemetry.csv")
    labels    = pd.read_csv(src)

    df = build_dataset(telemetry, labels)
    out = "dataset.csv" if detected else "dataset_oracle_events.csv"
    df.to_csv(out, index=False)

    feats = feature_cols(df)
    print("=" * 68)
    print(f"  PHASE 3 DATASET   (events from {src})")
    print("=" * 68)
    print(f"  rows (one per event) : {len(df):,}")
    print(f"  features             : {len(feats)}")
    print(f"  sessions             : {df['session_id'].nunique()}")
    print(f"  target T90_ms        : mean {df['T90_ms'].mean():7.1f}"
          f"   std {df['T90_ms'].std():6.1f}"
          f"   range {df['T90_ms'].min():.0f}-{df['T90_ms'].max():.0f}")
    print(f"  exact zeros in target: {int((df['T90_ms'] == 0).sum())}"
          f"   (v1 target was 58.8% zeros)")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
