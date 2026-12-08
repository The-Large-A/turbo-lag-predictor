"""
==============================================================================
  PHASE 6 - REPLAY HELD-OUT TELEMETRY THROUGH THE REAL PIPELINE
==============================================================================
  WHAT WAS WRONG BEFORE
  ---------------------
  ui_dashboard.py showed two numbers side by side, "Physics Lag" and
  "Predicted Lag", and they measured different things.  The model had been
  trained on a boost-rise surrogate; the dashboard's "actual" was invented on
  the spot:

      self.actual_lag = 150 + d_th * 2 + deficit * 0.5         # line 53

  It also ran its own simulator, with different physics from the one that made
  the training data, and reimplemented rolling_mean / rolling_std locally
  instead of using the pipeline's feature code.  Three separate copies of the
  truth, none of them agreeing, all on one screen.

  WHAT THIS DOES
  --------------
  There is no simulator here and no second lag formula.  This module replays
  telemetry a model has never seen and calls, by name, the same three
  functions the training pipeline calls:

      detection.detect_tip_ins   - finds the event        (same detector)
      features.event_features    - builds the row         (same features)
      labeling.label_event       - measures what happened (same label)

  If any of those were reimplemented here, gate [6a] would fail: it counts
  calls into the real functions and requires all three to have been used.

  The model is trained on every session EXCEPT the one being replayed, so the
  prediction is made on a turbo it has never met - the same question
  leave-one-session-out asks in evaluate.py.

  Usage:  python replay.py [session_id]      ->  reports/phase6_replay.png
==============================================================================
"""

import sys
import os
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingRegressor

from detection import detect_tip_ins
from features import event_features, RESPONSE_COLS, COMMAND_COLS
from labeling import label_event, smooth_boost, _interp_nan
import evaluate as ev

DT = 0.01


def load_channels(telemetry, sid):
    """The one place telemetry becomes arrays, shared by replay and dashboard."""
    grp = telemetry[telemetry.session_id == sid]
    return {c: _interp_nan(grp[c].to_numpy(dtype=float))
            for c in RESPONSE_COLS + COMMAND_COLS}


def train_holding_out(df, feats, held_out_sid, seed=ev.SEED):
    """
    Phase 5's chosen model - plain gradient boosting - fitted on every session
    but the one about to be replayed.  Chosen because the paired test could
    not separate it from the grey-box, and it is the simpler of the two.
    """
    tr = df[df.session_id != held_out_sid]
    model = GradientBoostingRegressor(random_state=seed, max_depth=3,
                                      n_estimators=200)
    model.fit(tr[feats].to_numpy(dtype=float),
              tr["T90_ms"].to_numpy(dtype=float))
    return model, len(tr)


def replay_session(telemetry, sid, model, feats):
    """
    Walk a session the way the dashboard does: detect, predict, and only
    afterwards measure what actually happened.  Returns one record per event.
    """
    ch = load_channels(telemetry, sid)
    boost_smooth = smooth_boost(ch["Boost"])

    records = []
    for i0 in detect_tip_ins(ch["Throttle"]):
        f = event_features(ch, i0)
        if f is None:
            continue
        x = np.array([[f[c] for c in feats]], dtype=float)
        pred = float(model.predict(x)[0])

        # the SAME label the model was trained against - not a second formula
        lab = label_event(boost_smooth, ch["Throttle"], i0)
        records.append(dict(
            tip_in_index=int(i0),
            t_s=round(i0 * DT, 2),
            predicted_ms=round(pred, 1),
            actual_ms=(round(float(lab["T90_ms"]), 1)
                       if lab.get("status") == "ok" else None),
            status=lab.get("status"),
            rpm=round(float(ch["RPM"][i0]), 0),
            speed=round(float(ch["VehicleSpeed"][i0]), 1),
        ))
    return records


def summarise(records):
    done = [r for r in records if r["actual_ms"] is not None]
    if not done:
        return dict(n_events=len(records), n_scored=0)
    a = np.array([r["actual_ms"] for r in done])
    p = np.array([r["predicted_ms"] for r in done])
    ss_res = float(((a - p) ** 2).sum())
    ss_tot = float(((a - a.mean()) ** 2).sum())
    return dict(
        n_events=len(records), n_scored=len(done),
        mae_ms=round(float(np.mean(np.abs(a - p))), 1),
        r2=round(1 - ss_res / ss_tot, 3) if ss_tot > 0 else None,
        mean_actual_ms=round(float(a.mean()), 1),
        mean_predicted_ms=round(float(p.mean()), 1),
    )


def figure(telemetry, sid, records, summary, path="reports/phase6_replay.png"):
    ch = load_channels(telemetry, sid)
    n = len(ch["Throttle"])          # the whole session, so all three panels
    t = np.arange(n) * DT            # share one time axis and can be read together

    fig, ax = plt.subplots(3, 1, figsize=(14, 9),
                           gridspec_kw=dict(height_ratios=[1, 1, 1.2]))
    fig.suptitle("Phase 6 - session {} replayed through the real pipeline "
                 "(model never saw this turbo)".format(sid),
                 fontsize=13, fontweight="bold")

    a = ax[0]
    a.plot(t, ch["Throttle"][:n], lw=.7, color="#444", label="throttle %")
    for r in records:
        if r["tip_in_index"] < n:
            a.axvline(r["t_s"], color="#1565c0", ls=":", lw=1.2)
    a.set_ylabel("throttle (%)")
    a.set_xlim(0, t[-1])
    a.set_title("detected tip-ins (detection.py, the same detector as training)",
                fontsize=10)
    a.grid(alpha=.3)
    a.legend(fontsize=8, loc="upper right")

    a = ax[1]
    a.plot(t, ch["Boost"][:n], lw=.7, color="#c62828", label="boost kPa")
    a.set_ylabel("boost (kPa)")
    a.set_xlabel("time (s)")
    a.set_xlim(0, t[-1])
    a.grid(alpha=.3)
    a.legend(fontsize=8, loc="upper right")

    a = ax[2]
    done = [r for r in records if r["actual_ms"] is not None]
    if done:
        xs = [r["t_s"] for r in done]
        a.plot(xs, [r["actual_ms"] for r in done], "o-", ms=5, lw=1,
               color="#2e7d32", label="actual T90 (labeling.py)")
        a.plot(xs, [r["predicted_ms"] for r in done], "s--", ms=5, lw=1,
               color="#1565c0", label="predicted T90 (model)")
        for r in done:
            a.plot([r["t_s"], r["t_s"]],
                   [r["actual_ms"], r["predicted_ms"]],
                   color="#999", lw=.8, zorder=0)
    a.set_ylabel("T90 (ms)")
    a.set_xlabel("time (s)")
    a.set_xlim(0, t[-1])
    a.set_title("predicted vs actual - both from the training pipeline's own "
                "code, so they are comparable   (MAE {} ms, R2 {})".format(
                    summary.get("mae_ms"), summary.get("r2")), fontsize=10)
    a.legend(fontsize=8)
    a.grid(alpha=.3)

    plt.tight_layout()
    os.makedirs("reports", exist_ok=True)
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()


def main():
    df = pd.read_csv("dataset.csv")
    telemetry = pd.read_csv("engine_telemetry.csv")
    feats = [c for c in df.columns if c.startswith("f_")]

    sid = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() \
        else int(df.session_id.min())

    model, n_train = train_holding_out(df, feats, sid)
    records = replay_session(telemetry, sid, model, feats)
    summary = summarise(records)

    print("=" * 76)
    print("  PHASE 6 - REPLAY")
    print("=" * 76)
    print("  replayed session      : {}".format(sid))
    print("  model trained on      : {} events from the other {} sessions"
          .format(n_train, df.session_id.nunique() - 1))
    print("  tip-ins detected live : {}".format(summary["n_events"]))
    print("  of those, measurable  : {}".format(summary["n_scored"]))
    if summary.get("r2") is not None:
        print("  MAE {} ms     R2 {}".format(summary["mae_ms"], summary["r2"]))
        print("  mean actual {} ms   mean predicted {} ms".format(
            summary["mean_actual_ms"], summary["mean_predicted_ms"]))
    print()
    print("  {:>8}{:>10}{:>12}{:>12}{:>9}".format(
        "t (s)", "rpm", "predicted", "actual", "error"))
    for r in records[:14]:
        act = r["actual_ms"]
        err = "{:+.0f}".format(r["predicted_ms"] - act) if act else "-"
        print("  {:>8.1f}{:>10.0f}{:>12.0f}{:>12}{:>9}".format(
            r["t_s"], r["rpm"], r["predicted_ms"],
            "{:.0f}".format(act) if act else r["status"][:10], err))
    if len(records) > 14:
        print("  ... {} more".format(len(records) - 14))

    figure(telemetry, sid, records, summary)
    out = dict(provenance=ev.provenance(), session=sid,
               n_train_events=n_train, summary=summary, events=records)
    with open("reports/replay.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print()
    print("  wrote reports/phase6_replay.png and reports/replay.json")
    return records


if __name__ == "__main__":
    main()
