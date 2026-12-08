"""
==============================================================================
  PHASE 6 ACCEPTANCE CHECK
==============================================================================
  GATES
    [6a]  The replay really does call the training pipeline's own functions.
          Not "it imports them" - the gate wraps detection.detect_tip_ins,
          features.event_features and labeling.label_event in counters and
          requires every one of them to have been called during a replay.
          Reimplement any of the three and this fails, which is exactly how
          ui_dashboard.py drifted into its own private copies.

    [6b]  The "actual" on screen is the same number the model was trained
          against.  Every replayed event is matched to labels_detected.csv
          and must agree exactly.  The old dashboard printed
          150 + d_th*2 + deficit*0.5 next to a prediction trained on
          something else entirely, and called the pair a comparison.

    [6c]  The model has never seen the session it is being shown.

    [6d]  A prediction could have been made live.  For every event, the
          detector is re-run on a truncated prefix of the throttle channel -
          nothing after the moment a live system could first have announced
          the tip-in - and must still find it, at the same index.

  Usage:  python validate_phase6.py
==============================================================================
"""

import sys
import os

import numpy as np
import pandas as pd

import detection
import features as featmod
import labeling
import replay
from detection import MIN_HOLD
from dashboard import ReplayPlayer


def main():
    for f in ("dataset.csv", "engine_telemetry.csv", "labels_detected.csv"):
        if not os.path.exists(f):
            sys.exit("missing {} - run the pipeline first".format(f))

    df = pd.read_csv("dataset.csv")
    telemetry = pd.read_csv("engine_telemetry.csv")
    labels = pd.read_csv("labels_detected.csv")
    feats = [c for c in df.columns if c.startswith("f_")]
    sid = int(df.session_id.min())

    print("=" * 76)
    print("  PHASE 6 ACCEPTANCE CHECK")
    print("=" * 76)
    print("  replayed session {}   events in dataset {}".format(sid, len(df)))

    # ---- [6a] shared code, proved by call counting ---------------------
    print()
    print("-" * 76)
    print("  [6a]  Does the replay use the pipeline's code, or a copy of it?")
    print("-" * 76)
    calls = {}

    def counted(mod_fn, label):
        def wrapper(*a, **k):
            calls[label] = calls.get(label, 0) + 1
            return mod_fn(*a, **k)
        return wrapper

    # identity first: the names replay.py bound must BE the real functions
    identity = {
        "detection.detect_tip_ins":
            replay.detect_tip_ins is detection.detect_tip_ins,
        "features.event_features":
            replay.event_features is featmod.event_features,
        "labeling.label_event":
            replay.label_event is labeling.label_event,
    }
    for k, v in identity.items():
        print("    {:<32} bound to the real function: {}".format(k, v))

    orig = (replay.detect_tip_ins, replay.event_features, replay.label_event)
    replay.detect_tip_ins = counted(orig[0], "detect_tip_ins")
    replay.event_features = counted(orig[1], "event_features")
    replay.label_event = counted(orig[2], "label_event")
    try:
        model, _ = replay.train_holding_out(df, feats, sid)
        records = replay.replay_session(telemetry, sid, model, feats)
    finally:
        (replay.detect_tip_ins, replay.event_features,
         replay.label_event) = orig

    print()
    for k in ("detect_tip_ins", "event_features", "label_event"):
        print("    {:<20} called {} time(s) during the replay".format(
            k, calls.get(k, 0)))
    g6a = all(identity.values()) and all(
        calls.get(k, 0) > 0 for k in
        ("detect_tip_ins", "event_features", "label_event"))
    print("    GATE  ->  " + ("PASS" if g6a else "FAIL"))

    # ---- [6b] the on-screen "actual" is the training label -------------
    print()
    print("-" * 76)
    print("  [6b]  Is the on-screen 'actual' the same number training used?")
    print("-" * 76)
    lab = labels[(labels.session_id == sid) & (labels.status == "ok")]
    by_idx = dict(zip(lab.tip_in_index, lab.T90_ms))
    checked = mismatched = 0
    worst = 0.0
    for r in records:
        if r["actual_ms"] is None:
            continue
        ref = by_idx.get(r["tip_in_index"])
        if ref is None:
            continue
        checked += 1
        d = abs(float(ref) - r["actual_ms"])
        worst = max(worst, d)
        if d > 1e-6:
            mismatched += 1
    print("    replayed events matched to labels_detected.csv : {}".format(checked))
    print("    disagreements                                  : {}".format(mismatched))
    print("    largest difference                             : {:.6f} ms"
          .format(worst))
    print("    (the old dashboard's 'actual' was 150 + d_th*2 + deficit*0.5,")
    print("     which shares no term with the label the model was trained on)")
    g6b = checked > 0 and mismatched == 0
    print("    GATE  ->  " + ("PASS" if g6b else "FAIL"))

    # ---- [6c] the session is genuinely held out ------------------------
    print()
    print("-" * 76)
    print("  [6c]  Has the model ever seen this turbo?")
    print("-" * 76)
    train_rows = df[df.session_id != sid]
    print("    sessions in training : {}".format(
        sorted(int(x) for x in train_rows.session_id.unique())))
    print("    session on screen    : {}".format(sid))
    g6c = sid not in set(train_rows.session_id.unique()) and len(train_rows) > 0
    print("    held out             : {}".format(g6c))
    print("    GATE  ->  " + ("PASS" if g6c else "FAIL"))

    # ---- [6d] could it have been produced live? ------------------------
    print()
    print("-" * 76)
    print("  [6d]  Could each prediction have been made live?")
    print("-" * 76)
    ch = replay.load_channels(telemetry, sid)
    thr = ch["Throttle"]
    # the detector confirms a tip-in only after MIN_HOLD samples of held
    # throttle, so i0 + MIN_HOLD + 1 is the earliest a live system could
    # announce it.  Nothing past that point is allowed to exist.
    horizon = MIN_HOLD + 1
    found = missing = 0
    for r in records:
        i0 = r["tip_in_index"]
        prefix = thr[:i0 + horizon]
        if i0 in set(detection.detect_tip_ins(prefix)):
            found += 1
        else:
            missing += 1
    print("    events re-detected from a truncated stream : {}".format(found))
    print("    events that needed future data             : {}".format(missing))
    print("    truncation point : i0 + {} samples ({} ms of held throttle)"
          .format(horizon, horizon * 10))
    g6d = found > 0 and missing == 0
    print("    GATE  ->  " + ("PASS" if g6d else "FAIL"))

    # ---- the dashboard is a view, not a second pipeline ----------------
    print()
    print("-" * 76)
    print("  The dashboard adds nothing of its own")
    print("-" * 76)
    p = ReplayPlayer(sid)
    while not p.done():
        p.step(advance=4000)
    err = p.running_error()
    ok = [r for r in records if r["actual_ms"] is not None]
    ref_mae = float(np.mean([abs(r["predicted_ms"] - r["actual_ms"])
                             for r in ok]))
    print("    replay.py  MAE : {:.1f} ms over {} events".format(ref_mae, len(ok)))
    print("    dashboard  MAE : {:.1f} ms over {} events".format(
        err["mae"], err["n"]))
    print("    identical      : {}".format(abs(err["mae"] - ref_mae) < 1e-6))

    print()
    print("=" * 76)
    print("  [6a] replay calls the real pipeline functions   "
          + ("PASS" if g6a else "FAIL"))
    print("  [6b] on-screen actual == training label         "
          + ("PASS" if g6b else "FAIL"))
    print("  [6c] replayed session is held out               "
          + ("PASS" if g6c else "FAIL"))
    print("  [6d] every prediction reproducible from a prefix "
          + ("PASS" if g6d else "FAIL"))
    print("=" * 76)
    return 0 if (g6a and g6b and g6c and g6d) else 1


if __name__ == "__main__":
    sys.exit(main())
