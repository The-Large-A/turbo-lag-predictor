"""
==============================================================================
  PHASE 7 ACCEPTANCE CHECK
==============================================================================
  Phase 7 is the one phase that can fail by succeeding too easily.  "We ran
  it on real data" is a sentence, not a result, and the ways it goes wrong
  are specific: validating on something that is not actually a different car,
  quietly zero-filling channels the car does not have, and reporting an
  accuracy figure against data that has no ground truth in it.  Each gate
  below blocks one of those.

  GATES
    [7a]  The external data is genuinely external.  A real turbocharged car,
          not a re-run of the simulator: the log must show manifold pressure
          well above atmospheric (so there is a turbo), must have been
          sampled far slower than 100 Hz (so it is not simulator output),
          and its lag distribution is reported next to the simulator's.

    [7b]  The real log goes through the pipeline's own functions.  Counted,
          not promised - the same discipline as [6a].

    [7c]  Channels OBD-II does not carry are ABSENT, not zero-filled.
          Building a feature row from a real log must raise.  A zero turbine
          speed is a measurement, and the model would believe it.

    [7d]  No accuracy is claimed against unlabelled real data.  `score_real`
          must raise, and the report must carry a null where a real-data
          score would otherwise be written.  Phase 4 made a metric without a
          baseline raise; this is a metric without a label.

    [7e]  The degradation harness is sound.  Everything in part 3 rests on
          re-running the pipeline over altered telemetry, so the UNaltered
          control must reproduce the committed result exactly.  If it does
          not, every cost in the report is measuring the harness instead.

  Usage:  python validate_phase7.py
==============================================================================
"""

import sys
import os
import json
import glob

import numpy as np
import pandas as pd

import detection
import labeling
import external as X

ATMO = X.STD_ATMO_KPA
BOOST_GATE = 20.0        # kPa above atmospheric before we call it a turbo
RATE_GATE = 50.0         # Hz; a real dongle is far below the simulator's 100
R2_TOL = 0.01            # the control must reproduce the committed R2
MAE_TOL = 2.0            # ms


def main():
    logs = sorted(glob.glob(os.path.join(X.EXTERNAL_DIR, "*.csv")))
    for f in ("dataset.csv", "engine_telemetry.csv",
              "reports/metrics_ladder.json", "reports/external.json"):
        if not os.path.exists(f):
            sys.exit("missing {} - run external.py first".format(f))
    if not logs:
        sys.exit("no logs in {}/".format(X.EXTERNAL_DIR))

    df = pd.read_csv("dataset.csv")
    with open("reports/external.json", encoding="utf-8") as f:
        rep = json.load(f)
    with open("reports/metrics_ladder.json", encoding="utf-8") as f:
        ladder = json.load(f)

    print("=" * 76)
    print("  PHASE 7 ACCEPTANCE CHECK")
    print("=" * 76)
    print("  external logs: {}   simulated events: {}".format(len(logs), len(df)))

    # ---- [7a] the data is genuinely external ----------------------------
    print()
    print("-" * 76)
    print("  [7a]  Is this really a different car, and really turbocharged?")
    print("-" * 76)
    peak, rates, n_ok = [], [], 0
    for p in logs:
        ch, info = X.load_obd(p)
        peak.append(float(np.max(ch["ManifoldP"])))
        rates.append(info["native_hz"])
    boost_max = max(peak) - ATMO
    rate_max = max(rates)
    print("    peak manifold pressure   : {:.0f} kPa  ({:+.0f} kPa vs ambient)"
          .format(max(peak), boost_max))
    print("    fastest log sample rate  : {:.2f} Hz   (simulator runs at 100)"
          .format(rate_max))
    real = [e["T90_ms"] for v in rep["real_events"].values()
            for e in v if e["T90_ms"] is not None]
    sim = df["T90_ms"].to_numpy(dtype=float)
    print("    measured T90, real log   : median {:.0f} ms   n = {}"
          .format(np.median(real), len(real)))
    print("    measured T90, simulator  : median {:.0f} ms   n = {}"
          .format(np.median(sim), len(sim)))
    g7a = boost_max > BOOST_GATE and rate_max < RATE_GATE and len(real) > 0
    print("    GATE  boosted, slow-sampled, and labelled  ->  "
          + ("PASS" if g7a else "FAIL"))

    # ---- [7b] the pipeline's own code runs on it ------------------------
    print()
    print("-" * 76)
    print("  [7b]  Does the real log go through the pipeline's own functions?")
    print("-" * 76)
    calls = {}

    def counted(fn, label):
        def wrapper(*a, **k):
            calls[label] = calls.get(label, 0) + 1
            return fn(*a, **k)
        return wrapper

    identity = {
        "detection.detect_tip_ins": X.detect_tip_ins is detection.detect_tip_ins,
        "labeling.label_event": X.label_event is labeling.label_event,
        "labeling.smooth_boost": X.smooth_boost is labeling.smooth_boost,
    }
    for k, v in identity.items():
        print("    {:<30} bound to the real function: {}".format(k, v))

    orig = (X.detect_tip_ins, X.label_event, X.smooth_boost)
    X.detect_tip_ins = counted(orig[0], "detect_tip_ins")
    X.label_event = counted(orig[1], "label_event")
    X.smooth_boost = counted(orig[2], "smooth_boost")
    try:
        ch, _ = X.load_obd(logs[0])
        rec = X.run_real(ch)
    finally:
        X.detect_tip_ins, X.label_event, X.smooth_boost = orig

    print()
    for k in ("detect_tip_ins", "smooth_boost", "label_event"):
        print("    {:<18} called {} time(s) on the real log"
              .format(k, calls.get(k, 0)))
    g7b = all(identity.values()) and all(
        calls.get(k, 0) > 0 for k in
        ("detect_tip_ins", "smooth_boost", "label_event")) and len(rec) > 0
    print("    GATE  ->  " + ("PASS" if g7b else "FAIL"))

    # ---- [7c] missing channels are absent, not invented -----------------
    print()
    print("-" * 76)
    print("  [7c]  Are channels the car lacks absent, or quietly zero-filled?")
    print("-" * 76)
    present = sorted(ch)
    missing = [c for c in X.RESPONSE_COLS + X.COMMAND_COLS if c not in ch]
    print("    channels present in the real log : {}".format(", ".join(present)))
    print("    channels the pipeline wants      : {}".format(
        ", ".join(X.OBD_ABSENT)))
    raised = False
    try:
        X.features_on_real(ch, int(rec[0]["tip_in_index"]))
    except KeyError as e:
        raised = True
        print("    features_on_real() -> KeyError")
        print("      {}".format(str(e).strip('"')[:66]))
    # positive control: the same call succeeds where the channels DO exist
    tel = pd.read_csv("engine_telemetry.csv")
    sid = int(df.session_id.min())
    grp = tel[tel.session_id == sid]
    full = {c: labeling._interp_nan(grp[c].to_numpy(dtype=float))
            for c in X.RESPONSE_COLS + X.COMMAND_COLS}
    built = X.features_on_real(full, int(df[df.session_id == sid]
                                         .tip_in_index.iloc[0])) is not None
    print("    same call on complete telemetry  : {}".format(
        "builds a row" if built else "FAILED"))
    g7c = raised and built and len(missing) > 0
    print("    GATE  raises on real, builds on complete  ->  "
          + ("PASS" if g7c else "FAIL"))

    # ---- [7d] no accuracy claimed on unlabelled data --------------------
    print()
    print("-" * 76)
    print("  [7d]  Is any accuracy claimed against data that has no label?")
    print("-" * 76)
    refused = False
    try:
        X.score_real(rec)
    except X.NoGroundTruth:
        refused = True
    print("    score_real() raises NoGroundTruth    : {}".format(refused))
    null = rep.get("accuracy_on_real_data", "MISSING") is None
    print("    reports/external.json records null   : {}".format(null))
    print("    (the real logs carry no measured lag, so there is nothing to")
    print("     score against - the cost experiments run where truth exists)")
    g7d = refused and null and bool(rep.get("accuracy_refused"))
    print("    GATE  ->  " + ("PASS" if g7d else "FAIL"))

    # ---- [7e] the degradation harness reproduces the baseline -----------
    print()
    print("-" * 76)
    print("  [7e]  Does the unaltered control reproduce the committed result?")
    print("-" * 76)
    committed = [r for r in ladder["results"][ladder["scheme"]]
                 if r["name"] == "gradient boosting"][0]
    control = rep["cost_of_rate"][0]
    print("    committed ladder : n={:3d}  R2 {:+.3f}  MAE {:.1f}".format(
        ladder["n_events"], committed["r2"], committed["mae"]))
    print("    Phase 7 control  : n={:3d}  R2 {:+.3f}  MAE {:.1f}".format(
        control["n_events"], control["r2"], control["mae"]))
    dr2 = abs(control["r2"] - committed["r2"])
    dmae = abs(control["mae"] - committed["mae"])
    same_n = control["n_events"] == ladder["n_events"]
    print("    difference       : R2 {:.4f}   MAE {:.2f} ms   same events: {}"
          .format(dr2, dmae, same_n))
    print("    (every cost in the report is a difference from this control,")
    print("     so if the control drifted the costs would measure the harness)")
    g7e = dr2 <= R2_TOL and dmae <= MAE_TOL and same_n
    print("    GATE  ->  " + ("PASS" if g7e else "FAIL"))

    # ---- what the report concluded --------------------------------------
    print()
    print("-" * 76)
    print("  What the measured costs came to")
    print("-" * 76)
    for r in rep["cost_of_rate"]:
        print("    {:<40} R2 {:+.3f}".format(r["condition"], r["r2"]))
    m = rep["cost_of_missing_channels"]
    print("    {:<40} {:+.3f}  CI [{:+.3f}, {:+.3f}]".format(
        "dropping the 7 unavailable features", m["paired"]["diff"],
        *m["paired"]["ci"]))
    c = rep["realistic_ceiling"]
    print("    {:<40} R2 {:+.3f}  MAE {:.1f} ms".format(
        "realistic ceiling on a real logger", c["r2"], c["mae"]))

    print()
    print("=" * 76)
    print("  [7a] external data is boosted and slow-sampled  "
          + ("PASS" if g7a else "FAIL"))
    print("  [7b] real log runs through pipeline functions   "
          + ("PASS" if g7b else "FAIL"))
    print("  [7c] absent channels raise, never zero-fill     "
          + ("PASS" if g7c else "FAIL"))
    print("  [7d] no accuracy claimed on unlabelled data     "
          + ("PASS" if g7d else "FAIL"))
    print("  [7e] control reproduces the committed result    "
          + ("PASS" if g7e else "FAIL"))
    print("=" * 76)
    return 0 if (g7a and g7b and g7c and g7d and g7e) else 1


if __name__ == "__main__":
    sys.exit(main())
