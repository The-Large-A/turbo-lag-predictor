"""
==============================================================================
  PHASE 5 ACCEPTANCE CHECK
==============================================================================
  GATES
    [5a]  Every rung is reported, winners and losers, each with an interval
          and with baselines in the same table.  A ladder that only prints
          the rung that won is a headline, not a result.

    [5b]  The best rung clears the hardest baseline, and the PAIRED interval
          on the difference excludes zero.  Beating the mean is not an
          achievement; beating the best simple thing, provably, is.

    [5c]  No winner is declared between rungs that are not separable.  If the
          paired interval straddles zero the ladder must say "tied" - ranking
          by point estimate is how a 0.009 difference becomes a conclusion.

    [5d]  The raw-window input obeys the same causality contract as the
          tabular features.  Phase 3 proved it for 23 columns; the CNN takes
          a different code path into the same data, so it gets the same proof
          rather than the same promise.

  Usage:  python validate_phase5.py
==============================================================================
"""

import sys
import os
import json

import numpy as np
import pandas as pd

import evaluate as ev
from models import (build_windows, WINDOW_CHANNELS, WINDOW_RESPONSE,
                    WINDOW_COMMAND, WINDOW_PRE, WINDOW_POST)


def window_causality_proof(telemetry, df, n_check=40, seed=11):
    """
    Same idea as gate [3a], applied to the window tensor: destroy everything
    past each channel's horizon and require the tensor not to move.
    """
    rng = np.random.default_rng(seed)
    sample = df.sample(min(n_check, len(df)), random_state=seed)
    bad = 0
    checked = 0

    for sid, grp in telemetry.groupby("session_id", sort=True):
        ev_rows = sample[sample.session_id == sid]
        if ev_rows.empty:
            continue
        for _, r in ev_rows.iterrows():
            i0 = int(r.tip_in_index)
            one = pd.DataFrame([r])
            clean = build_windows(grp.assign(session_id=sid), one)

            poisoned = grp.copy()
            n = len(poisoned)
            for c in WINDOW_RESPONSE:
                col = poisoned[c].to_numpy(dtype=float).copy()
                col[i0 + 1:] = rng.normal(5000.0, 2000.0, n - i0 - 1)
                poisoned[c] = col
            for c in WINDOW_COMMAND:
                col = poisoned[c].to_numpy(dtype=float).copy()
                cut = i0 + 1 + WINDOW_POST
                col[cut:] = rng.normal(5000.0, 2000.0, max(0, n - cut))
                poisoned[c] = col

            dirty = build_windows(poisoned, one)
            checked += 1
            if not np.array_equal(clean, dirty):
                bad += 1
    return checked, bad


def main():
    for f in ("dataset.csv", "engine_telemetry.csv",
              "reports/metrics_ladder.json"):
        if not os.path.exists(f):
            sys.exit("missing {} - run features.py then ladder.py".format(f))

    df = pd.read_csv("dataset.csv")
    telemetry = pd.read_csv("engine_telemetry.csv")
    with open("reports/metrics_ladder.json", encoding="utf-8") as f:
        m = json.load(f)
    scheme = m["scheme"]
    rows = m["results"][scheme]
    comp = m["comparison"]

    print("=" * 76)
    print("  PHASE 5 ACCEPTANCE CHECK")
    print("=" * 76)
    print("  rungs reported: {}   events: {}".format(len(rows), m["n_events"]))

    # ---- [5a] every rung reported, with baselines and intervals ---------
    print()
    print("-" * 76)
    print("  [5a]  Is the whole ladder reported, or only the winner?")
    print("-" * 76)
    n_base = sum(1 for r in rows if r["baseline"])
    have_ci = all(np.isfinite(r["r2_ci"]).all() for r in rows)
    losers = [r["name"] for r in rows if r["r2"] <= 0]
    print("    rungs {}   baselines among them {}".format(len(rows), n_base))
    print("    every rung carries a 95% interval : {}".format(have_ci))
    print("    rungs reported despite scoring <= 0 : {}".format(
        ", ".join(losers) if losers else "none"))
    g5a = len(rows) >= 6 and n_base >= 3 and have_ci
    print("    GATE  ->  " + ("PASS" if g5a else "FAIL"))

    # ---- [5b] the top rung clears the bar, provably --------------------
    print()
    print("-" * 76)
    print("  [5b]  Does the best rung provably beat the best simple thing?")
    print("-" * 76)
    vb = comp["top_vs_bar"]
    print("    top rung : {}".format(comp["top"]))
    print("    the bar  : {}".format(comp["bar"]))
    print("    paired difference {:+.3f}  95% CI [{:+.3f}, {:+.3f}]".format(
        vb["diff"], *vb["ci"]))
    g5b = bool(vb["excludes_zero"]) and vb["diff"] > 0
    print("    GATE  interval excludes zero  ->  " + ("PASS" if g5b else "FAIL"))

    # ---- [5c] no winner declared between tied rungs --------------------
    print()
    print("-" * 76)
    print("  [5c]  Is the declared verdict consistent with the paired test?")
    print("-" * 76)
    tr = comp["top_vs_runner"]
    separable = bool(tr["excludes_zero"])
    claims_win = "wins" in comp["verdict"]
    print("    top {} vs runner-up {}".format(comp["top"], comp["runner_up"]))
    print("    paired difference {:+.3f}  95% CI [{:+.3f}, {:+.3f}]".format(
        tr["diff"], *tr["ci"]))
    print("    separable: {}     verdict says a winner: {}".format(
        separable, claims_win))
    print("    verdict  : {}".format(comp["verdict"]))
    g5c = (separable == claims_win)
    if not separable:
        print("    A {:+.3f} gap with an interval straddling zero is a tie.".format(
            tr["diff"]))
        print("    Reporting it as a win is precisely the habit this rebuild")
        print("    exists to remove, so the ladder reports the tie instead.")
    print("    GATE  ->  " + ("PASS" if g5c else "FAIL"))

    # ---- [5d] window tensor causality ----------------------------------
    print()
    print("-" * 76)
    print("  [5d]  Does the raw window obey the Phase 3 causality contract?")
    print("-" * 76)
    checked, bad = window_causality_proof(telemetry, df)
    print("    events rebuilt with a poisoned future : {}".format(checked))
    print("    response channels readable up to      : i0")
    print("    command channel  readable up to       : i0 + {} ({} ms)".format(
        WINDOW_POST, WINDOW_POST * 10))
    print("    window tensors that changed           : {}".format(bad))
    g5d = (checked > 0 and bad == 0)
    print("    GATE  ->  " + ("PASS" if g5d else "FAIL"))

    print()
    print("=" * 76)
    print("  [5a] whole ladder reported, with intervals   "
          + ("PASS" if g5a else "FAIL"))
    print("  [5b] top rung provably beats the bar         "
          + ("PASS" if g5b else "FAIL")
          + "   ({:+.3f})".format(vb["diff"]))
    print("  [5c] verdict matches the paired test         "
          + ("PASS" if g5c else "FAIL"))
    print("  [5d] raw window is causally clean            "
          + ("PASS" if g5d else "FAIL"))
    print("=" * 76)
    return 0 if (g5a and g5b and g5c and g5d) else 1


if __name__ == "__main__":
    sys.exit(main())
