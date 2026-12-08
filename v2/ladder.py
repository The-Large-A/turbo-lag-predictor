"""
==============================================================================
  PHASE 5 - RUN THE LADDER
==============================================================================
  Every rung, scored on the same folds by evaluate.py, reported whether it
  wins or loses.  The losing rungs are the informative ones: a 23-feature
  model that cannot beat one feature, or a neural network that cannot beat a
  gradient booster on 397 events, is telling you something about the problem
  that a single headline number hides.

  Usage:  python ladder.py              ->  reports/metrics_ladder.json
          python ladder.py --fast       ->  skip the CNN rung
==============================================================================
"""

import sys
import os
import json

import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.dummy import DummyRegressor

import evaluate as ev
from models import (PhysicsClosedForm, PhysicsLinear, GreyBox,
                    BestSingleFeature, WindowCNN, build_windows,
                    WINDOW_CHANNELS)

CNN_NAME = "1-D CNN on raw window"


def ladder_zoo(cols, with_cnn=True):
    z = [
        ("mean of training fold",
         lambda: DummyRegressor(strategy="mean"), True),
        ("median of training fold",
         lambda: DummyRegressor(strategy="median"), True),
        ("best single feature",
         lambda: BestSingleFeature(), True),
        ("physics, 0 fitted params",
         lambda: PhysicsClosedForm(cols=cols), True),
        ("physics, 3 fitted params",
         lambda: PhysicsLinear(cols=cols), False),
        ("ridge, 23 features",
         lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)), False),
        ("gradient boosting",
         lambda: GradientBoostingRegressor(random_state=ev.SEED, max_depth=3,
                                           n_estimators=200), False),
        ("grey-box: physics + GBT",
         lambda: GreyBox(cols=cols, random_state=ev.SEED), False),
    ]
    if with_cnn:
        z.append((CNN_NAME, lambda: WindowCNN(seed=ev.SEED), False))
    return z


def main():
    with_cnn = "--fast" not in sys.argv
    df = pd.read_csv("dataset.csv")
    feats = [c for c in df.columns if c.startswith("f_")]

    print("=" * 76)
    print("  PHASE 5 - MODEL LADDER")
    print("=" * 76)
    print("  events {}   tabular features {}   sessions {}".format(
        len(df), len(feats), df.session_id.nunique()))

    inputs = {}
    if with_cnn:
        telemetry = pd.read_csv("engine_telemetry.csv")
        W = build_windows(telemetry, df)
        inputs[CNN_NAME] = W
        print("  window tensor {}  ({} channels x {} samples, "
              "response frozen after i0)".format(
                  W.shape, len(WINDOW_CHANNELS), W.shape[2]))
    else:
        print("  --fast: CNN rung skipped")

    zoo = ladder_zoo(feats, with_cnn)
    scheme = "leave-one-session-out"
    rows = ev.run_scheme(df, feats, scheme, zoo=zoo, inputs=inputs)
    ev.report(rows, scheme + "  (a turbo the model has never seen)",
              ev.scheme_info(df, scheme))

    # Each rung against the hardest simple baseline, NOT against the rung
    # printed above it: the rungs are not nested, so a running difference
    # would be comparing a physics formula to a single-feature line and
    # calling the gap "what physics added", which is meaningless.
    bar_row = max((r for r in rows if r["baseline"]), key=lambda r: r["r2"])
    bar = bar_row["r2"]
    print()
    print("-" * 76)
    print("  Every rung against the hardest baseline it has to clear")
    print("-" * 76)
    print("    the bar: {}  R2 {:+.3f}".format(bar_row["name"], bar))
    print()
    for r in rows:
        if r is bar_row:
            continue
        beats = "beats the bar" if r["r2"] > bar else "does NOT beat the bar"
        print("    {:<28}{:>8.3f}{:>9.3f}   {}".format(
            r["name"], r["r2"], r["r2"] - bar, beats))

    # Is the top rung actually better than the next one, or is the ranking
    # noise?  Overlapping intervals answer neither question; the paired
    # difference, scored on the same resampled sessions, answers both.
    y = df["T90_ms"].to_numpy(dtype=float)
    groups = df["session_id"].to_numpy()
    order = sorted(rows, key=lambda r: -r["r2"])
    best, runner = order[0], order[1]
    pb = ev.paired_bootstrap(y, best["_pred"], runner["_pred"], groups)
    vs_bar = ev.paired_bootstrap(y, best["_pred"], bar_row["_pred"], groups)

    print()
    print("-" * 76)
    print("  Is the winner actually winning?")
    print("-" * 76)
    print("    top rung    : {}  R2 {:.3f}".format(best["name"], best["r2"]))
    print("    next rung   : {}  R2 {:.3f}".format(runner["name"], runner["r2"]))
    print("    difference  : {:+.3f}  95% CI [{:+.3f}, {:+.3f}]".format(
        pb["diff"], *pb["ci"]))
    if pb["excludes_zero"]:
        print("    -> the gap is real: the interval excludes zero.")
        verdict = "{} wins".format(best["name"])
    else:
        print("    -> NOT separable. The interval straddles zero, so these two")
        print("       are tied on this data and picking either as 'the winner'")
        print("       would be reporting noise as a result.")
        verdict = "{} and {} are tied".format(best["name"], runner["name"])
    print()
    print("    top rung vs the bar ({}):".format(bar_row["name"]))
    print("      difference {:+.3f}  95% CI [{:+.3f}, {:+.3f}]  -> {}".format(
        vs_bar["diff"], *vs_bar["ci"],
        "real" if vs_bar["excludes_zero"] else "not separable"))
    print()
    print("    VERDICT: " + verdict)

    out = dict(provenance=ev.provenance(), scheme=scheme,
               n_events=len(df), features=feats,
               results={scheme: ev.strip_predictions(rows)},
               comparison=dict(top=best["name"], runner_up=runner["name"],
                               bar=bar_row["name"],
                               top_vs_runner=pb, top_vs_bar=vs_bar,
                               verdict=verdict))
    os.makedirs("reports", exist_ok=True)
    with open("reports/metrics_ladder.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print()
    print("  wrote reports/metrics_ladder.json")
    return rows


if __name__ == "__main__":
    main()
