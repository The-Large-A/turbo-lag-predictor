"""
==============================================================================
  PHASE 4 ACCEPTANCE CHECK
==============================================================================
  The harness in evaluate.py is what every later number depends on, so it gets
  tested like code, not trusted like a convention.

  GATES
    [4a]  Reporting a metric without a baseline is impossible, not merely
          discouraged.  The gate calls report() with the baselines removed and
          requires it to raise.  v1 printed R2 = 0.397 beside nothing, on a
          target that was 58.8% zeros; that is the hole being welded shut.

    [4b]  The harness does not leak.  Shuffle the target - destroying every
          real relationship - and re-run the whole grouped evaluation.  A
          clean harness scores about zero.  Anything meaningfully above zero
          means information is reaching the model through the plumbing rather
          than the features, and no amount of reading the code proves that as
          well as making it happen.

    [4c]  Every reported metric carries a finite interval that contains its
          own point estimate, and the interval comes from resampling SESSIONS.
          A row bootstrap on 397 events from 12 turbos would report an
          interval several times too narrow.

    [4d]  reports/metrics.json exists and carries the provenance needed to
          reproduce a number: seed, commit, dataset fingerprint, embargo.

  Usage:  python validate_phase4.py
==============================================================================
"""

import sys
import os
import json

import numpy as np
import pandas as pd

from evaluate import (SCHEMES, model_zoo, run_scheme, report, provenance,
                      cluster_bootstrap, score, MissingBaseline, SEED, EMBARGO)

PERM_TOL = 0.05        # |R2| allowed on a shuffled target
N_PERM = 3


def main():
    if not os.path.exists("dataset.csv"):
        sys.exit("missing dataset.csv - run features.py first")
    df = pd.read_csv("dataset.csv")
    feats = [c for c in df.columns if c.startswith("f_")]

    print("=" * 76)
    print("  PHASE 4 ACCEPTANCE CHECK")
    print("=" * 76)
    print("  events {}   features {}   sessions {}".format(
        len(df), len(feats), df.session_id.nunique()))

    # ---- [4a] a metric without a baseline is refused -------------------
    print()
    print("-" * 76)
    print("  [4a]  Can a metric be reported with no baseline beside it?")
    print("-" * 76)
    fake = [dict(name="a model", baseline=False, r2=0.9, mae=1.0,
                 rmse=1.0, r2_ci=(0.8, 0.95), mae_ci=(0.5, 1.5))]
    try:
        report(fake, "baseline-free table")
        g4a = False
        print("    report() accepted a table with no baseline  ->  FAIL")
    except MissingBaseline as e:
        g4a = True
        print("    report() refused it:")
        print("      " + str(e)[:66] + "...")
    print("    GATE  ->  " + ("PASS" if g4a else "FAIL"))

    # ---- [4b] permutation test ----------------------------------------
    print()
    print("-" * 76)
    print("  [4b]  Shuffle the target. Does the harness still 'predict'?")
    print("-" * 76)
    rng = np.random.default_rng(SEED)
    worst = -np.inf
    for k in range(N_PERM):
        y_shuf = df["T90_ms"].to_numpy(dtype=float).copy()
        rng.shuffle(y_shuf)
        rows = run_scheme(df, feats, "leave-one-session-out",
                          y_override=y_shuf)
        best = max(r["r2"] for r in rows if not r["baseline"])
        worst = max(worst, best)
        print("    shuffle {}:  best non-baseline R2 = {:+.4f}".format(k + 1, best))
    # The bound is one-sided, on purpose.  Leakage shows up as a POSITIVE R2 -
    # the model doing better than chance on labels that carry no information.
    # A negative R2 is the opposite: a model fitting noise in the training
    # fold and being punished for it out of fold, which is what should happen.
    # Gating on |R2| would have failed this harness for behaving correctly.
    g4b = worst <= PERM_TOL
    print("    (negative is correct: it means the model found nothing and was")
    print("     punished out-of-fold. Only a POSITIVE score implies leakage.)")
    print("    GATE  R2 <= {:+.2f} on shuffled labels  ->  {}   ({:+.4f})"
          .format(PERM_TOL, "PASS" if g4b else "FAIL", worst))

    # ---- [4c] intervals ------------------------------------------------
    print()
    print("-" * 76)
    print("  [4c]  Does every metric carry an honest interval?")
    print("-" * 76)
    g4c = True
    for scheme in SCHEMES:
        rows = run_scheme(df, feats, scheme)
        for r in rows:
            lo, hi = r["r2_ci"]
            mlo, mhi = r["mae_ci"]
            ok = (np.isfinite([lo, hi, mlo, mhi]).all()
                  and lo <= r["r2"] <= hi and mlo <= r["mae"] <= mhi)
            g4c &= bool(ok)
            if not ok:
                print("    BAD  {} / {}  R2 {:.3f} not in [{:.3f}, {:.3f}]"
                      .format(scheme, r["name"], r["r2"], lo, hi))
    print("    every point estimate lies inside its own 95% interval : {}"
          .format("yes" if g4c else "no"))

    # a row bootstrap would claim a much tighter interval - show it
    y = df["T90_ms"].to_numpy(dtype=float)
    rows = run_scheme(df, feats, "leave-one-session-out")
    gb = [r for r in rows if r["name"] == "gradient boosting"][0]
    width_cluster = gb["r2_ci"][1] - gb["r2_ci"][0]
    fake_groups = np.arange(len(df))          # pretend every row is its own group
    from evaluate import oof_predict, loso_folds
    pred = oof_predict(model_zoo()[3][1], df[feats].to_numpy(dtype=float), y,
                       list(loso_folds(df)))
    row_ci = cluster_bootstrap(y, pred, fake_groups, n_boot=500)["r2_ci"]
    width_row = row_ci[1] - row_ci[0]
    y_all = df["T90_ms"]
    between = float(y_all.groupby(df.session_id).mean().var(ddof=1)
                    / y_all.var(ddof=1))
    print("    95% CI width, resampling sessions (used)  : {:.3f}"
          .format(width_cluster))
    print("    95% CI width, resampling rows   (naive)   : {:.3f}  ({:.2f}x)"
          .format(width_row, width_cluster / max(width_row, 1e-9)))
    print("    The two agree closely here, and the textbook warning that a row")
    print("    bootstrap is far too narrow does NOT hold for this dataset:")
    print("    only {:.0f}% of the target's variance lies between sessions, so"
          .format(between * 100))
    print("    resampling sessions adds little. Sessions are still the right")
    print("    unit - that choice stays valid if the turbos ever diverge,")
    print("    whereas the row bootstrap is only valid while they do not.")
    print("    GATE  ->  " + ("PASS" if g4c else "FAIL"))

    # ---- [4d] provenance ------------------------------------------------
    print()
    print("-" * 76)
    print("  [4d]  Can a number be traced back to what produced it?")
    print("-" * 76)
    g4d = False
    if os.path.exists("reports/metrics.json"):
        with open("reports/metrics.json", encoding="utf-8") as f:
            m = json.load(f)
        p = m.get("provenance", {})
        need = ["seed", "commit", "dataset_md5", "embargo_samples",
                "timestamp_utc", "n_bootstrap"]
        missing = [k for k in need if p.get(k) in (None, "")]
        for k in need:
            print("    {:<18} {}".format(k, p.get(k)))
        print("    tree_dirty         {}".format(p.get("tree_dirty")))
        g4d = not missing
        if missing:
            print("    missing: " + ", ".join(missing))
    else:
        print("    reports/metrics.json not found - run evaluate.py")
    print("    GATE  ->  " + ("PASS" if g4d else "FAIL"))

    print()
    print("=" * 76)
    print("  [4a] no metric without a baseline        " + ("PASS" if g4a else "FAIL"))
    print("  [4b] shuffled target scores ~0           " + ("PASS" if g4b else "FAIL")
          + "   (best R2 on noise {:+.4f})".format(worst))
    print("  [4c] session-bootstrap intervals, valid  " + ("PASS" if g4c else "FAIL"))
    print("  [4d] metrics.json carries provenance     " + ("PASS" if g4d else "FAIL"))
    print("=" * 76)
    return 0 if (g4a and g4b and g4c and g4d) else 1


if __name__ == "__main__":
    sys.exit(main())
