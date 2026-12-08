"""
==============================================================================
  PHASE 3 ACCEPTANCE CHECK
==============================================================================
  GATES
    [3a]  Causality, proved mechanically rather than argued.
          Every response channel is overwritten with noise after i0, and the
          command channel after i0 + CMD_HORIZON, then every feature is
          recomputed.  If any feature reads past its horizon its value must
          change.  The gate is that not one of them does.
          This is the check v1 never had: its feature and label windows
          overlapped on 73.6% of events and nothing in the pipeline noticed.

    [3b]  No zero class.  v1's target was 58.8% exact zeros, which made a
          classification problem wear a regression score.

    [3c]  Shape is modellable: <= 25 features, no NaN or inf, and enough rows
          that the feature count is not absurd next to them.  v2 built 1,440
          features for 153 training rows.

    [3d]  No single feature is a stand-in for the target (|r| <= 0.95).
          A canary feature that deliberately reads the future is built and
          scored alongside, so the check is demonstrated to fire rather than
          merely present.

  Usage:  python validate_phase3.py
==============================================================================
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from labeling import _interp_nan
from features import (event_features, feature_cols, build_dataset,
                      RESPONSE_COLS, COMMAND_COLS, CMD_HORIZON, PRE_WINDOW)

MAX_FEATURES = 25
# 0.95 only catches a near-perfect copy of the target.  The canary below
# reads the future and scores 0.79 - a threshold that misses that is
# decoration.  [3a] is the actual guarantee; this is a review trigger:
# no single pre-tip-in feature should explain >55% of the target alone
# without someone checking why.
MAX_FEAT_CORR = 0.75
ROWS_PER_FEATURE = 10


def causality_proof(telemetry, df, n_check=120, seed=7):
    """
    Overwrite everything past each channel's horizon with noise and recompute.
    Returns (n_events_checked, {feature: n_events_where_it_changed}).
    """
    rng = np.random.default_rng(seed)
    sample = df.sample(min(n_check, len(df)), random_state=seed)
    changed = {}
    checked = 0

    for sid, grp in telemetry.groupby("session_id", sort=True):
        ev = sample[sample.session_id == sid]
        if ev.empty:
            continue
        base = {c: _interp_nan(grp[c].to_numpy(dtype=float))
                for c in RESPONSE_COLS + COMMAND_COLS}
        n = len(grp)

        for i0 in ev.tip_in_index.astype(int):
            clean = event_features(base, i0)
            if clean is None:
                continue

            # a future that looks nothing like the real one
            poisoned = {}
            for c in RESPONSE_COLS:
                a = base[c].copy()
                a[i0 + 1:] = rng.normal(a[:i0 + 1].mean() * 3 + 500,
                                        abs(a[:i0 + 1].std()) * 10 + 100,
                                        n - i0 - 1)
                poisoned[c] = a
            for c in COMMAND_COLS:
                a = base[c].copy()
                cut = i0 + 1 + CMD_HORIZON
                a[cut:] = rng.normal(500, 200, max(0, n - cut))
                poisoned[c] = a

            dirty = event_features(poisoned, i0)
            checked += 1
            for k, v in clean.items():
                if not np.isclose(v, dirty[k], rtol=0, atol=0,
                                  equal_nan=True):
                    changed[k] = changed.get(k, 0) + 1

    return checked, changed


def canary(telemetry, df):
    """
    A deliberately leaky feature, for proving [3d] can fire.

    It does not approximate the leak - it calls labeling.py's own label_event
    on the same window, so it IS the label, reconstructed from channels a
    careless feature builder could reach.  An approximate canary scored 0.75
    and slipped under the threshold, which would have left this gate looking
    present while catching nothing.
    """
    from labeling import label_event, smooth_boost
    chans = {}
    for sid, g in telemetry.groupby("session_id", sort=True):
        chans[sid] = (smooth_boost(_interp_nan(g["Boost"].to_numpy(dtype=float))),
                      _interp_nan(g["Throttle"].to_numpy(dtype=float)))
    out = np.full(len(df), np.nan)
    for pos, r in enumerate(df.itertuples()):
        if r.session_id not in chans:
            continue
        bst, thr = chans[r.session_id]
        res = label_event(bst, thr, int(r.tip_in_index))
        if res.get("status") == "ok":
            out[pos] = res["T90_ms"]
    return pd.Series(out, index=df.index)


def main():
    for f in ("engine_telemetry.csv", "labels_detected.csv"):
        if not os.path.exists(f):
            sys.exit(f"missing {f} - run detection.py then "
                     f"labeling.py --detected first")

    telemetry = pd.read_csv("engine_telemetry.csv")
    if os.path.exists("dataset.csv"):
        df = pd.read_csv("dataset.csv")
    else:
        df = build_dataset(telemetry, pd.read_csv("labels_detected.csv"))

    feats = feature_cols(df)

    print("=" * 76)
    print("  PHASE 3 ACCEPTANCE CHECK")
    print("=" * 76)
    print(f"  rows (one per event) : {len(df):,}")
    print(f"  features             : {len(feats)}")
    print(f"  sessions             : {df['session_id'].nunique()}")
    print(f"  rows per feature     : {len(df) / max(len(feats), 1):.1f}"
          f"   (v2 managed 0.1)")

    # ---- [3a] causality ----
    print("\n" + "-" * 76)
    print("  [3a]  Causality, proved by poisoning the future")
    print("-" * 76)
    checked, changed = causality_proof(telemetry, df)
    print(f"    events re-computed with a poisoned future : {checked}")
    print(f"    response channels readable up to          : i0")
    print(f"    command channel  readable up to           : i0 + {CMD_HORIZON}"
          f"  ({CMD_HORIZON * 10} ms)")
    if changed:
        for k, v in sorted(changed.items(), key=lambda kv: -kv[1]):
            print(f"      LEAK  {k:<22} changed on {v}/{checked} events")
    else:
        print(f"    features whose value changed              : 0  "
              f"of {len(feats)}")
    g3a = not changed

    # ---- [3b] no zero class ----
    print("\n" + "-" * 76)
    print("  [3b]  Target shape")
    print("-" * 76)
    zeros = int((df["T90_ms"] == 0).sum())
    print(f"    T90_ms  mean {df['T90_ms'].mean():7.1f}   "
          f"std {df['T90_ms'].std():6.1f}   "
          f"range {df['T90_ms'].min():.0f}-{df['T90_ms'].max():.0f}")
    print(f"    exact zeros : {zeros} / {len(df)}  "
          f"({zeros / max(len(df), 1) * 100:.1f}%)     v1 target: 58.8%")
    g3b = zeros == 0

    # ---- [3c] shape ----
    print("\n" + "-" * 76)
    print("  [3c]  Matrix is modellable")
    print("-" * 76)
    X = df[feats]
    n_bad = int((~np.isfinite(X.to_numpy(dtype=float))).sum())
    print(f"    non-finite cells : {n_bad}")
    print(f"    feature count    : {len(feats)}  (cap {MAX_FEATURES})")
    print(f"    rows per feature : {len(df) / max(len(feats), 1):.1f}"
          f"  (floor {ROWS_PER_FEATURE})")
    g3c = (n_bad == 0 and len(feats) <= MAX_FEATURES
           and len(df) / max(len(feats), 1) >= ROWS_PER_FEATURE)

    # ---- [3d] no feature is the target in disguise ----
    print("\n" + "-" * 76)
    print("  [3d]  Is any single feature just the answer?")
    print("-" * 76)
    corr = X.corrwith(df["T90_ms"]).sort_values(key=np.abs, ascending=False)
    print(f"    strongest feature-target correlations:")
    for k, v in corr.head(6).items():
        print(f"      {k:<22} {v:+.4f}")
    worst = float(np.abs(corr).max())

    cv = canary(telemetry, df)
    cv_corr = float(cv.corr(df["T90_ms"]))
    print(f"\n    canary (labeling.py own label_event - i.e. the label itself)")
    print(f"      f_LEAK_t90_from_future  {cv_corr:+.4f}"
          f"   -> would be {'FLAGGED' if abs(cv_corr) > MAX_FEAT_CORR else 'MISSED'}")
    print(f"\n    GATE  max |r| <= {MAX_FEAT_CORR:.2f}  ->  "
          f"{'PASS' if worst <= MAX_FEAT_CORR else 'FAIL'}   ({worst:.4f})")
    g3d = worst <= MAX_FEAT_CORR

    # ---- [3e] is there anything here to learn? ----
    print("\n" + "-" * 76)
    print("  [3e]  Learnable signal, leave-one-session-out  (diagnostic)")
    print("-" * 76)
    try:
        from sklearn.linear_model import Ridge
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

        Xv = df[feats].to_numpy(dtype=float)
        yv = df["T90_ms"].to_numpy(dtype=float)
        groups = df["session_id"].to_numpy()
        logo = LeaveOneGroupOut()

        def r2_mae(pred):
            ss_res = float(((yv - pred) ** 2).sum())
            ss_tot = float(((yv - yv.mean()) ** 2).sum())
            return 1 - ss_res / ss_tot, float(np.mean(np.abs(yv - pred)))

        # baseline: predict the training-fold mean, scored the same way
        base = np.empty_like(yv)
        for tr, te in logo.split(Xv, yv, groups):
            base[te] = yv[tr].mean()

        models = {
            "mean of training fold": base,
            "ridge": cross_val_predict(
                make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
                Xv, yv, groups=groups, cv=logo),
            "gradient boosting": cross_val_predict(
                GradientBoostingRegressor(random_state=0, max_depth=3,
                                          n_estimators=200),
                Xv, yv, groups=groups, cv=logo),
        }
        print(f"    {'model':<26}{'R2':>9}{'MAE (ms)':>11}")
        for k, pred in models.items():
            r2, mae = r2_mae(pred)
            print(f"    {k:<26}{r2:>9.3f}{mae:>11.1f}")
        print("\n    This is a diagnostic, not a gate - Phase 5 owns the models.")
        print("    It is here because a dataset nobody can learn from is a")
        print("    dataset defect, and the original project never checked.")
    except ImportError:
        print("    scikit-learn not available - skipped")

    # ---- group structure, for Phase 4 ----
    print("\n" + "-" * 76)
    print("  Group structure (Phase 4 will split on these)")
    print("-" * 76)
    per = df.groupby("session_id").size()
    print(f"    events per session : min {per.min()}  median "
          f"{int(per.median())}  max {per.max()}")
    print(f"    each session has its own turbo, so a session is the natural")
    print(f"    held-out group - splitting on rows would leak turbo identity.")

    # ---- figure ----
    os.makedirs("reports", exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle("Phase 3 - one row per event, strictly causal features",
                 fontsize=12, fontweight="bold")

    a = ax[0]
    top = corr.head(12)[::-1]
    a.barh(range(len(top)), top.values,
           color=["#2e7d32" if v > 0 else "#c62828" for v in top.values])
    a.set_yticks(range(len(top)))
    a.set_yticklabels(top.index, fontsize=8)
    a.axvline(0, color="k", lw=.8)
    a.set_xlim(-1, 1)
    a.set_title("feature vs target correlation")
    a.grid(alpha=.3, axis="x")

    a = ax[1]
    a.hist(df["T90_ms"], bins=50, color="#1565c0", alpha=.85)
    a.set_title(f"target: no zero class   n = {len(df):,}")
    a.set_xlabel("T90 (ms)")
    a.set_ylabel("events")
    a.grid(alpha=.3)

    a = ax[2]
    a.bar(per.index, per.values, color="#6a1b9a", alpha=.85)
    a.set_title("events per session (the held-out group)")
    a.set_xlabel("session_id")
    a.set_ylabel("events")
    a.grid(alpha=.3, axis="y")

    plt.tight_layout()
    plt.savefig("reports/phase3_dataset.png", dpi=130, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 76)
    print(f"  [3a] no feature reads past its horizon   "
          f"{'PASS' if g3a else 'FAIL'}")
    print(f"  [3b] no zero class                       "
          f"{'PASS' if g3b else 'FAIL'}   ({zeros} zeros)")
    print(f"  [3c] <= {MAX_FEATURES} features, finite, enough rows  "
          f"{'PASS' if g3c else 'FAIL'}   ({len(feats)} features, "
          f"{len(df) / max(len(feats), 1):.1f} rows each)")
    print(f"  [3d] no feature is the target in disguise "
          f"{'PASS' if g3d else 'FAIL'}   (max |r| {worst:.3f})")
    print(f"\n  figure -> reports/phase3_dataset.png")
    print("=" * 76)
    return 0 if (g3a and g3b and g3c and g3d) else 1


if __name__ == "__main__":
    sys.exit(main())
