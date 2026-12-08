"""
==============================================================================
  PHASE 1 ACCEPTANCE CHECK
==============================================================================
  Phase 1 of the rebuild has two numeric gates. This script is the gate.

    [1a/1b]  corr(measured_T90, true_T90) > 0.80
             The labeller must actually recover the lag the simulator
             produced.  The labeller this replaces scored r = +0.11.

    [1d]     std(true_T90_ms) > 150 ms
             The simulated lag must genuinely vary.  The previous generator
             produced 587 +/- 12 ms - a near-constant, so a model could score
             well while having learned nothing.

  The correlation gate is checked TWICE: once on all events, and once with the
  extreme-lag tail removed.  That second check is not decoration.  An earlier
  revision of the labeller scored Pearson 0.828 overall but only 0.747 once
  four high-leverage points were dropped - it passed the gate solely because
  of those four events.  Reporting a single correlation without a leverage
  check is the same class of mistake as reporting R2 without a baseline, which
  is what hid the original defect for months.

  The LEGACY +8 kPa rule is run at the same event indices, so the comparison
  isolates the labelling rule from the detection rule (detection is Phase 2).

  Usage:  python validate_phase1.py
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

DT            = 0.01
LEGACY_RISE   = 8.0     # the +8 kPa rule from main_ml.py
LEGACY_WINDOW = 120     # samples, as in turbo_lag_v5.py

CORR_GATE  = 0.80
STD_GATE   = 150.0
# A plain std is carried by a long tail.  The first version of [1d] passed at
# std = 516 ms while the middle 50% of events spanned only 160 ms - the same
# leverage trap that was caught for the correlation, hiding in the target.
# A spread that a handful of events can manufacture is not a spread.
IQR_GATE   = 200.0
TRIM_GATE  = 100.0   # std after dropping the top 5%
BULK_LIMIT = 1500.0     # events above this are the long tail


def legacy_label(boost, i0, rise=LEGACY_RISE, window=LEGACY_WINDOW):
    """The old rule: time until boost first rises `rise` kPa. 0 if never."""
    n = boost.size
    b0 = boost[i0]
    for j in range(i0 + 1, min(i0 + window, n)):
        if boost[j] > b0 + rise:
            return (j - i0) * DT * 1000.0
    return 0.0


def stats(x, y):
    """Pearson, Spearman, MAE for two aligned series."""
    if len(x) < 5:
        return float("nan"), float("nan"), float("nan")
    return (x.corr(y), x.corr(y, method="spearman"),
            float(np.mean(np.abs(x - y))))


def main():
    for f in ("engine_telemetry.csv", "ground_truth.csv", "labels.csv"):
        if not os.path.exists(f):
            sys.exit(f"missing {f} - run generate_data_v3.py then labeling.py first")

    telemetry = pd.read_csv("engine_telemetry.csv")
    truth     = pd.read_csv("ground_truth.csv")
    labels    = pd.read_csv("labels.csv")

    keep = [c for c in ("event_id", "status", "T90_ms", "T90_fopdt_ms",
                        "L_ms", "tau_ms", "fit_r2", "fopdt_status")
            if c in labels.columns]
    df = truth.merge(labels[keep], on="event_id", how="left")

    # legacy rule at the SAME events, so only the labelling rule differs
    legacy = {}
    for sid, grp in telemetry.groupby("session_id", sort=True):
        boost = _interp_nan(grp["Boost"].to_numpy(dtype=float))
        for ev in truth[truth["session_id"] == sid].itertuples():
            legacy[ev.event_id] = legacy_label(boost, int(ev.tip_in_index))
    df["legacy_ms"] = df["event_id"].map(legacy)

    ok   = df[df["status"] == "ok"].copy()
    bulk = ok[ok["true_T90_ms"] < BULK_LIMIT]

    print("=" * 76)
    print("  PHASE 1 ACCEPTANCE CHECK")
    print("=" * 76)
    print(f"  sessions                : {truth['session_id'].nunique()}")
    print(f"  tip-in events (oracle)  : {len(truth):,}")
    print(f"  usable after labelling  : {len(ok):,}  "
          f"({len(ok) / max(len(df), 1) * 100:.1f}%)")

    # ── GATE 1d ─────────────────────────────────────────────────────────
    tt = truth["true_T90_ms"]
    std_true = float(tt.std())
    iqr_true = float(tt.quantile(0.75) - tt.quantile(0.25))
    trim_true = float(tt[tt < tt.quantile(0.95)].std())
    g1d = (std_true > STD_GATE and iqr_true > IQR_GATE
           and trim_true > TRIM_GATE)
    print("\n" + "-" * 76)
    print("  [1d]  Does the simulated lag actually vary?")
    print("-" * 76)
    print(f"    true_T90_ms   mean {truth['true_T90_ms'].mean():7.1f} ms"
          f"   std {std_true:6.1f} ms"
          f"   range {truth['true_T90_ms'].min():.0f}-{truth['true_T90_ms'].max():.0f} ms")
    print(f"    previous generator      587.0 ms   std   12.2 ms")
    print(f"    robust spread  IQR {iqr_true:6.1f} ms   "
          f"std excluding top 5% {trim_true:6.1f} ms")
    print(f"    GATE  std > {STD_GATE:.0f}  AND  IQR > {IQR_GATE:.0f}"
          f"  AND  trimmed std > {TRIM_GATE:.0f}  ->  "
          f"{'PASS' if g1d else 'FAIL'}")
    if not g1d:
        print("    The lag varies, but almost all of that variation is a thin")
        print("    tail.  Check that the lag law is not being clipped and that")
        print("    engine speed does not snap to target after every tip-in.")

    # ── GATE 1a/1b ──────────────────────────────────────────────────────
    p_new,  s_new,  m_new  = stats(ok["T90_ms"], ok["true_T90_ms"])
    p_bulk, s_bulk, m_bulk = stats(bulk["T90_ms"], bulk["true_T90_ms"])

    leg = df[df["legacy_ms"] > 0]
    p_old, s_old, _ = stats(leg["legacy_ms"], leg["true_T90_ms"])

    print("\n" + "-" * 76)
    print("  [1a/1b]  Does the measured label recover the true lag?")
    print("-" * 76)
    print(f"    {'':<32}{'Pearson':>10}{'Spearman':>11}{'MAE (ms)':>11}{'n':>8}")
    print(f"    {'T90 measured  (primary)':<32}{p_new:>10.4f}{s_new:>11.4f}"
          f"{m_new:>11.1f}{len(ok):>8,}")
    if "T90_fopdt_ms" in ok.columns:
        g = ok[ok["fopdt_status"] == "ok"]
        p_f, s_f, m_f = stats(g["T90_fopdt_ms"], g["true_T90_ms"])
        print(f"    {'T90 from FOPDT fit (secondary)':<32}{p_f:>10.4f}{s_f:>11.4f}"
              f"{m_f:>11.1f}{len(g):>8,}")
    print(f"    {'+8 kPa rule (legacy)':<32}{p_old:>10.4f}{s_old:>11.4f}"
          f"{'-':>11}{len(leg):>8,}")

    print(f"\n    legacy label  mean {leg['legacy_ms'].mean():7.1f} ms "
          f"vs true {leg['true_T90_ms'].mean():7.1f} ms  "
          f"({leg['true_T90_ms'].mean() / max(leg['legacy_ms'].mean(), 1e-9):.1f}x under-read)")

    # ── leverage / robustness ───────────────────────────────────────────
    print("\n" + "-" * 76)
    print("  Leverage check - is the correlation carried by a few points?")
    print("-" * 76)
    print(f"    all events                      Pearson {p_new:+.4f}   n={len(ok):,}")
    print(f"    tail removed (true T90 < {BULK_LIMIT:.0f} ms) Pearson {p_bulk:+.4f}   "
          f"n={len(bulk):,}   ({len(ok) - len(bulk)} dropped)")
    print(f"    Spearman is leverage-free       {s_new:+.4f} all / {s_bulk:+.4f} bulk")
    print(f"\n    variance ratio std(fit)/std(true) = "
          f"{ok['T90_ms'].std() / ok['true_T90_ms'].std():.2f}   (1.00 = no compression)")
    print(f"    bias  mean(measured - true)       = "
          f"{(ok['T90_ms'] - ok['true_T90_ms']).mean():+.1f} ms")

    g1ab = (p_new > CORR_GATE) and (p_bulk > CORR_GATE)
    print(f"\n    GATE  Pearson > {CORR_GATE:.2f} on BOTH  ->  "
          f"{'PASS' if g1ab else 'FAIL'}")

    # ── component recovery ──────────────────────────────────────────────
    if "L_ms" in ok.columns:
        g = ok[ok["fopdt_status"] == "ok"]
        print("\n" + "-" * 76)
        print("  Component recovery  (relevant to Phase 3)")
        print("-" * 76)
        print(f"    corr(L_fit,   true_delay_ms) = {g['L_ms'].corr(g['true_delay_ms']):+.4f}")
        print(f"    corr(tau_fit, true_tau_ms)   = {g['tau_ms'].corr(g['true_tau_ms']):+.4f}")
        print(f"    corr(L_fit,   true_tau_ms)   = {g['L_ms'].corr(g['true_tau_ms']):+.4f}"
              f"   <- cross-talk")
        print("    The L/tau split is NOT reliably identifiable from one noisy")
        print("    step. Treat T90 as the target; L and tau are diagnostics only.")

    # ── per session ─────────────────────────────────────────────────────
    print("\n" + "-" * 76)
    print("  Per-session (each session has its own turbo)")
    print("-" * 76)
    print(f"    {'sid':>4}{'n':>7}{'true T90':>11}{'measured':>11}{'corr':>9}{'MAE':>9}")
    for sid, g in ok.groupby("session_id"):
        c = g["T90_ms"].corr(g["true_T90_ms"]) if len(g) > 2 else float("nan")
        mae = float(np.mean(np.abs(g["T90_ms"] - g["true_T90_ms"])))
        print(f"    {sid:>4}{len(g):>7}{g['true_T90_ms'].mean():>11.1f}"
              f"{g['T90_ms'].mean():>11.1f}{c:>9.3f}{mae:>9.1f}")

    # ── figure ──────────────────────────────────────────────────────────
    os.makedirs("reports", exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle("Phase 1 - label quality against simulator ground truth",
                 fontsize=13, fontweight="bold")

    a = ax[0, 0]
    a.scatter(ok["true_T90_ms"], ok["T90_ms"], s=12, alpha=.45, color="#2e7d32")
    lim = [0, max(ok["true_T90_ms"].max(), ok["T90_ms"].max()) * 1.05]
    a.plot(lim, lim, "r--", lw=1.1, label="perfect")
    a.set_xlim(lim); a.set_ylim(lim)
    a.set_title(f"NEW: measured T90   r = {p_new:.3f}  (bulk {p_bulk:.3f})")
    a.set_xlabel("true T90 (ms)"); a.set_ylabel("measured T90 (ms)")
    a.legend(fontsize=8); a.grid(alpha=.3)

    a = ax[0, 1]
    a.scatter(leg["true_T90_ms"], leg["legacy_ms"], s=12, alpha=.45, color="#c62828")
    a.set_title(f"LEGACY: +8 kPa rule   r = {p_old:.3f}")
    a.set_xlabel("true T90 (ms)"); a.set_ylabel("legacy label (ms)")
    a.grid(alpha=.3)

    a = ax[1, 0]
    a.hist(truth["true_T90_ms"], bins=60, color="#1565c0", alpha=.85)
    a.axvline(truth["true_T90_ms"].mean(), color="k", ls="--", lw=1,
              label=f"mean {truth['true_T90_ms'].mean():.0f} ms")
    a.set_title(f"true T90 distribution   std = {std_true:.0f} ms   (was 12 ms)")
    a.set_xlabel("true T90 (ms)"); a.set_ylabel("events")
    a.legend(fontsize=8); a.grid(alpha=.3)

    a = ax[1, 1]
    err = ok["T90_ms"] - ok["true_T90_ms"]
    a.hist(err, bins=50, color="#ef6c00", alpha=.85)
    a.axvline(0, color="k", ls="--", lw=1)
    a.axvline(err.mean(), color="r", lw=1.4, label=f"bias {err.mean():+.1f} ms")
    a.set_title(f"label error   MAE = {m_new:.1f} ms")
    a.set_xlabel("measured - true (ms)"); a.set_ylabel("events")
    a.legend(fontsize=8); a.grid(alpha=.3)

    plt.tight_layout()
    plt.savefig("reports/phase1_labels.png", dpi=130, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 76)
    print(f"  [1d]    lag varies, robustly               "
          f"{'PASS' if g1d else 'FAIL'}"
          f"   (std {std_true:.0f}, IQR {iqr_true:.0f}, trimmed {trim_true:.0f})")
    print(f"  [1a/1b] corr(measured, true) > {CORR_GATE:.2f}    "
          f"{'PASS' if g1ab else 'FAIL'}   (all and tail-removed)")
    print(f"\n  figure -> reports/phase1_labels.png")
    print("=" * 76)
    return 0 if (g1d and g1ab) else 1


if __name__ == "__main__":
    sys.exit(main())
