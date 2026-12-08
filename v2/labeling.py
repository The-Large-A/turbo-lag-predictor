"""
==============================================================================
  TURBO LAG LABELLING
==============================================================================
  Replaces the threshold-crossing labeller used in main_ml.py and
  turbo_lag_v5.py:

      for j in range(i, i + window):
          if boost[j] > boost[i] + 8:        # <- met by sensor noise alone
              lag[i] = ts[j] - ts[i]         #    in 5% of ALL rows
              break

  That rule measured the waiting time until the next noise spike, not a turbo
  response.  It correlated with the simulator's own ground truth at r = +0.11
  (Spearman +0.34), under-read the real lag by 2x, and was quantised to the
  10 ms sample period.  Everything downstream inherited the defect.

  WHAT THIS DOES INSTEAD
  ----------------------
  PRIMARY LABEL - T90, measured directly.
      Smooth the boost channel just enough to suppress sensor noise, establish
      the pre-event level b0 and the post-event plateau, then take the first
      crossing of b0 + 0.9*(plateau - b0).  T90 is the time from the throttle
      step to that crossing, so it INCLUDES the dead time.

  SECONDARY - a first-order-plus-dead-time (FOPDT) fit.
      b(t) = b0 + K * (1 - exp(-(t - L)/tau))   for t >= L

      This supplies the two physical components, L (dead time) and tau (spool
      time constant), and a goodness-of-fit used to reject malformed events.

  WHY BOTH, AND WHY T90 IS THE PRIMARY
  ------------------------------------
  Measured against the simulator's ground truth over 407 events:

                          Pearson   Spearman   MAE      std ratio   bias
      T90, measured        +0.962     +0.897   44.5 ms    1.00     +3.6 ms
      T90 from FOPDT fit   +0.828     +0.804   81.1 ms    0.62    +12.4 ms
      legacy +8 kPa rule   +0.113     +0.343      -          -         -

  The parametric fit is biased low because a real turbo's time constant is not
  constant - it shortens as the shaft spools up - so a single-tau model cannot
  represent the response and compresses its spread (std ratio 0.62).  The
  direct measurement makes no such assumption and is essentially unbiased.

  A WORD ON CIRCULARITY
  ---------------------
  The oracle in generate_data_v3.py applies the same DEFINITION of T90, but to
  the noise-free boost trace, which no model ever sees.  This file applies it
  to the noisy sensor channel.  So the comparison asks "can the definition be
  recovered through sensor noise", which is the right question, and the code
  here needs no oracle at all - it runs unchanged on real telemetry.

  CAUSALITY
  ---------
  The smoothing here is CENTRED, i.e. non-causal.  That is correct for a
  label: annotating an event offline may look forward in time.  Model FEATURES
  must never do this.  Keep the two apart.

  Usage
  -----
      python labeling.py                      # engine_telemetry.csv + ground_truth.csv
      from labeling import label_events        # for use with a real detector
==============================================================================
"""

import sys
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

SAMPLE_RATE      = 100
DT               = 1.0 / SAMPLE_RATE

PRE_SAMPLES      = 25         # samples before the step, to anchor b0
RESPONSE_WINDOW  = 6.0        # seconds of response to consider, at most
MIN_RISE_KPA     = 6.0        # reject events with no real boost rise
MIN_FIT_R2       = 0.80       # below this the FOPDT components are untrusted
MIN_WINDOW       = 200        # samples; below this the response can't be seen
LIFTOFF_DROP_PCT = 15.0       # throttle fall that ends the usable window
RAMP_IGNORE      = 35         # samples of the ramp itself, never a lift-off
SETTLE_TOL       = 0.10       # median tail drift allowed, as a fraction of rise
SMOOTH_W         = 9          # samples; wider adds crossing bias (measured)
LN10             = float(np.log(10.0))   # T90 = L + ln(10) * tau


# ─────────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────────
def _interp_nan(x):
    """Linear interpolation across sensor dropouts."""
    x = np.asarray(x, dtype=float).copy()
    bad = np.isnan(x)
    if bad.all():
        return x
    if bad.any():
        idx = np.arange(x.size)
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def smooth_boost(x, w=SMOOTH_W):
    """
    Median then mean, both centred: the median kills sensor spikes, the mean
    takes out the remaining jitter.  Centred is deliberate - see the module
    docstring on causality.  w=9 was chosen by measurement: wider windows
    delay the 90% crossing and bias T90 upward (+24 ms at w=15, +70 ms at 41).
    """
    s = pd.Series(np.asarray(x, dtype=float))
    return (s.rolling(w, center=True, min_periods=1).median()
             .rolling(w, center=True, min_periods=1).mean().to_numpy())


def response_window_end(throttle, i0, n, max_samples=None):
    """
    Where the usable response window ends: the moment the driver lifts off.

    Past a lift-off, boost is decaying for reasons that have nothing to do
    with turbo lag, so any plateau measured there is meaningless - it drags
    the apparent steady state down and under-reads the lag.

    Both the simulator's oracle measurement and this labeller call THIS
    function, so the two can never disagree about which samples belong to an
    event.  (The v1 dashboard bug came from exactly that kind of duplicated,
    drifting logic.)
    """
    if max_samples is None:
        max_samples = int(RESPONSE_WINDOW * SAMPLE_RATE)
    end = min(i0 + max_samples, n)
    seg = throttle[i0:end]
    if seg.size < RAMP_IGNORE + 10:
        return end
    hold_level = float(np.max(seg[:min(60, seg.size)]))
    below = np.flatnonzero(seg < hold_level - LIFTOFF_DROP_PCT)
    below = below[below > RAMP_IGNORE]          # the ramp is not a lift-off
    if below.size:
        end = i0 + int(below[0])
    return end


def settled(seg, b0, rise):
    """
    True if boost has levelled off inside the window rather than still
    climbing.  Compares the MEDIAN of two adjacent tail blocks: a peak-to-peak
    test is decided by sensor noise rather than by any real trend, and
    rejected 90% of perfectly good events in testing.
    """
    n = seg.size
    if n < 40 or rise <= 0:
        return False
    a = seg[int(n * 0.60):int(n * 0.80)]
    b = seg[int(n * 0.80):]
    if a.size < 5 or b.size < 5:
        return False
    return abs(float(np.median(b)) - float(np.median(a))) <= SETTLE_TOL * rise


# ─────────────────────────────────────────────
# FOPDT MODEL (secondary: supplies L and tau)
# ─────────────────────────────────────────────
def fopdt(t, b0, K, L, tau):
    """First-order plus dead time step response. t in seconds, 0 at the step."""
    return b0 + K * (1.0 - np.exp(-np.maximum(t - L, 0.0) / tau))


def _fit_fopdt(seg, t, b0_hat, rise_hat):
    p0 = [b0_hat, rise_hat, 0.08, 0.25]
    bounds = (
        [b0_hat - 8.0, MIN_RISE_KPA * 0.5, 0.0,  0.01],
        [b0_hat + 8.0, max(rise_hat * 2.5, MIN_RISE_KPA * 3), 1.50, 3.00],
    )
    p0 = [float(np.clip(v, lo + 1e-6, hi - 1e-6))
          for v, lo, hi in zip(p0, bounds[0], bounds[1])]
    try:
        popt, _ = curve_fit(fopdt, t, seg, p0=p0, bounds=bounds, maxfev=20000)
    except Exception as exc:
        return dict(fopdt_status=f"failed:{type(exc).__name__}")

    b0, K, L, tau = (float(v) for v in popt)
    resid  = seg - fopdt(t, *popt)
    ss_tot = float(np.sum((seg - seg.mean()) ** 2))
    fit_r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else 0.0
    return dict(
        fopdt_status = "ok" if fit_r2 >= MIN_FIT_R2 else "poor_fit",
        L_ms         = round(L * 1000.0, 2),
        tau_ms       = round(tau * 1000.0, 2),
        T90_fopdt_ms = round((L + LN10 * tau) * 1000.0, 1),
        K_kpa        = round(K, 2),
        fit_r2       = round(fit_r2, 4),
    )


# ─────────────────────────────────────────────
# SINGLE EVENT
# ─────────────────────────────────────────────
def label_event(boost_smooth, throttle, i0, boost_raw=None):
    """
    Label one tip-in.  `boost_smooth` is one session's smoothed boost channel,
    `throttle` the same session's throttle, `i0` the first sample of the ramp.

    Returns a dict; status == "ok" means T90_ms is usable.
    """
    n  = boost_smooth.size
    hi = response_window_end(throttle, i0, n)
    if hi - i0 < MIN_WINDOW:
        return dict(status="window_too_short")

    seg = boost_smooth[i0:hi]
    b0 = float(np.median(boost_smooth[max(0, i0 - PRE_SAMPLES):i0 + 1]))
    plateau = float(np.median(seg[int(seg.size * 0.75):]))
    rise = plateau - b0

    if rise < MIN_RISE_KPA:
        return dict(status="no_rise", rise_kpa=round(rise, 2))
    if not settled(seg, b0, rise):
        return dict(status="not_settled", rise_kpa=round(rise, 2))

    hit = np.flatnonzero(seg >= b0 + 0.9 * rise)
    if hit.size == 0:
        return dict(status="no_crossing", rise_kpa=round(rise, 2))

    out = dict(
        status   = "ok",
        T90_ms   = round(float(hit[0]) * DT * 1000.0, 1),
        b0_kpa   = round(b0, 2),
        rise_kpa = round(rise, 2),
    )

    # secondary: FOPDT components, fitted on the RAW trace (the fit does its
    # own noise averaging, and smoothing first would bias tau)
    src = boost_raw if boost_raw is not None else boost_smooth
    lo  = max(0, i0 - PRE_SAMPLES)
    out.update(_fit_fopdt(src[lo:hi],
                          (np.arange(lo, hi) - i0) * DT,
                          b0, rise))
    return out


# ─────────────────────────────────────────────
# WHOLE DATASET
# ─────────────────────────────────────────────
def label_events(telemetry, events, boost_col="Boost"):
    """
    telemetry : DataFrame with session_id, the boost channel and Throttle
    events    : DataFrame with session_id, event_id, tip_in_index
                (tip_in_index is positional WITHIN its session)

    In Phase 1 `events` comes from the simulator's oracle.  In Phase 2 the
    same call takes the output of the real tip-in detector - that is the whole
    point of measuring rather than thresholding: no oracle is required.
    """
    rows = []
    for sid, grp in telemetry.groupby("session_id", sort=True):
        raw      = _interp_nan(grp[boost_col].to_numpy(dtype=float))
        smoothed = smooth_boost(raw)
        throttle = _interp_nan(grp["Throttle"].to_numpy(dtype=float))
        for ev in events[events["session_id"] == sid].itertuples():
            res = label_event(smoothed, throttle, int(ev.tip_in_index),
                              boost_raw=raw)
            rows.append(dict(session_id=sid, event_id=int(ev.event_id),
                             tip_in_index=int(ev.tip_in_index), **res))
    return pd.DataFrame(rows)


def main():
    # --detected labels the events the Phase 2 detector found, instead of the
    # ones the simulator declared.  That is the path that has to work on real
    # data: no oracle is consulted anywhere in it.
    detected = "--detected" in sys.argv
    src = "events_detected.csv" if detected else "ground_truth.csv"
    dst = "labels_detected.csv" if detected else "labels.csv"

    telemetry = pd.read_csv("engine_telemetry.csv")
    events    = pd.read_csv(src)

    print(f"Labelling {len(events):,} events from {src} "
          f"across {telemetry['session_id'].nunique()} sessions ...")
    labels = label_events(telemetry, events)
    labels.to_csv(dst, index=False)

    ok = labels[labels["status"] == "ok"]
    print("\n" + "=" * 68)
    print("  LABELLING RESULT")
    print("=" * 68)
    for k, v in labels["status"].value_counts().items():
        print(f"    {k:<22} {v:>6,}   ({v / len(labels) * 100:5.1f}%)")
    if len(ok):
        print(f"\n    T90_ms  (primary, measured)  mean {ok['T90_ms'].mean():7.1f}"
              f"   std {ok['T90_ms'].std():6.1f}"
              f"   range {ok['T90_ms'].min():.0f}-{ok['T90_ms'].max():.0f}")
        good = ok[ok.get("fopdt_status") == "ok"]
        if len(good):
            print(f"    FOPDT components usable      {len(good):,}/{len(ok):,}"
                  f"   median fit R2 {good['fit_r2'].median():.4f}")
            print(f"      L_ms    mean {good['L_ms'].mean():7.1f}   "
                  f"std {good['L_ms'].std():6.1f}")
            print(f"      tau_ms  mean {good['tau_ms'].mean():7.1f}   "
                  f"std {good['tau_ms'].std():6.1f}")
    print(f"\n  wrote {dst}  ({len(labels):,} rows, {len(ok):,} usable)")


if __name__ == "__main__":
    main()
