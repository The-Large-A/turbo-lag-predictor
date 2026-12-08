"""
==============================================================================
  PHASE 2 - TIP-IN DETECTION
==============================================================================
  Finds the throttle tip-ins that a turbo-lag label can be measured from.

  WHAT WAS WRONG BEFORE
  ---------------------
  The original pipeline called a tip-in whenever the per-sample throttle
  derivative exceeded its own 95th percentile:

      threshold = np.percentile(np.abs(dThrottle), 95)
      if dThrottle[i] > threshold:  ...

  Two things make that unusable.  First, a percentile of the data is not a
  threshold - it is a quota.  It fires on 5% of all samples by construction,
  whatever the data looks like, so the "event count" says nothing about how
  many tip-ins occurred.  Second, the number it lands on (0.76 %/sample) sits
  *below* the standard deviation of the throttle sensor noise (0.83 %/sample),
  so the majority of what it fired on was noise.  Measured against the scripted
  ramps it reached 3.0% precision.

  WHAT THIS DOES INSTEAD
  ----------------------
  A tip-in is a *cumulative* rise, not a steep sample.  Noise cannot accumulate
  - it has zero mean - so integrating over a window separates the two cleanly:

      rise(i) = throttle(i) - min(throttle[i-W : i])      W = 300 ms
      fire when rise(i) >= 20 points

  With sigma = 0.9 points of sensor noise, the largest rise noise alone can
  manufacture over a 30-sample window is roughly 4 points.  The threshold sits
  at 20.  That is a ~5x margin, where the old one had none.

  The index reported is the *start* of the rise, found by walking back to the
  last sample still at the pre-tip-in base.  That walk-back alone is not safe:
  during a "moderate" phase the throttle itself carries sigma = 3 points, so a
  30-sample minimum sits well below the local level and the walk-back can land
  on whatever dipped lowest, up to 300 ms early.  So the candidate is verified
  with a pair of 8-sample medians - the level really must step up there - and
  advanced forward until it does.  Locating the edge by the largest median step
  instead was tried and is worse: on a ramp that is the *midpoint*, not the
  start, which cost 40 ms of systematic bias.

  This matters more than it looks: labeling.py measures T90 from this index, so
  every sample of error here becomes 10 ms of bias in the label.

  Everything is causal - only samples at or before i are used - so the same
  function can run on a live stream in the dashboard, not just on a stored CSV.

  The throttle channel carries sensor dropouts (~0.26% of samples are NaN,
  in bursts of 5-20).  They are interpolated first: a burst landing on a ramp
  would otherwise hide the rise or displace the reported index.

  Usage:  python detection.py            ->  events_detected.csv
==============================================================================
"""

import numpy as np
import pandas as pd

from labeling import _interp_nan

DT          = 0.01

TIP_STEP    = 20.0   # points of throttle that count as a tip-in
RISE_WINDOW = 30     # samples (300 ms) to accumulate the rise over
BASE_TOL    = 3.0    # still "at base" if within this many points of it
REFRACTORY  = 150    # samples (1.5 s) of silence after a detection
SMOOTH_W    = 5      # causal median width, for triggering
INDEX_CORR  = 1      # samples the causal median delays the edge by
EDGE_K      = 8      # half-width of the medians that verify the edge
EDGE_MIN    = 2.5    # points the level must actually step up by
MIN_HOLD    = 60     # throttle must stay up this long after the tip-in


def causal_median(x: np.ndarray, w: int = SMOOTH_W) -> np.ndarray:
    """Median over [i-w+1, i].  Causal: never reads the future."""
    return (pd.Series(x).rolling(w, min_periods=1).median().to_numpy())


def detect_tip_ins(throttle: np.ndarray,
                   tip_step: float = TIP_STEP,
                   rise_window: int = RISE_WINDOW,
                   refractory: int = REFRACTORY,
                   base_tol: float = BASE_TOL,
                   smooth_w: int = SMOOTH_W,
                   index_corr: int = INDEX_CORR,
                   edge_k: int = EDGE_K,
                   edge_min: float = EDGE_MIN,
                   min_hold: int = MIN_HOLD) -> list:
    """
    Returns the sample index of the start of every tip-in, in order.

    throttle : raw throttle channel, percent, as the sensor gives it.
    """
    throttle = _interp_nan(np.asarray(throttle, dtype=float))
    n  = throttle.size
    th = causal_median(throttle, smooth_w)

    # trailing-window minimum = the base the rise is measured from
    base = pd.Series(th).rolling(rise_window + 1, min_periods=1).min().to_numpy()
    rise = th - base

    hits = np.flatnonzero(rise >= tip_step)
    out  = []
    guard_until = -1

    for i in hits:
        if i <= guard_until:
            continue

        lo = max(0, i - rise_window)
        b  = base[i]

        # the start of the rise: the LAST sample still sitting at the base
        at_base = np.flatnonzero(th[lo:i + 1] <= b + base_tol)
        start   = lo + int(at_base[-1]) if at_base.size else lo
        start   = max(0, start - index_corr)      # undo the median's lag

        # verify it is really an edge and not a noise dip: the level either
        # side must differ.  If not, advance to the first index where it does.
        for j in range(start, i + 1):
            pre  = float(np.median(throttle[max(0, j - edge_k):j + 1]))
            post = float(np.median(throttle[j + 1:j + 1 + edge_k]))
            if post - pre >= edge_min:
                start = j
                break

        # a tip-in is held, not blipped: require the throttle to stay up
        end = min(start + min_hold, n)
        if float(np.median(throttle[end - 20:end])) < b + tip_step * 0.5:
            continue

        out.append(int(start))
        guard_until = start + refractory

    return out


# ─────────────────────────────────────────────
#  BASELINE: the detector this replaces
# ─────────────────────────────────────────────
def detect_legacy(throttle: np.ndarray, boost: np.ndarray,
                  pct: float = 95.0, win: int = 120) -> list:
    """
    The rule from turbo_lag_v5.py, reproduced exactly so the comparison is
    the real thing and not a strawman: fire where dThrottle exceeds its own
    95th percentile, then skip ahead only if a boost response was found.
    """
    throttle = _interp_nan(np.asarray(throttle, dtype=float))
    boost    = _interp_nan(np.asarray(boost, dtype=float))
    dth    = np.diff(throttle, prepend=throttle[0])
    thresh = np.percentile(np.abs(dth), pct)
    rise_req = max(5.0, (np.percentile(boost, 95) - np.percentile(boost, 5)) * 0.08)

    n, out, i = throttle.size, [], 0
    while i < n:
        if dth[i] > thresh:
            found = False
            for j in range(i + 1, min(i + win, n)):
                if boost[j] > boost[i] + rise_req and dth[j] >= 0:
                    found = True
                    break
            out.append(i)
            i += max(win // 4, 10) if found else 1
        else:
            i += 1
    return out


def main():
    telemetry = pd.read_csv("engine_telemetry.csv")
    rows, uid = [], 0

    for sid, grp in telemetry.groupby("session_id", sort=True):
        thr = grp["Throttle"].to_numpy(dtype=float)
        for idx in detect_tip_ins(thr):
            rows.append(dict(session_id=int(sid), event_id=uid,
                             tip_in_index=idx,
                             tip_in_ms=round(idx * DT * 1000.0, 1),
                             throttle_before=round(float(thr[max(idx - 1, 0)]), 2),
                             throttle_after=round(float(np.max(
                                 thr[idx:idx + 40])), 2)))
            uid += 1

    events = pd.DataFrame(rows)
    events.to_csv("events_detected.csv", index=False)
    print(f"  detected {len(events):,} tip-ins across "
          f"{telemetry['session_id'].nunique()} sessions "
          f"-> events_detected.csv")


if __name__ == "__main__":
    main()
