"""
==============================================================================
  PHASE 2 ACCEPTANCE CHECK
==============================================================================
  Scores the tip-in detector against every ramp the generator actually wrote,
  and prints the detector it replaces on the same data, so the comparison is a
  measurement rather than a claim.

  GATES
    [2a]  noise-precision >= 0.99, and overall precision >= 0.90.
          Two gates because there are two different errors.  Firing on sensor
          noise is a defect - it is what made the legacy detector useless.
          Firing on a real 17-point throttle step is a boundary case of the
          20-point *definition*, which is a choice, not a law; it is reported
          and bounded, but it is not the same failure.  Reporting one blended
          precision would hide which of the two is happening.
    [2b]  recall    >= 0.95     (it finds the tip-ins that are there)
    [2c]  median |index error| <= 5 samples (50 ms)
          The index is where labeling.py starts measuring T90, so error here
          is not a detection nicety - it becomes bias in the label.
    [2d]  end-to-end corr(label, true) >= 0.80, with the detector in the loop
          Phase 1 measured the labeller on events the simulator handed it.
          That is not the deployable path.  [2d] runs detector -> labeller with
          no oracle consulted anywhere, which is what a real log would get.

  A detection that matches no tip-in is NOT automatically a false alarm.
  ramps.csv records sub-threshold rises too, and firing on an 18-point ramp is
  a different mistake from firing on sensor noise during cruise.  They are
  counted separately and precision is reported both ways.

  Usage:  python validate_phase2.py
==============================================================================
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from detection import detect_tip_ins, detect_legacy
from labeling import _interp_nan

MATCH_TOL = 25      # samples; a detection this close counts as the same event
PREC_GATE  = 0.90    # overall, near-miss band included
NOISE_GATE = 0.99    # excluding the near-miss band: fired on nothing real
REC_GATE  = 0.95
IDX_GATE  = 5       # samples
E2E_GATE  = 0.80    # end-to-end correlation with the detector in the loop


def match(truth_idx, det_idx, tol=MATCH_TOL):
    """Greedy one-to-one matching, nearest pair first."""
    cand = sorted(
        (abs(d - t), ti, di)
        for ti, t in enumerate(truth_idx)
        for di, d in enumerate(det_idx)
        if abs(d - t) <= tol
    )
    pairs, taken_t, taken_d = [], set(), set()
    for _dist, ti, di in cand:
        if ti in taken_t or di in taken_d:
            continue
        taken_t.add(ti)
        taken_d.add(di)
        pairs.append((truth_idx[ti], det_idx[di]))
    missed = [t for i, t in enumerate(truth_idx) if i not in taken_t]
    extra = [d for i, d in enumerate(det_idx) if i not in taken_d]
    return pairs, missed, extra


def score(telemetry, ramps, detector, name):
    """Run `detector` over every session and score it."""
    tp = fn = 0
    near, spurious, errs = [], [], []

    for sid, grp in telemetry.groupby("session_id", sort=True):
        thr = _interp_nan(grp["Throttle"].to_numpy(dtype=float))
        bst = _interp_nan(grp["Boost"].to_numpy(dtype=float))
        det = detector(thr, bst)

        r = ramps[ramps.session_id == sid]
        truth = r[r.is_tipin].ramp_index.tolist()
        soft = np.array(r[(~r.is_tipin) & (r.step_pct > 0)].ramp_index.tolist())

        pairs, missed, extra = match(truth, det)
        tp += len(pairs)
        fn += len(missed)
        errs += [d - t for t, d in pairs]

        for d in extra:
            if soft.size and np.min(np.abs(soft - d)) <= MATCH_TOL:
                near.append(d)
            else:
                spurious.append(d)

    fp = len(near) + len(spurious)
    errs = np.array(errs) if errs else np.array([0])
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return dict(
        name=name, tp=tp, fn=fn, near=len(near), spur=len(spurious),
        precision=prec, recall=rec,
        precision_excl_near=tp / max(tp + len(spurious), 1),
        f1=2 * prec * rec / max(prec + rec, 1e-9),
        med_err=float(np.median(np.abs(errs))),
        mean_err=float(np.mean(errs)), errs=errs,
    )


def main():
    for f in ("engine_telemetry.csv", "ramps.csv"):
        if not os.path.exists(f):
            sys.exit(f"missing {f} - run generate_data_v3.py first")

    telemetry = pd.read_csv("engine_telemetry.csv")
    ramps = pd.read_csv("ramps.csv")

    print("=" * 76)
    print("  PHASE 2 ACCEPTANCE CHECK")
    print("=" * 76)
    print(f"  sessions                  : {telemetry['session_id'].nunique()}")
    print(f"  ramps written by generator: {len(ramps):,}")
    print(f"    qualify as tip-ins (>= 20 pts) : {int(ramps['is_tipin'].sum()):,}")
    print(f"    sub-threshold rises            : "
          f"{int(((~ramps['is_tipin']) & (ramps['step_pct'] > 0)).sum()):,}")
    print(f"    lift-offs (negative step)      : "
          f"{int((ramps['step_pct'] <= 0).sum()):,}")

    new = score(telemetry, ramps, lambda t, b: detect_tip_ins(t),
                "cumulative rise (new)")
    old = score(telemetry, ramps, lambda t, b: detect_legacy(t, b),
                "dThrottle pct-95 (legacy)")

    print("\n" + "-" * 76)
    print("  [2a/2b]  Detection quality")
    print("-" * 76)
    print(f"    {'detector':<28}{'TP':>7}{'FN':>7}{'FP':>8}"
          f"{'prec':>9}{'recall':>9}{'F1':>8}")
    for r in (new, old):
        print(f"    {r['name']:<28}{r['tp']:>7,}{r['fn']:>7,}"
              f"{r['near'] + r['spur']:>8,}{r['precision']:>9.3f}"
              f"{r['recall']:>9.3f}{r['f1']:>8.3f}")

    print("\n    false alarms, split by what was actually at that index:")
    for r in (new, old):
        print(f"      {r['name']:<28} real-but-small ramp {r['near']:>6,}"
              f"   nothing there {r['spur']:>6,}"
              f"   (prec. excl. near-miss {r['precision_excl_near']:.3f})")

    print("\n" + "-" * 76)
    print("  [2c]  Index accuracy  (this becomes bias in the T90 label)")
    print("-" * 76)
    for r in (new, old):
        print(f"    {r['name']:<28} median |err| {r['med_err']:>5.1f} samples"
              f"   mean {r['mean_err']:>+6.1f}"
              f"   p90 {np.percentile(np.abs(r['errs']), 90):>5.1f}"
              f"   = {r['med_err'] * 10:.0f} ms")

    g2a = (new["precision_excl_near"] >= NOISE_GATE
           and new["precision"] >= PREC_GATE)
    g2b = new["recall"] >= REC_GATE
    g2c = new["med_err"] <= IDX_GATE

    # ---- [2d] end-to-end, no oracle in the loop ----
    g2d, e2e = None, None
    if os.path.exists("labels_detected.csv") and os.path.exists("ground_truth.csv"):
        lab = pd.read_csv("labels_detected.csv")
        det = pd.read_csv("events_detected.csv")[["event_id", "session_id",
                                                  "tip_in_index"]]
        truth = pd.read_csv("ground_truth.csv")
        lab = lab.merge(det, on="event_id", suffixes=("", "_d"))
        lab = lab[lab["status"] == "ok"]

        rows = []
        for sid, g in lab.groupby("session_id"):
            t = truth[truth.session_id == sid]
            ti = t.tip_in_index.to_numpy()
            for r in g.itertuples():
                if ti.size == 0:
                    continue
                k = int(np.argmin(np.abs(ti - r.tip_in_index)))
                if abs(ti[k] - r.tip_in_index) <= MATCH_TOL:
                    rows.append((r.T90_ms, float(t.true_T90_ms.iloc[k])))
        if len(rows) > 10:
            m = pd.DataFrame(rows, columns=["label", "true"])
            e2e = dict(
                n=len(m), pearson=m.label.corr(m.true),
                spearman=m.label.corr(m.true, method="spearman"),
                mae=float(np.mean(np.abs(m.label - m.true))),
                bias=float(np.mean(m.label - m.true)),
                unmatched=int((lab["status"] == "ok").sum()) - len(m),
            )
            e2e["bulk"] = m[m["true"] < 1500].label.corr(m[m["true"] < 1500].true)
            g2d = e2e["pearson"] >= E2E_GATE and e2e["bulk"] >= E2E_GATE

            print("\n" + "-" * 76)
            print("  [2d]  End-to-end: detector -> labeller, no oracle in the loop")
            print("-" * 76)
            print(f"    labelled events matched to an oracle event : {e2e['n']:,}")
            print(f"    labelled events with no oracle counterpart : "
                  f"{e2e['unmatched']:,}   (sub-threshold ramps the oracle "
                  f"never measured)")
            print(f"    Pearson {e2e['pearson']:+.4f}   "
                  f"bulk {e2e['bulk']:+.4f}   "
                  f"Spearman {e2e['spearman']:+.4f}")
            print(f"    MAE {e2e['mae']:.1f} ms     bias {e2e['bias']:+.1f} ms")
            print(f"\n    GATE  Pearson >= {E2E_GATE:.2f} on both  ->  "
                  f"{'PASS' if g2d else 'FAIL'}")
    else:
        print("\n  [2d] skipped - run: python labeling.py --detected")

    # ---- figure ----
    os.makedirs("reports", exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    fig.suptitle("Phase 2 - tip-in detection against the generator's ramp manifest",
                 fontsize=12, fontweight="bold")

    a = ax[0]
    x = np.arange(3)
    w = 0.36
    vnew = [new["precision"], new["recall"], new["f1"]]
    vold = [old["precision"], old["recall"], old["f1"]]
    a.bar(x - w / 2, vnew, w, label="cumulative rise", color="#2e7d32")
    a.bar(x + w / 2, vold, w, label="dThrottle pct-95", color="#c62828")
    a.set_xticks(x)
    a.set_xticklabels(["precision", "recall", "F1"])
    a.set_ylim(0, 1.12)
    a.set_title("detector quality")
    a.legend(fontsize=8)
    a.grid(alpha=.3, axis="y")
    for xi, v in list(zip(x - w / 2, vnew)) + list(zip(x + w / 2, vold)):
        a.text(xi, v + .02, f"{v:.2f}", ha="center", fontsize=8)

    a = ax[1]
    a.hist(new["errs"], bins=np.arange(-MATCH_TOL, MATCH_TOL + 2) - .5,
           color="#2e7d32", alpha=.85)
    a.axvline(0, color="k", ls="--", lw=1)
    a.set_title(f"index error, new   median |e| = {new['med_err']:.1f} samples")
    a.set_xlabel("detected - true (samples, 10 ms each)")
    a.set_ylabel("events")
    a.grid(alpha=.3)

    a = ax[2]
    thr = _interp_nan(telemetry[telemetry.session_id == 0]["Throttle"]
                      .to_numpy(dtype=float))
    lo, hi = 1100, 2000
    a.plot(np.arange(lo, hi) * 0.01, thr[lo:hi], lw=.8, color="#444")
    r0 = ramps[(ramps.session_id == 0) & ramps.is_tipin]
    for i in r0[(r0.ramp_index >= lo) & (r0.ramp_index < hi)].ramp_index:
        a.axvline(i * 0.01, color="#2e7d32", lw=1.8, alpha=.85)
    for i in detect_tip_ins(thr):
        if lo <= i < hi:
            a.axvline(i * 0.01, color="#1565c0", ls=":", lw=1.8)
    a.set_title("session 0: true tip-in (green) vs detected (blue dotted)")
    a.set_xlabel("time (s)")
    a.set_ylabel("throttle (%)")
    a.grid(alpha=.3)

    plt.tight_layout()
    plt.savefig("reports/phase2_detection.png", dpi=130, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 76)
    print(f"  [2a] noise-prec >= {NOISE_GATE:.2f}, prec >= {PREC_GATE:.2f}  "
          f"{'PASS' if g2a else 'FAIL'}   "
          f"({new['precision_excl_near']:.3f} / {new['precision']:.3f})")
    print(f"  [2b] recall    >= {REC_GATE:.2f}        "
          f"{'PASS' if g2b else 'FAIL'}   ({new['recall']:.3f})")
    print(f"  [2c] median |index err| <= {IDX_GATE}   "
          f"{'PASS' if g2c else 'FAIL'}   ({new['med_err']:.1f} samples)")
    if g2d is not None:
        print(f"  [2d] end-to-end corr >= {E2E_GATE:.2f}   "
              f"{'PASS' if g2d else 'FAIL'}   ({e2e['pearson']:.3f} / "
              f"{e2e['bulk']:.3f} bulk)")
    print(f"\n  figure -> reports/phase2_detection.png")
    print("=" * 76)
    return 0 if (g2a and g2b and g2c and g2d is not False) else 1


if __name__ == "__main__":
    sys.exit(main())
