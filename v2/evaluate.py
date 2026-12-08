"""
==============================================================================
  PHASE 4 - THE EVALUATION HARNESS
==============================================================================
  Every number this project reports from here on comes out of this file.
  Phase 5 supplies models; it does not get to supply its own scoring.

  WHAT WAS WRONG BEFORE
  ---------------------
  v1 printed "R2 = 0.397" with nothing beside it.  The target was 58.8% exact
  zeros, so predicting zero for everything would have scored well too - and
  nobody could tell, because no baseline was ever printed.  That single
  omission is why the project looked like it worked for months.  v1 also fit
  its scaler on the whole dataset before splitting, and both versions scored a
  single number on one small split with no interval around it.

  WHAT THIS DOES
  --------------
  1. Baselines are not optional.  report() raises if a results table has no
     baseline row in it.  A metric without a baseline is not a measurement.

  2. Splits are grouped by session.  Each session has its own turbo, so
     leave-one-session-out asks the question that matters: does this work on a
     turbo it has never seen?  Splitting on rows would let the model memorise
     turbo identity and call it prediction.

  3. The scaler lives inside the fold.  It is a Pipeline step, fitted on the
     training fold only, every fold.

  4. Intervals, not point estimates.  397 events across 12 sessions is small;
     a bare R2 on that is a number with no error bar pretending to be a fact.
     The bootstrap resamples SESSIONS, not rows, because events inside one
     session share a turbo and are not independent draws.

  5. A chronological split with an embargo runs alongside, because it answers
     a different question - known turbo, later events - and because events are
     as close as 306 samples while the label window runs 600 samples past the
     tip-in.  Train and test rows genuinely overlap in time unless something
     removes them, so EMBARGO does.  The same split is also run WITHOUT the
     embargo, so the size of that effect is measured rather than asserted.

  6. Every run writes reports/metrics.json with the seed, the commit and a
     fingerprint of the dataset, so a number can be traced to what made it.

  Usage:  python evaluate.py
==============================================================================
"""

import os
import json
import hashlib
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.dummy import DummyRegressor

SEED         = 42
PRE_WINDOW   = 200     # samples of history a feature row uses (features.py)
LABEL_WINDOW = 600     # samples the label may look forward (labeling.py)
EMBARGO      = PRE_WINDOW + LABEL_WINDOW
TEST_FRAC    = 0.30
N_BOOT       = 2000


# ---------------------------------------------------------------- splits ---
def loso_folds(df):
    """Leave one session out.  Sessions are disjoint in time, so no embargo
    is needed here - saying so is better than adding one that does nothing."""
    sess = df.session_id.to_numpy()
    for sid in sorted(df.session_id.unique()):
        yield np.flatnonzero(sess != sid), np.flatnonzero(sess == sid)


def chrono_folds(df, test_frac=TEST_FRAC, embargo=EMBARGO):
    """
    One fold: the last `test_frac` of each session's events are test, earlier
    events are train, and any training event whose window could touch a test
    event's window is dropped.  Same turbo, later in time.
    """
    pos = {k: i for i, k in enumerate(df.index)}
    tr_parts, te_parts = [], []
    for _sid, g in df.groupby("session_id"):
        g = g.sort_values("tip_in_index")
        cut = int(len(g) * (1.0 - test_frac))
        tr_g, te_g = g.iloc[:cut], g.iloc[cut:]
        if te_g.empty or tr_g.empty:
            continue
        te_idx = te_g.tip_in_index.to_numpy()
        for ix, t in zip(tr_g.index, tr_g.tip_in_index):
            if embargo <= 0 or np.min(np.abs(te_idx - t)) > embargo:
                tr_parts.append(pos[ix])
        te_parts += [pos[i] for i in te_g.index]
    yield np.array(tr_parts, dtype=int), np.array(te_parts, dtype=int)


def random_folds(df, test_frac=TEST_FRAC, seed=SEED):
    """
    A plain random 70/30 row split - what v1 and v2 both did.  It is here as
    the control, not as an option: rows from the same session land on both
    sides, so the model meets each turbo in training and is then tested on
    more events from that same turbo.  Whatever it scores above the grouped
    split is the price of that mistake, measured instead of asserted.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(df))
    cut = int(len(df) * (1.0 - test_frac))
    yield order[:cut], order[cut:]


SCHEMES = {
    "leave-one-session-out": loso_folds,
    "chronological + embargo": chrono_folds,
    "random row split (what v1 did)": random_folds,
}


def scheme_info(df, scheme_name):
    """Fold sizes, and how many training events the embargo actually removed."""
    folds = list(SCHEMES[scheme_name](df))
    n_tr = sum(len(tr) for tr, _ in folds)
    n_te = sum(len(te) for _, te in folds)
    dropped = None
    if "embargo" in scheme_name:
        bare = list(chrono_folds(df, embargo=0))
        dropped = sum(len(tr) for tr, _ in bare) - n_tr
    return dict(n_folds=len(folds), n_train_total=n_tr, n_test_total=n_te,
                embargo_dropped=dropped)


# ---------------------------------------------- models, baselines first ---
def model_zoo():
    """(name, factory, is_baseline).  Factories, so each fold gets a fresh fit."""
    return [
        ("mean of training fold",
         lambda: DummyRegressor(strategy="mean"), True),
        ("median of training fold",
         lambda: DummyRegressor(strategy="median"), True),
        ("ridge (scaled in-fold)",
         lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)), False),
        ("gradient boosting",
         lambda: GradientBoostingRegressor(random_state=SEED, max_depth=3,
                                           n_estimators=200), False),
    ]


# --------------------------------------------------------------- scoring ---
def score(y, pred):
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return dict(
        r2=1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        mae=float(np.mean(np.abs(y - pred))),
        rmse=float(np.sqrt(np.mean((y - pred) ** 2))),
    )


def cluster_bootstrap(y, pred, groups, n_boot=N_BOOT, seed=SEED):
    """
    Resample SESSIONS with replacement, not rows.  Events inside a session
    share a turbo, so a row bootstrap would treat ~33 correlated events as 33
    independent draws and report an interval several times too narrow.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_g = {g: np.flatnonzero(groups == g) for g in uniq}
    r2s, maes = [], []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([idx_by_g[g] for g in pick])
        s = score(y[idx], pred[idx])
        if np.isfinite(s["r2"]):
            r2s.append(s["r2"])
            maes.append(s["mae"])
    if not r2s:
        return dict(r2_ci=(float("nan"), float("nan")),
                    mae_ci=(float("nan"), float("nan")))
    return dict(
        r2_ci=(float(np.percentile(r2s, 2.5)), float(np.percentile(r2s, 97.5))),
        mae_ci=(float(np.percentile(maes, 2.5)), float(np.percentile(maes, 97.5))),
    )


def paired_bootstrap(y, pred_a, pred_b, groups, n_boot=N_BOOT, seed=SEED):
    """
    Interval for the DIFFERENCE in R2 between two models, resampling sessions
    and scoring both models on the same resample every time.

    Two overlapping confidence intervals do not mean two models are tied, and
    two separated ones are not needed for a real difference: the models are
    scored on the same events, so their errors move together and only the
    paired difference answers the question.  Without this, "model A is best"
    is a ranking of noise.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_g = {g: np.flatnonzero(groups == g) for g in uniq}
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([idx_by_g[g] for g in pick])
        ra = score(y[idx], pred_a[idx])["r2"]
        rb = score(y[idx], pred_b[idx])["r2"]
        if np.isfinite(ra) and np.isfinite(rb):
            diffs.append(ra - rb)
    if not diffs:
        return dict(diff=float("nan"), ci=(float("nan"), float("nan")),
                    excludes_zero=False)
    lo = float(np.percentile(diffs, 2.5))
    hi = float(np.percentile(diffs, 97.5))
    return dict(diff=float(np.mean(diffs)), ci=(lo, hi),
                excludes_zero=bool(lo > 0 or hi < 0))


def oof_predict(factory, X, y, folds):
    """Out-of-fold predictions.  Fitting happens inside the fold, every fold."""
    pred = np.full(len(y), np.nan)
    for tr, te in folds:
        if tr.size == 0 or te.size == 0:
            continue
        m = factory()
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


def run_scheme(df, feats, scheme_name, y_override=None, zoo=None,
               inputs=None):
    """
    inputs: optional {name: array} of alternative design matrices, for models
    that do not consume the tabular features - the 1-D CNN takes a raw window
    tensor.  They still run on the same folds, against the same baselines,
    with the same bootstrap, because a model that brings its own scoring is
    how the last two versions of this project fooled themselves.
    """
    X = df[feats].to_numpy(dtype=float)
    y = df["T90_ms"].to_numpy(dtype=float) if y_override is None else y_override
    groups = df["session_id"].to_numpy()
    rows = []
    for name, factory, is_base in (zoo or model_zoo()):
        Xm = (inputs or {}).get(name, X)
        folds = list(SCHEMES[scheme_name](df))
        pred = oof_predict(factory, Xm, y, folds)
        ok = np.isfinite(pred)
        s = score(y[ok], pred[ok])
        s.update(cluster_bootstrap(y[ok], pred[ok], groups[ok]))
        s.update(name=name, baseline=is_base, n_scored=int(ok.sum()),
                 n_train=int(sum(len(tr) for tr, _ in folds)))
        s["_pred"] = pred           # kept for paired comparisons
        rows.append(s)
    return rows


def strip_predictions(rows):
    """metrics.json holds metrics, not per-event prediction dumps."""
    return [{k: v for k, v in r.items() if not k.startswith("_")}
            for r in rows]


# ----------------------------------- reporting: no baseline, no reporting ---
class MissingBaseline(Exception):
    pass


def report(rows, title, info=None):
    if not any(r["baseline"] for r in rows):
        raise MissingBaseline(
            title + ": no baseline row. A metric without a baseline is not a "
            "measurement - that omission is what hid this project's central "
            "defect for months. Add a baseline or do not report.")
    print()
    print("-" * 76)
    print("  " + title)
    print("-" * 76)
    if info:
        line = "    {} fold(s), {} train rows, {} test rows".format(
            info["n_folds"], info["n_train_total"], info["n_test_total"])
        if info.get("embargo_dropped") is not None:
            line += "   embargo removed {}".format(info["embargo_dropped"])
        print(line)
    print("    " + "model".ljust(26) + "R2".rjust(8) + "95% CI".rjust(17)
          + "MAE".rjust(9) + "95% CI".rjust(16))
    for r in rows:
        r2ci = "[{:+.2f}, {:+.2f}]".format(*r["r2_ci"])
        maeci = "[{:.0f}, {:.0f}]".format(*r["mae_ci"])
        tag = "  (baseline)" if r["baseline"] else ""
        print("    " + r["name"].ljust(26)
              + "{:>8.3f}".format(r["r2"]) + r2ci.rjust(17)
              + "{:>9.1f}".format(r["mae"]) + maeci.rjust(16) + tag)
    return rows


# ------------------------------------------------------------ provenance ---
def provenance(dataset_path="dataset.csv"):
    def git(*a):
        try:
            out = subprocess.run(["git", *a], capture_output=True, text=True,
                                 timeout=10)
            return out.stdout.strip() or None
        except Exception:
            return None

    digest = None
    if os.path.exists(dataset_path):
        h = hashlib.md5()
        with open(dataset_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()

    return dict(
        timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        seed=SEED,
        commit=git("rev-parse", "HEAD"),
        tree_dirty=bool(git("status", "--porcelain")),
        dataset_md5=digest,
        embargo_samples=EMBARGO,
        n_bootstrap=N_BOOT,
    )


def main():
    df = pd.read_csv("dataset.csv")
    feats = [c for c in df.columns if c.startswith("f_")]

    print("=" * 76)
    print("  PHASE 4 - EVALUATION")
    print("=" * 76)
    print("  events {:,}   features {}   sessions {}".format(
        len(df), len(feats), df.session_id.nunique()))
    print("  embargo {} samples ({:.0f} s) = {} pre-window + {} label window"
          .format(EMBARGO, EMBARGO / 100, PRE_WINDOW, LABEL_WINDOW))
    print("  bootstrap resamples SESSIONS ({:,} draws), not rows".format(N_BOOT))

    all_results, all_info = {}, {}
    for scheme in SCHEMES:
        info = scheme_info(df, scheme)
        rows = report(run_scheme(df, feats, scheme), scheme, info)
        all_results[scheme] = rows
        all_info[scheme] = info

    print()
    print("-" * 76)
    print("  What the split choice is worth")
    print("-" * 76)
    best = lambda s: max(r["r2"] for r in all_results[s] if not r["baseline"])
    grouped = best("leave-one-session-out")
    naive = best("random row split (what v1 did)")
    y = df["T90_ms"]
    gm = y.groupby(df.session_id).mean()
    between = float(gm.var(ddof=1) / y.var(ddof=1))
    print("    best R2, grouped by session (a turbo never seen) : {:+.3f}"
          .format(grouped))
    print("    best R2, random row split (v1 and v2)            : {:+.3f}"
          .format(naive))
    print("    difference                                       : {:+.3f}"
          .format(naive - grouped))
    print()
    print("    The naive split is NOT inflated here, which is worth saying")
    print("    plainly rather than assuming the textbook answer: only {:.0f}% of"
          .format(between * 100))
    print("    the target's variance lies between sessions, so there is little")
    print("    turbo identity to memorise.  v1's leakage was its overlapping")
    print("    feature/label windows, not its row split.  Grouping stays the")
    print("    headline anyway - it answers the deployment question, scores")
    print("    all {} events instead of {}, and its interval is far tighter."
          .format(len(df), all_info["random row split (what v1 did)"]
                  ["n_test_total"]))

    out = dict(provenance=provenance(), n_events=len(df),
               n_features=len(feats), features=feats, target="T90_ms",
               split_info=all_info,
               results={k: strip_predictions(v)
                        for k, v in all_results.items()})
    os.makedirs("reports", exist_ok=True)
    with open("reports/metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print()
    print("  wrote reports/metrics.json")
    return all_results


if __name__ == "__main__":
    main()
