"""
==============================================================================
  PHASE 5 - THE MODEL LADDER
==============================================================================
  Every rung is scored by evaluate.py, on the same folds, with the same
  baselines and the same intervals.  A ladder is only worth climbing if every
  rung is reported, including the ones that do worse than the rung below -
  especially those.  v2 reported one number from one model and called it the
  result.

  THE RUNGS
    0  mean / median of the training fold          (in evaluate.py)
    1  best single feature, linear                 - the "dumb" bar that a
                                                     23-feature model has to
                                                     clear to justify itself
    2  closed-form physics, ZERO fitted parameters - the lag equations with
                                                     nominal turbo constants
    3  linear physics, 3 fitted parameters         - same equations, scale
                                                     and offset learned
    4  ridge on all 23 features
    5  gradient boosting on all 23 features
    6  grey-box: physics + GBT on its residual
    7  1-D CNN over the raw causal window          (PyTorch, not TensorFlow)

  THE PHYSICS
  -----------
  The generator's lag law, which the models do not get to see:

      exh_power = 0.08 + 3.2*load*speed_n + 0.5*speed_n
      flow      = speed_n * (0.10 + load)
      tau       = J / exh_power          L = V / flow
      T90       = L + ln(10) * tau

  J and V are properties of the specific turbo and are not observable from
  telemetry, so rung 2 substitutes the mid-range of the distribution they are
  drawn from and fits nothing at all.  Rung 3 keeps the same two terms and
  learns a scale for each.  The gap between them is what fitting buys; the gap
  to rung 5 is what the other 21 features buy.
==============================================================================
"""

import numpy as np

from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

LN10 = float(np.log(10.0))
RPM_REF = 6800.0

# mid-range of the distributions sample_turbo() draws from
J_NOMINAL = 0.23        # s, turbo rotational inertia term
V_NOMINAL = 0.0475      # s, transport volume term
TAU_CLIP = (0.03, 2.00)
L_CLIP = (0.02, 0.90)


def physics_terms(X, cols):
    """
    Turn the feature matrix into the two quantities the lag law is built from.
    Everything here is observable at the tip-in: engine speed, and the load
    the driver is asking for.
    """
    ix = {c: i for i, c in enumerate(cols)}
    rpm = X[:, ix["f_rpm"]]
    load = np.clip((X[:, ix["f_thr_before"]] + X[:, ix["f_thr_step"]]) / 100.0,
                   0.02, 1.0)
    speed_n = np.clip(rpm / RPM_REF, 0.01, 1.0)
    exh = 0.08 + 3.2 * load * speed_n + 0.5 * speed_n
    flow = np.maximum(0.05, speed_n * (0.10 + load))
    return np.maximum(exh, 0.12), flow


class PhysicsClosedForm(BaseEstimator, RegressorMixin):
    """
    Rung 2.  The lag equations, nominal turbo constants, nothing fitted.
    It is in the ladder precisely because it cannot cheat: whatever it scores
    is what the physics alone is worth before any data is looked at.
    """

    def __init__(self, cols=None):
        self.cols = cols

    def fit(self, X, y=None):
        return self                      # deliberately nothing to fit

    def predict(self, X):
        exh, flow = physics_terms(np.asarray(X, dtype=float), self.cols)
        tau = np.clip(J_NOMINAL / exh, *TAU_CLIP)
        L = np.clip(V_NOMINAL / flow, *L_CLIP)
        return (L + LN10 * tau) * 1000.0


class PhysicsLinear(BaseEstimator, RegressorMixin):
    """
    Rung 3.  Same two terms, but their scales are fitted:
        T90 = a * (1 / exh_power) + b * (1 / flow) + c
    Three parameters, straight from the governing equations, against the 23
    free features the ML rungs get.
    """

    def __init__(self, cols=None):
        self.cols = cols

    def _design(self, X):
        exh, flow = physics_terms(np.asarray(X, dtype=float), self.cols)
        return np.column_stack([1.0 / exh, 1.0 / flow])

    def fit(self, X, y):
        self.lin_ = LinearRegression().fit(self._design(X), y)
        return self

    def predict(self, X):
        return self.lin_.predict(self._design(X))


class GreyBox(BaseEstimator, RegressorMixin):
    """
    Rung 6.  Fit the physics, then let a GBT learn only what the physics got
    wrong.  If the residual model adds nothing, the physics was already the
    whole story; if it adds a lot, the physics terms are missing something -
    either way the split is informative in a way one black box is not.
    """

    def __init__(self, cols=None, random_state=42):
        self.cols = cols
        self.random_state = random_state

    def fit(self, X, y):
        self.base_ = PhysicsLinear(cols=self.cols).fit(X, y)
        resid = y - self.base_.predict(X)
        self.resid_ = GradientBoostingRegressor(
            random_state=self.random_state, max_depth=3,
            n_estimators=200).fit(X, resid)
        return self

    def predict(self, X):
        return self.base_.predict(X) + self.resid_.predict(X)


class BestSingleFeature(BaseEstimator, RegressorMixin):
    """
    Rung 1.  Pick the single most correlated feature on the TRAINING fold and
    fit a straight line through it.  Any model using 23 features should beat
    this; if it does not, the extra 22 are decoration.
    """

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        best, bi = -np.inf, 0
        for j in range(X.shape[1]):
            sd = X[:, j].std()
            if sd <= 0:
                continue
            r = abs(np.corrcoef(X[:, j], y)[0, 1])
            if np.isfinite(r) and r > best:
                best, bi = r, j
        self.idx_ = bi
        self.lin_ = LinearRegression().fit(X[:, [bi]], y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self.lin_.predict(X[:, [self.idx_]])


# ─────────────────────────────────────────────
#  RUNG 7 - sequence model over the raw window
# ─────────────────────────────────────────────
class WindowCNN(BaseEstimator, RegressorMixin):
    """
    A small 1-D CNN over the raw pre-tip-in telemetry window.

    The window is masked so the causality contract of Phase 3 still holds
    exactly: response channels are frozen at their i0 value for every sample
    after i0, while the throttle channel - the driver's command - is allowed
    its 300 ms horizon.  Feeding raw samples to a network is no excuse for
    relaxing the rule the tabular features obey.

    Standardisation is fitted on the training fold inside fit(), never on the
    whole array, for the same reason the tabular scaler lives in a Pipeline.
    """

    def __init__(self, epochs=180, lr=3e-3, batch=32, seed=42,
                 width=32, patience=25):
        self.epochs = epochs
        self.lr = lr
        self.batch = batch
        self.seed = seed
        self.width = width
        self.patience = patience

    def _build(self, n_ch):
        import torch.nn as nn
        w = self.width
        return nn.Sequential(
            nn.Conv1d(n_ch, w, 7, stride=2, padding=3), nn.ReLU(),
            nn.BatchNorm1d(w),
            nn.Conv1d(w, w + 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.BatchNorm1d(w + 16),
            nn.Conv1d(w + 16, w + 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Dropout(0.25), nn.Linear(w + 16, 1),
        )

    def fit(self, X, y):
        import torch
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)

        self.mu_ = X.mean(axis=(0, 2), keepdims=True)
        self.sd_ = X.std(axis=(0, 2), keepdims=True) + 1e-6
        self.ymu_, self.ysd_ = float(y.mean()), float(y.std() + 1e-6)
        Xn = (X - self.mu_) / self.sd_
        yn = (y - self.ymu_) / self.ysd_

        # a small internal validation slice, for early stopping only
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(Xn))
        n_val = max(8, int(0.15 * len(Xn)))
        va, tr = order[:n_val], order[n_val:]

        self.net_ = self._build(X.shape[1])
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr,
                               weight_decay=1e-4)
        lossf = torch.nn.SmoothL1Loss()
        Xtr = torch.from_numpy(Xn[tr]); ytr = torch.from_numpy(yn[tr])
        Xva = torch.from_numpy(Xn[va]); yva = torch.from_numpy(yn[va])

        best, best_state, bad = np.inf, None, 0
        for _ep in range(self.epochs):
            self.net_.train()
            perm = torch.randperm(len(Xtr))
            for b in range(0, len(Xtr), self.batch):
                sel = perm[b:b + self.batch]
                if len(sel) < 2:
                    continue
                opt.zero_grad()
                out = self.net_(Xtr[sel]).squeeze(-1)
                loss = lossf(out, ytr[sel])
                loss.backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                vl = float(lossf(self.net_(Xva).squeeze(-1), yva))
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in
                              self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        return self

    def predict(self, X):
        import torch
        X = np.asarray(X, dtype=np.float32)
        Xn = (X - self.mu_) / self.sd_
        self.net_.eval()
        with torch.no_grad():
            out = self.net_(torch.from_numpy(Xn)).squeeze(-1).numpy()
        return out * self.ysd_ + self.ymu_


# ─────────────────────────────────────────────
#  WINDOW TENSOR
# ─────────────────────────────────────────────
WINDOW_PRE = 200        # samples before the tip-in  (matches features.py)
WINDOW_POST = 30        # command horizon            (matches features.py)

WINDOW_RESPONSE = ["RPM", "Boost", "ManifoldP", "TurboSpeed", "VehicleSpeed",
                   "IntakeTemp", "ExhaustTemp", "WastegatePos", "FuelPW_ms"]
WINDOW_COMMAND = ["Throttle"]
WINDOW_CHANNELS = WINDOW_RESPONSE + WINDOW_COMMAND


def build_windows(telemetry, df, pre=WINDOW_PRE, post=WINDOW_POST):
    """
    (n_events, n_channels, pre + 1 + post) float32.

    Response channels are held at their i0 value for every sample after i0,
    so no future response information is in the tensor - the same contract
    gate [3a] proves for the tabular features.  The command channel keeps its
    300 ms horizon, as in features.py.
    """
    from labeling import _interp_nan
    T = pre + 1 + post
    out = np.zeros((len(df), len(WINDOW_CHANNELS), T), dtype=np.float32)
    chans = {}
    for sid, g in telemetry.groupby("session_id", sort=True):
        chans[sid] = {c: _interp_nan(g[c].to_numpy(dtype=float))
                      for c in WINDOW_CHANNELS}

    for row, r in enumerate(df.itertuples()):
        ch = chans.get(r.session_id)
        if ch is None:
            continue
        i0 = int(r.tip_in_index)
        # features.py only emits events with i0 >= PRE_WINDOW, so the history
        # is always there; assert rather than silently pad something else in.
        assert i0 >= pre, f"event at {i0} has less than {pre} samples of history"
        for ci, name in enumerate(WINDOW_CHANNELS):
            a = ch[name]
            seg = np.empty(T, dtype=np.float64)
            seg[:pre + 1] = a[i0 - pre:i0 + 1]
            if name in WINDOW_COMMAND:
                tail = a[i0 + 1:i0 + 1 + post]
                if tail.size < post:        # event near the end of a session
                    pad = tail[-1] if tail.size else a[i0]
                    tail = np.concatenate([tail, np.full(post - tail.size, pad)])
                seg[pre + 1:] = tail
            else:
                seg[pre + 1:] = a[i0]       # frozen: carries nothing future
            out[row, ci] = seg.astype(np.float32)
    return out
