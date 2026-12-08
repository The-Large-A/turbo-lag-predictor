# Turbo Lag Prediction from Engine Telemetry

Estimating **turbo lag** — the delay between a driver's throttle tip-in and the turbocharger
actually delivering boost — from time-series engine telemetry, using classical ML and
sequence models.

> **Status: diagnosed, not yet solved.**
> Two iterations are in this repository. Neither currently predicts turbo lag reliably, and
> the reason is now understood: the training label does not measure turbo lag. A full
> root-cause analysis was completed in December 2026 and the fix is scoped below. See
> [Current results](#current-results) and [Known issues](#known-issues) before using this.

---

## The problem

Turbo lag is the time between a sudden throttle input and the corresponding rise in boost
pressure. It comes from two physical sources:

- **Transport dead time** — exhaust gas has to travel to the turbine and the intake manifold
  has to fill.
- **Rotational inertia** — the turbo shaft has to accelerate, which is slowest at low engine
  speed and low exhaust energy.

It matters because it shows up as sluggish throttle response, poor driveability during
transients, and worse efficiency under acceleration.

### How "turbo lag" is defined here

This turns out to be the hardest part of the problem, and it is worth being explicit:
**there is no SAE standard definition of turbo lag.** It is not a quantity a sensor reads —
it is a property of a *step response*, and it only exists once you define what counts as a
step, what counts as "responded", and how you measure between them. Different definitions
differ by an order of magnitude.

| Definition | Measures | Includes dead time? |
|---|---|---|
| 10–90% rise time | How fast boost climbs once it is already climbing | ❌ No |
| **T90 / τ90** | Throttle step → 90% of final boost | ✅ Yes |
| **L + τ** (dead time + first-order time constant) | Both components, separately identifiable | ✅ Yes |

**The target definition for this project is `T90`, measured from the throttle tip-in**, because
the pre-boost dead time is exactly what a driver perceives. The current code does *not* yet
implement this — see [Known issues](#known-issues).

---

## Repository layout

```
.
├── generate_data.py        # v1 simulator  — 300 s @ 100 Hz, transport-delayed boost
├── main_ml.py              # v1 pipeline   — features → labels → GBT → metrics → plots
├── ui_dashboard.py         # v1 Tkinter real-time demo
│
├── v2/
│   ├── generate_data_v3.py # v2 simulator  — phase-based driving, RPM-dependent turbo
│   │                       #   inertia, sigmoid compressor map, hysteretic wastegate,
│   │                       #   charge-air-cooler lag, gear-shift events, burst dropouts
│   └── turbo_lag_v5.py     # v2 pipeline   — 72 engineered channels, train-only scaling,
│                           #   IQR filtering, adaptive GBT / BiLSTM / BiLSTM+attention
│
├── requirements.txt
└── README.md
```

Generated data (`*.csv`), trained models (`*.pkl`, `*.keras`) and figures (`*.png`) are
gitignored — they are all reproducible from the scripts.

---

## Quickstart

```bash
pip install -r requirements.txt
```

**v1 — the committed baseline**

```bash
python generate_data.py     # writes engine_telemetry.csv (30,000 rows)
python main_ml.py           # trains the GBT, writes turbo_lag_diagnostics.png
python ui_dashboard.py      # real-time Tkinter demo
```

**v2 — the current development line**

```bash
cd v2
python generate_data_v3.py  # writes engine_telemetry.csv (720,000 rows, ~30 s)
python turbo_lag_v5.py      # trains whichever tier the event count selects
```

> ⚠️ `turbo_lag_v5.py` needs `scipy`, and optionally `xgboost` and `tensorflow`. It degrades
> to scikit-learn's `GradientBoostingRegressor` when XGBoost is missing. If TensorFlow is
> installed but broken, the script **crashes on import** rather than falling back — the guard
> catches `ImportError`, but a partial install raises `AttributeError`. See
> [Known issues](#known-issues).

---

## Method

1. **Simulate** engine telemetry — RPM, throttle, boost, manifold pressure, turbo speed,
   intake/exhaust temperature, wastegate position, injector pulse width — with sensor noise
   and dropouts.
2. **Clean** — interpolate dropouts, light causal smoothing.
3. **Engineer features** — first and second derivatives, rolling mean/std at two windows, and
   physics-motivated terms (engine load, boost deficit, spool ratio, turbo efficiency).
4. **Label** turbo-lag events by detecting a throttle tip-in and timing the boost response.
5. **Build sequences** — a fixed window of telemetry immediately *before* each event.
6. **Train** — gradient boosting on aggregated sequence features, or an LSTM on the raw
   sequence, selected automatically by the number of available events.
7. **Evaluate** — MAE, RMSE, R² on a chronological hold-out.

Step 4 is where the project currently fails.

---

## Current results

Measured on this code, reproduced December 2026. **Baselines are included, because without
them these numbers are not interpretable.**

| Run | MAE | RMSE | R² | Mean-predictor R² |
|---|---|---|---|---|
| v1 GBT (`main_ml.py`, as committed) | 51.1 ms | 102.5 ms | **0.397** | −0.003 |
| v2 pipeline, final review | 21.6 ms | — | **−0.068** | — (n = 34) |

The v2 number being *worse* is not a regression. v1's feature window and label window were the
same 50 samples, so the boost rise that **defines** the label was visible in the model's own
input in **73.6%** of non-zero windows. v2 correctly made the window strictly causal — which
removed the leak and exposed the fact that the label carried almost no signal:

| Only change: feature window position | R² |
|---|---|
| Overlapping (v1 as written) | +0.414 |
| Strictly causal | **+0.082** |

### The label is the root cause

Both simulators compute the true turbo lag internally and then discard it before writing the
CSV. The pipelines reconstruct a substitute by timing how long boost takes to rise a fixed
8 kPa after a throttle-derivative spike. Compared against the simulator's own ground truth:

| | v1 data | v2 data |
|---|---|---|
| Correlation of the training label with true lag | r = **+0.068** | r = **+0.021** |
| Tip-in detector precision | 40 real events → 1,496 detected | **3.0%** (139 of 4,586) |

The `+8 kPa` criterion is met by sensor noise alone within a single 10 ms sample in 5% of all
rows, so the label is effectively the waiting time until the next noise spike. The detector
threshold (0.76 %/sample) sits *below* the throttle noise standard deviation (0.83).

**Changing only the label — same features, same model, same split — gives:**

| Label | v1 data | v2 data |
|---|---|---|
| Current surrogate | R² = 0.397 | R² = 0.173 |
| True lag from the simulator | **R² = 0.883** | **R² = 0.932** |

The signal was always present. The labelling stood between the model and it.

---

## Known issues

| # | Issue | Impact |
|---|---|---|
| 1 | Simulators discard the ground-truth lag they compute | **Critical** — the model is trained on an unrelated surrogate |
| 2 | Tip-in detector uses a percentile of `dThrottle`, which sits inside the noise band | 97% of "events" are noise crossings |
| 3 | v1's feature and label windows overlap | ~80% of v1's reported R² is leakage |
| 4 | v1 target is 58.8% exact zeros | A classification problem scored as regression |
| 5 | v2 builds 1,440 features for 153 training rows | Cannot generalise at any label quality |
| 6 | v1 fits the scaler on the full dataset before splitting | Test statistics leak into training |
| 7 | No baseline is printed next to any metric | Issue 4 went unnoticed for months |
| 8 | Overlapping stride-1 windows, no purging or embargo | Train/test are not independent |
| 9 | `ui_dashboard.py` uses different physics and a different lag formula than training | On-screen "actual" and "predicted" are not comparable |
| 10 | v2's true lag is ~587 ± 12 ms — nearly constant | Little to predict even with a perfect label |
| 11 | A partial TensorFlow install crashes `turbo_lag_v5.py` on import | The LSTM tiers have never executed |

---

## Roadmap

**Phase 1 — Ground truth.** Export `true_delay_ms`, `true_tau_ms` and `event_id` from the
simulators as oracle columns (kept out of the feature matrix). Add a *measured* label by
fitting a first-order-plus-dead-time step response per event, so the method still works on
real data where no oracle exists. Acceptance: `corr(measured, true) > 0.8` — currently 0.07.

**Phase 2 — Event detection.** Detect tip-ins from cumulative throttle rise (>20 points in
300 ms from a stable base), not from a per-sample derivative percentile. Score the detector
with precision/recall against the scripted ramps.

**Phase 3 — Dataset shape.** One row per event. Drop the zero class entirely — "did an event
occur" is the detector's job. Cut to ~20 physically-chosen features. Predict `L` and `τ`
separately.

**Phase 4 — Honest evaluation.** Baselines printed next to every metric; group-aware splits
by `event_id` with an embargo; scaler fitted inside the CV fold; bootstrap intervals instead
of a single R² on a tiny test set; a `metrics.json` written per run with seed and commit SHA.

**Phase 5 — Model ladder.** Mean → linear physics baseline → closed-form physics → GBT →
GBT on the physics residual (grey-box) → GRU/1D-CNN on the raw window. Report every rung.
PyTorch rather than TensorFlow.

**Phase 6 — Dashboard.** Replay held-out telemetry through the real pipeline instead of a
second, contradictory simulator. Share one feature-extraction function between train and
inference.

**Phase 7 — External validation.** At minimum, run the preprocessing over a real OBD-II log to
show it survives real sensor noise; better, log turbo telemetry at 50–60 Hz and label it with
the same FOPDT fitter.

Also needed: widen the simulated lag distribution (randomise turbo sizing, widen the
turbo-speed band, add ambient state, force low-RPM tip-ins), and simulate longer — 7,200 s
yields only ~292 genuine tip-ins.

---

## Requirements

`numpy`, `pandas`, `matplotlib`, `scikit-learn`, `joblib` (see `requirements.txt`).

`v2/turbo_lag_v5.py` additionally expects `scipy`, and optionally `xgboost` (falls back to
scikit-learn) and `tensorflow` (falls back to GBT — but only on a clean `ImportError`).

---

## Author

Aarav Suriyanarayanan — B.Tech CSE (IoT), mini project.
