# Turbo Lag Prediction from Engine Telemetry

Estimating **turbo lag** — the delay between a driver's throttle tip-in and the turbocharger
actually delivering boost — from time-series engine telemetry, using classical ML and
sequence models.

> **Status: rebuilt, measured, demonstrable and externally checked — Phases 1–7 complete,
> all 27 gates green.**
> Two iterations are in this repository. Neither predicts turbo lag reliably, and the reason
> is now understood: *the training label does not measure turbo lag.* A full root-cause
> analysis was completed in December 2026 and the rebuild is scoped below.
> **Phases 1–3 are complete and every gate passes.** End to end, with no oracle anywhere in
> the loop, the pipeline recovers the true lag at **r = +0.98**; detector noise-precision is
> **1.000**; and the feature matrix is *proved* causal rather than argued to be.
>
> Phase 3 surfaced — and Phase 3b fixed — a defect that would have made every later phase
> meaningless: the engine model let RPM snap to target in 0.18 s regardless of gear, so the
> turbo's time constant collapsed within 200 ms of every tip-in and all events converged to
> the same lag. Replacing it with a real driveline took leave-one-session-out R² from
> **0.09 to 0.45**. See [Fixing the engine model](#fixing-the-engine-model).
> Phase 4 replaced the scoring: every number now comes out of one harness that refuses to
> print a metric without a baseline beside it, splits by session, fits the scaler inside the
> fold, and puts a session-bootstrap interval around everything. Phase 5 ran the full model
> ladder through it. On a turbo it has never seen, **gradient boosting reaches R² = 0.450
> [0.34, 0.54], MAE 410 ms**, against a mean-predictor baseline of −0.014 and a
> best-single-feature bar of 0.207 — a paired difference of **+0.251 [+0.162, +0.340]**.
> The grey-box and the CNN did not beat it. See [The model ladder](#the-model-ladder).
> Phase 6 rebuilt the demo on that pipeline rather than beside it: the dashboard calls
> `detection.py`, `features.py` and `labeling.py` by name, replays a session the model has
> never seen, and reproduces that session's harness fold exactly — **MAE 401.9 ms, R² 0.206
> over the same 36 events**. See [Phase 6 result](#phase-6-result--the-demo-is-the-pipeline).
> Phase 7 took the pipeline to a real turbocharged car — four Seat Leon OBD-II logs it had
> never seen — and then measured what a real logger costs on data where the truth *is* known:
> **sample rate is the expensive defect (R² 0.450 → 0.219), resolution is free, and the four
> channels OBD-II cannot supply cost nothing measurable**. Accuracy on real data is reported
> as what it is — **unmeasured**, because no real log carries a labelled turbo lag.
> See [Phase 7 result](#phase-7-result--what-survives-contact-with-a-real-car).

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
│   ├── generate_data_v3.py # v2 simulator  — phase-based driving, per-session randomised
│   │                       #   turbo, RPM-dependent inertia, sigmoid compressor map,
│   │                       #   hysteretic wastegate, CAC lag, gear shifts, dropouts.
│   │                       #   Also writes ground_truth.csv (oracle, Phase 1)
│   ├── labeling.py         # Phase 1 — measures T90 per event from the noisy boost trace
│   ├── validate_phase1.py  # Phase 1 — runs the two acceptance gates, writes a figure
│   ├── detection.py        # Phase 2 — finds tip-ins from cumulative throttle rise
│   ├── validate_phase2.py  # Phase 2 — precision/recall + end-to-end gate, writes a figure
│   ├── features.py         # Phase 3 — one row per event, 23 strictly causal features
│   ├── validate_phase3.py  # Phase 3 — causality proof, shape gates, signal diagnostic
│   ├── evaluate.py         # Phase 4 — the evaluation harness; all metrics come from here
│   ├── validate_phase4.py  # Phase 4 — permutation test and harness gates
│   ├── models.py           # Phase 5 — physics, grey-box and 1-D CNN rungs
│   ├── ladder.py           # Phase 5 — runs every rung through evaluate.py
│   ├── validate_phase5.py  # Phase 5 — paired tests and window causality proof
│   ├── replay.py           # Phase 6 — replays a held-out session through the pipeline
│   ├── dashboard.py        # Phase 6 — Tkinter view; no physics, no second lag formula
│   ├── validate_phase6.py  # Phase 6 — call-counting, label-identity and live-replay gates
│   ├── external.py         # Phase 7 — ingests a real OBD-II log; measures what it costs
│   ├── validate_phase7.py  # Phase 7 — external-data, no-zero-fill and no-ground-truth gates
│   ├── external_data/      # real OBD-II logs (not committed; see Phase 7 result)
│   └── turbo_lag_v5.py     # v2 pipeline   — 72 engineered channels, train-only scaling,
│                           #   IQR filtering, adaptive GBT / BiLSTM / BiLSTM+attention
│
├── requirements.txt
└── README.md
```

Generated data (`*.csv`), trained models (`*.pkl`, `*.keras`) and figures (`*.png`) are
gitignored — they are all reproducible from the scripts. Three things are deliberately kept:
`reports/metrics.json`, so a result is reviewable without re-running anything, and the two
figures the README embeds. The real OBD-II logs in `v2/external_data/` are **not** committed —
they are someone else's dataset, linked from Phase 7 rather than vendored.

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
python generate_data_v3.py     # engine_telemetry.csv + ground_truth.csv + ramps.csv
python detection.py            # finds tip-ins           -> events_detected.csv
python labeling.py             # T90, oracle events      -> labels.csv
python labeling.py --detected  # T90, detected events    -> labels_detected.csv
python features.py             # one row per event      -> dataset.csv
python validate_phase1.py      # Phase 1 gates -> reports/phase1_labels.png
python validate_phase2.py      # Phase 2 gates -> reports/phase2_detection.png
python validate_phase3.py      # Phase 3 gates -> reports/phase3_dataset.png
python evaluate.py             # all metrics   -> reports/metrics.json
python validate_phase4.py      # Phase 4 gates
python ladder.py               # model ladder  -> reports/metrics_ladder.json
python validate_phase5.py      # Phase 5 gates
python replay.py 0             # replay session 0 -> reports/phase6_replay.png
python dashboard.py 0          # the live view (add --headless to run it without a window)
python validate_phase6.py      # Phase 6 gates
python external.py             # real OBD-II log -> reports/external.json
python validate_phase7.py      # Phase 7 gates
python turbo_lag_v5.py         # trains whichever tier the event count selects
```

`ground_truth.csv` is the **oracle**: the lag the simulator actually produced, written out
so the labeller can be scored. `ramps.csv` is the matching manifest of every throttle ramp
the generator wrote, so the detector can be scored. Neither is ever a model input —
`detection.py` and `labeling.py` only ever see the same noisy telemetry a real car gives you.
`labeling.py --detected` is the deployable path: detector → labeller, no oracle at any step.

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

| Run | MAE | R² | Baseline R² | Split |
|---|---|---|---|---|
| v1 GBT (`main_ml.py`, as committed) | 51.1 ms | **0.397** | −0.003 | random rows, leaking windows |
| v2 pipeline, final review | 21.6 ms | **−0.068** | — (n = 34) | causal, broken label |
| **Rebuilt pipeline, gradient boosting** | **409.9 ms** | **0.450** [0.34, 0.54] | −0.014 | leave-one-session-out |

The rebuilt MAE being *larger* is not a regression — it is the first honest number on the
board. v1's 51 ms was measured against a label that did not track turbo lag (r = +0.11) on a
target that was 58.8% exact zeros, with the answer visible in its own feature window. The new
410 ms is measured against a label that tracks the true lag at r = +0.98, on a target
spanning 190–3890 ms, on a turbo the model has never seen. Different question, real answer.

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

### Phase 1 result — the label now measures the lag

`generate_data_v3.py` now exports the lag it generates, and `labeling.py` measures T90
directly from the noisy boost trace (lift-off-bounded response window, plateau from the
last quarter of the window, first crossing of 90% of the rise). Scored against the oracle
over **400 events in 12 sessions, each with its own randomised turbo**:

| Label | Pearson | Spearman | MAE | Variance ratio | Bias |
|---|---|---|---|---|---|
| `+8 kPa` rule (what the models were trained on) | **+0.266** | +0.405 | — | — | 2.8× under-read |
| FOPDT step-response fit | +0.699 | +0.812 | 341.7 ms | — | — |
| **Measured T90 (adopted)** | **+0.977** | **+0.974** | **60.0 ms** | **1.01** | **+15.9 ms** |

The parametric FOPDT fit was tried first and rejected. On the original data it cleared the
0.80 gate overall but scored only **0.747** once four high-leverage events were removed — it
passed on those four points alone — and it compressed the spread of the target to 62% of its
true range. The direct measurement holds up without the tail (**+0.858** on 285 events) and
preserves the variance exactly. On the current, wider-spread data the gap is starker still:
**+0.977 against +0.699**, because a single-step parametric fit degrades badly once the
responses get long.
`L` and `τ` are still fitted and stored, but only as diagnostics: with one noisy step they
are not separately identifiable (corr(L̂, true L) = 0.47, corr(τ̂, true τ) = 0.21, and
corr(L̂, true τ) = 0.53 — more cross-talk than signal).

The simulated lag also varies properly now — **1221 ± 809 ms**, range 190–3890 ms, against
the old 587 ± 12 ms, with a robust spread (IQR 710 ms) rather than one a thin tail
manufactures. See [Fixing the engine model](#fixing-the-engine-model) for how that was won.

### Phase 2 result — the detector finds tip-ins instead of noise

The old detector called a tip-in whenever `dThrottle` exceeded its own 95th percentile. That
is not a threshold, it is a quota: it fires on 5% of all samples by construction, and the
value it landed on (0.76 %/sample) sat *below* the throttle sensor noise (σ = 0.83). But a
tip-in is a **cumulative** rise, and noise has zero mean, so integrating separates them:

```
rise(i) = throttle(i) − min(throttle[i−30 : i])      fire when rise ≥ 20 points
```

Noise can manufacture at most ~4 points of rise over a 300 ms window. The threshold is 20 —
a 5× margin where the old rule had none. Scored against all 569 scripted tip-ins:

| Detector | Precision | Noise-precision | Recall | F1 | Fired on nothing | Median index error |
|---|---|---|---|---|---|---|
| `dThrottle` > pct-95 (legacy) | 0.029 | 0.030 | 0.871 | 0.057 | **14,190** | 10 ms (p90 150 ms) |
| **Cumulative rise (adopted)** | 0.949 | **1.000** | **0.998** | **0.973** | **0** | **10 ms (p90 20 ms)** |

Two precision numbers, because there are two different errors. All 27 of the new detector's
false alarms are real throttle steps of 13–18 points that fall just under the 20-point
definition — a boundary case of a threshold we chose, not a defect. **Not one fired on
noise.** The legacy detector's 14,445 false alarms are 14,190 noise crossings. Blending
these into a single precision figure would hide which of the two is happening, so [2a] gates
them separately: noise-precision ≥ 0.99 and overall precision ≥ 0.90.

Index accuracy is a gate in its own right, because `labeling.py` starts measuring T90 from
that index and every sample of error becomes 10 ms of label bias. Median error is 1 sample,
mean **−0.0**.

### Phase 3 result — one row per event, causality proved rather than claimed

`features.py` builds the modelling table: **397 rows, 23 features, zero class gone**. The
feature contract is not "no sample after the tip-in" — it is about *which channel*:

| Channel group | Readable up to | Why |
|---|---|---|
| Response — Boost, ManifoldP, TurboSpeed, RPM, temps, wastegate, fuel | **i0** | These carry the turbo's answer, and T90 is measured from exactly that answer. Reading them past i0 is reading the label. |
| Command — Throttle | **i0 + 300 ms** | The driver's demand, causally upstream of the lag. The detector cannot even announce the event until it has seen this much of it. |

The 300 ms command horizon is deliberately the detector's own trigger window. Letting
throttle run further would start to encode *when the driver lifted off*, which is the bound
`labeling.py` uses to find the plateau — a back door to the label through an innocent-looking
channel.

Gate **[3a]** proves this mechanically instead of trusting the code review: every response
channel is overwritten with noise after `i0`, the command channel after `i0 + 300 ms`, and
all 23 features are recomputed. **Not one value changes.** That is the check v1 never had —
its feature and label windows overlapped on 73.6% of events and nothing noticed.

The leakage backstop [3d] carries a deliberately leaky canary, so the check is demonstrated
to fire rather than merely present. Writing it exposed three problems in my own gate: the
canary was index-misaligned and scored 0.04, silently turning [3d] into decoration; the 0.95
threshold would have missed it even once aligned, at its true 0.79; and that 0.79 was itself
only an *approximation* of the leak. The canary now calls `labeling.py`'s own `label_event`,
so it **is** the label — it scores **+1.0000** and is flagged. [3a] remains the real
guarantee; [3d] is a review trigger, and a review trigger that cannot fire is worthless.

### End to end, with no oracle in the loop

Phase 1 scored the labeller on events the simulator handed it. That is not the path that has
to work on a real log. Running detector → labeller, oracle consulted nowhere:

| | Pearson | Bulk (tail removed) | MAE | Bias |
|---|---|---|---|---|
| Phase 1 — labeller fed oracle events | +0.977 | +0.858 | 60.0 ms | +15.9 ms |
| **Phase 1+2 — detector feeds the labeller** | **+0.977** | **+0.858** | **62.4 ms** | **+10.0 ms** |

Adding the detector costs 2.4 ms of MAE and *reduces* the bias. The pipeline no longer needs
the simulator to tell it where anything is — which is the precondition for Phase 7 ever
touching a real log.

---

## Fixing the engine model

With the label fixed, the detector fixed and the dataset provably causal, a model still could
not learn anything — leave-one-session-out R² was **0.089**. That was not a modelling
failure, it was the data, and two measurements located it.

**The target barely varied.** Middle 50% of events spanned **160 ms**; standard deviation
excluding the top 5% was **112 ms**. The headline 244 ms was carried almost entirely by a
3.8% tail — the same leverage trap caught in Phase 1 for the correlation, this time hiding in
the target itself. Gate [1d] now requires a *robust* spread (IQR > 200 ms **and** trimmed
std > 100 ms), not a number a handful of events can manufacture.

**The cause was the engine model, not the turbo model.**

```python
rpm_target = 700.0 + thr * 58.0 + boost_over_atmo * 0.55
k = 0.055 if thr > throttle[i-1] else 0.030      # RPM time constant = 0.18 s
```

Engine speed was treated as a function of throttle, reaching its target in about half a
second whatever gear the car was in. So `exh_power` jumped immediately after every tip-in,
`tau_s = inertia / exh_power` collapsed to its floor within ~200 ms, and every event produced
the same response. The `lug` phase was written to generate worst-case lag and could not,
because the engine refused to lug.

Engine speed is not a function of throttle. It is **road speed times a gear ratio**:

```python
rpm = max(IDLE_RPM, v * GEAR_RPM_PER_MPS[gear])
f_drive  = TORQUE_GAIN * load * torque_shape(rpm) * (0.40 + 0.60 * boost_ratio) * GEAR_FORCE[gear]
f_resist = C_ROLL + C_DRAG * v**2
v += (f_drive - f_resist) / VEH_MASS * DT
```

Boost feeds torque, torque accelerates the car, speed sets RPM, RPM sets exhaust power, and
exhaust power sets the lag — a real loop, so a tall gear genuinely holds the turbo down. In
6th at part load the car gains about 50 rpm/s, so `exh_power` stays weak for seconds. In 2nd
it gains over 1,800 rpm/s and the turbo is on song almost immediately. A `lug` phase now
holds its tall gear through the tip-in; everywhere else a kickdown drops a gear when the
driver floors it, as a real drivetrain does.

Two consequences had to be chased down. The turbo constants had been fitted to the old RPM
profile, which hit 6,500 rpm at any throttle; against real engine speeds the shaft never
reached its compressor map and 36 of 41 events produced no measurable boost rise at all, so
`energy_scale` was refitted. And `VehicleSpeed` — a standard OBD-II PID — is now exported,
because `rpm / speed` **is** the gear ratio, and the gear is the strongest physical
determinant of the lag there is.

| | Before | After |
|---|---|---|
| Robust spread (IQR / trimmed std) | 160 / 112 ms | **710 / 599 ms** |
| Strongest feature-target correlation | 0.178 | **0.472** (`f_speed`) |
| Ridge, leave-one-session-out R² | 0.068 | **0.364** |
| Gradient boosting, leave-one-session-out R² | 0.089 | **0.450** |
| Gradient boosting MAE | 116 ms | 411 ms *(on a target 5× wider)* |

Gate [1d] passes robustly: std 784 ms, IQR 710 ms, trimmed std 599 ms.

One caveat worth stating plainly: my original acceptance test for this fix was
"R² regressing `true_T90` on the generator's own `L` and `τ` > 0.7". That test was badly
posed and still reads ~0.05. τ is recomputed every timestep and falls as the engine spools,
so its value *at the tip-in instant* cannot summarise a response that unfolds over seconds.
The meaningful test is whether the lag is predictable from observable state, which is the
[3e] diagnostic above.

---

## Phase 4 result — the scoring is now the thing that is tested

`evaluate.py` is the only place a number may come from. `validate_phase4.py` tests it like
code rather than trusting it like a convention.

**Baselines are structural, not a habit.** `report()` *raises* if a results table contains no
baseline row. v1 printed `R² = 0.397` beside nothing, on a target that was 58.8% exact zeros;
that one omission is why the project looked like it worked for months. Gate **[4a]** calls
`report()` with the baselines stripped out and requires the exception.

**The harness is made to leak, to prove it doesn't.** Gate **[4b]** shuffles the target —
destroying every real relationship — and re-runs the whole grouped evaluation. Reading the
code cannot prove the plumbing is clean; making it fail can.

Leave-one-session-out, 12 folds, scaler fitted inside each fold, 2,000 session-bootstrap
resamples:

| Model | R² | 95% CI | MAE | 95% CI |
|---|---|---|---|---|
| Mean of training fold *(baseline)* | −0.014 | [−0.06, −0.00] | 619.4 ms | [547, 691] |
| Median of training fold *(baseline)* | −0.155 | [−0.29, −0.06] | 558.0 ms | [496, 617] |
| Ridge, scaled in-fold | 0.364 | [+0.24, +0.46] | 462.9 ms | [415, 533] |
| **Gradient boosting** | **0.450** | **[+0.34, +0.54]** | **409.9 ms** | [374, 454] |

### Three places the data contradicted the textbook answer

Building the harness was worth it mainly for what it refused to confirm.

**A random row split is not inflated here.** The roadmap assumed v1's row split leaked turbo
identity. Measured: random split 0.408, grouped by session 0.450 — the naive split scores
*lower*, because only **5%** of the target's variance lies between sessions, so there is
little turbo identity to memorise. v1's leakage was its overlapping feature/label windows,
not its row split. Grouping stays the headline anyway: it answers the deployment question,
scores all 397 events instead of 120, and its interval is far tighter.

**The embargo does not bind — and that is worth printing.** Events come as close as 306
samples while the label window runs 600 past the tip-in, so overlap is possible in principle.
At the actual 70/30 cut the nearest training event sits 956 samples from the nearest test
event, against an 800-sample embargo, so it removes **0** rows. The harness prints
`embargo removed 0` rather than implying it earned its keep.

**A row bootstrap is not "several times too narrow" here.** 0.198 vs 0.212 — essentially the
same width, for the same 5% reason. Sessions remain the right resampling unit because that
choice stays valid if the turbos ever diverge, while the row bootstrap is only valid while
they do not. The justification is now that, rather than a borrowed rule of thumb.

### Two bugs the gates found in themselves

[4b] first **failed** at R² = −0.15 on shuffled labels. The gate was testing `|R²|`, but a
negative out-of-fold R² is the *correct* no-signal result — a model fitting noise in the
training fold and being punished for it. Only a **positive** score implies leakage, so the
bound is now one-sided. Gating on the absolute value would have failed the harness for
behaving properly.

[4c] originally asserted the row bootstrap would be far too narrow, which the measurement
contradicted; the text now reports the widths and the reason they agree.

Every run writes `reports/metrics.json` with the seed, commit SHA, whether the tree was
dirty, an MD5 of the dataset, the embargo and the bootstrap count — gate **[4d]** — so any
number in this README can be traced to what produced it.

---

## The model ladder

Eight rungs, every one scored on the same 12 leave-one-session-out folds by `evaluate.py`,
every one reported — the losers especially, because a ladder that prints only its winner is
a headline rather than a result.

| Rung | R² | 95% CI | MAE |
|---|---|---|---|
| Mean of training fold *(baseline)* | −0.014 | [−0.06, −0.00] | 619.4 ms |
| Median of training fold *(baseline)* | −0.155 | [−0.29, −0.06] | 558.0 ms |
| **Best single feature** *(the bar)* | **0.207** | [+0.13, +0.26] | 539.5 ms |
| Physics, **zero** fitted parameters | −0.489 | [−0.76, −0.25] | 637.7 ms |
| Physics, 3 fitted parameters | 0.077 | [−0.00, +0.13] | 578.4 ms |
| Ridge, 23 features | 0.364 | [+0.24, +0.46] | 462.9 ms |
| **Gradient boosting** | **0.450** | [+0.34, +0.54] | **409.9 ms** |
| Grey-box: physics + GBT on its residual | 0.459 | [+0.34, +0.55] | 404.4 ms |
| 1-D CNN on the raw causal window (PyTorch) | 0.316 | [−0.01, +0.51] | 412.9 ms |

### Use gradient boosting

The grey-box has the highest point estimate, and it is **not** the winner. Scored on the same
resampled sessions, the paired difference against plain gradient boosting is
**+0.009, 95% CI [−0.027, +0.045]** — straddling zero. They are tied, and between two tied
models the simpler one wins by default. Ranking 0.459 above 0.450 and calling it a result is
exactly the habit this rebuild exists to remove, so gate **[5c]** fails the ladder if its
stated verdict disagrees with the paired test.

Against the bar, the picture is different and solid: **+0.251, 95% CI [+0.162, +0.340]**.
The 23 features earn their place; the physics prior on top of them does not.

### What the losing rungs are for

**Closed-form physics scores −0.489 — worse than predicting the mean.** This is the lag
equations with no fitting whatsoever, using the mid-range of the distribution the turbo
constants are drawn from. It fails because `J` and `V` are properties of the individual
turbo and are not observable from telemetry, so the midpoint is wrong for almost every
session. That number is the honest price of having no turbo-specific information, and it is
the floor everything else is built on.

**Fitting those same two terms lifts it to 0.077** — still under the bar. The lag law
evaluated at the tip-in instant genuinely does not determine T90, because τ falls as the
engine spools and the response integrates that whole path. This is the same finding that
retired the plan to predict `L` and `τ` separately.

**The CNN loses to a gradient booster, 0.316 against 0.450**, with an interval reaching
down to −0.01. On 397 events a sequence model has no business winning, and it does not.
v2 built three neural tiers and never ran one of them, so it never learned this; the rung is
here so the answer is on record rather than assumed. It reads the same raw window the
features are built from, and gate **[5d]** proves that window obeys the Phase 3 causality
contract — response channels frozen at `i0`, throttle given its 300 ms horizon — by
poisoning the future and requiring the tensor not to move.

---

## Phase 6 result — the demo is the pipeline

`ui_dashboard.py` put two numbers side by side and called them a comparison. They were not
comparable, because the file contained three separate copies of the truth:

| What it had of its own | Where |
|---|---|
| Its own engine simulator, with different physics from the training data | `step()` |
| Its own lag formula, `actual_lag = 150 + d_th * 2 + deficit * 0.5` | line 53 |
| Its own `rolling_mean` / `rolling_std`, not the pipeline's feature code | lines 89–92 |

The model on screen had been trained on a boost-rise surrogate; the "actual" beside it was
invented in that line 53, and it shares no term with the label the model was fitted to. A
dashboard built that way cannot be wrong in a way its author would notice, which is why this
phase is gated rather than eyeballed.

`replay.py` and `dashboard.py` replace it, and between them they contain no physics, no
simulator, no feature code and no lag formula. The replay calls:

```python
from detection import detect_tip_ins      # finds the event      - same detector
from features  import event_features      # builds the row       - same features
from labeling  import label_event         # measures what happened - same label
```

Gate **[6a]** does not take the import on trust. It checks those three names are bound to the
real functions, wraps each one in a counter, runs a replay, and requires every counter to be
non-zero: `detect_tip_ins` ×1, `event_features` ×44, `label_event` ×44. Reimplement any of
them locally — exactly the drift that produced line 53 — and the gate fails.

**Session 0, held out from training (361 events from the other 11 sessions):**

| | |
|---|---|
| Tip-ins detected live, from the throttle channel alone | 44 |
| Of those, measurable (boost reached 90% within the window) | 36 |
| MAE | **401.9 ms** |
| R² | **0.206** |
| Mean actual / mean predicted | 1023.3 ms / 1055.3 ms |

That 0.206 is lower than the headline 0.450, and it should be: 0.450 is the pooled
leave-one-session-out figure over all twelve folds, and session 0 is one of the harder ones.
The useful fact is that **the replay reproduces that fold exactly** — the same 36 events, the
same labels to the bit, predictions agreeing to within the 0.1 ms rounding the display
applies, and the same 401.9 ms. The screen is showing the number the model was scored on,
not a number computed near it.

Gate **[6b]** enforces that directly: every replayed event is matched against
`labels_detected.csv`, the file training read, and must agree exactly — 36 checked, 0
disagreements, largest difference 0.000000 ms. Gate **[6c]** confirms the session is absent
from the training set. Gate **[6d]** asks whether each prediction could have been made live:
it truncates the throttle channel at `i0 + 61` samples — 610 ms, the earliest a live system
could confirm the tip-in — re-runs the detector on that prefix, and requires the event to be
found at the same index. All 44 were; none needed future data.

The dashboard itself is a view and is tested as one. `ReplayPlayer` holds the playback cursor
and imports no Tk, so it runs headless; the validator drives it to the end of the session and
compares its running error against `replay.py` — **401.9 ms against 401.9 ms, identical**.
A view that adds nothing can't disagree with the thing it is viewing.

![Phase 6 replay](v2/reports/phase6_replay.png)

---

## Phase 7 result — what survives contact with a real car

Everything through Phase 6 was measured on telemetry this project generated. A simulator
cannot refute the pipeline built against it, so Phase 7 points the whole thing at four real
drives — a turbocharged Seat Leon, logged over 2017–2018 with a consumer OBD-II dongle, about
70 minutes of ordinary driving. The logs are from the
[KIT Automotive OBD-II dataset](https://github.com/hayatu4islam/Automotive_Diagnostics);
drop the CSVs in `v2/external_data/` and `external.py` finds them. They are read, never
trained on.

### What a real log actually gives you

| | |
|---|---|
| Channels the pipeline wants | 10 |
| Channels OBD-II carries | 5 — RPM, manifold pressure, vehicle speed, intake air temp, pedal |
| Derived | Boost = manifold pressure − barometric |
| **Not available at any price** | **TurboSpeed, ExhaustTemp, WastegatePos, FuelPW_ms** |
| Sample rate | **7.4–11.8 Hz**, against the simulator's 100 Hz |
| Resolution | integer kPa, integer km/h, quarter-RPM, 100/255 % pedal |

Boost is not an OBD-II PID. It is manifold pressure minus ambient, and the log has no
barometric channel, so 101.3 kPa is assumed. That assumption moves the reported boost value
but **not the label**: T90 is the time to 90% of a rise measured from that event's own
baseline, so a constant offset cancels exactly.

The four unavailable channels are not an oversight in the log — they are not PIDs. Turbine
speed, exhaust gas temperature, wastegate position and injector pulse width are not exposed
by a production ECU over OBD-II. `external.py` leaves them **absent** rather than zero-filling
them, and gate **[7c]** requires building a feature row from a real log to *raise*. A zero
turbine speed is a measurement, and the model would believe it.

### The pipeline runs, untuned

| | |
|---|---|
| Tip-ins detected across 4 drives | 74 |
| Of those, measurable | 18 (24%) |
| Measured T90, real car | median **1155 ms** |
| Measured T90, simulator | median 910 ms |

`detection.py` and `labeling.py` were pointed at a car they were never designed for, with no
retuning, and returned turbo lag in the right physical range — the real car's events land
inside the simulated distribution rather than beside it. Gate **[7b]** counts the calls, so
this is the pipeline's own code and not a reimplementation.

**The 24% is the interesting number.** On simulated data 75% of events are measurable; on
real data only 24% are, and the dominant failure is `not_settled` at 41%:

| outcome | real | simulated |
|---|---|---|
| `ok` | 24% | 75% |
| `not_settled` | **41%** | 8% |
| `window_too_short` | 22% | 9% |
| `no_rise` | 14% | 8% |

Real drivers modulate the pedal continuously; the simulator holds throttle for 4–8.5 s after
every tip-in, so its boost settles and a T90 exists. That is a defect in the *simulator's
driving model*, not in the labeller, and it is now [Known issue 12](#known-issues).

### What cannot be claimed

A real OBD-II log has no ground-truth turbo lag in it. Nobody instrumented that turbo. So the
model's **accuracy on real data is unmeasured**, and `external.py` refuses to pretend
otherwise — `score_real()` raises `NoGroundTruth`, and `reports/external.json` carries a null
where a real-data score would go. Gate **[7d]** fails if either changes. Phase 4 made a metric
without a baseline raise; this is a metric without a label.

### What *can* be measured: the price of the real world

The degradations the real logs exhibit — low sample rate and coarse quantisation — can be
applied to simulated data, where the truth is known. Each condition re-detects and re-labels
from scratch, so these are four runs of one pipeline rather than four models on one dataset,
and no paired test is claimed across them.

| Condition | n | R² | 95% CI | MAE |
|---|---|---|---|---|
| 100 Hz, full precision *(control)* | 397 | **0.450** | [+0.34, +0.54] | 409.9 ms |
| 10.2 Hz only | 396 | **0.219** | [+0.03, +0.37] | 448.4 ms |
| Quantised to PID resolution only | 399 | 0.447 | [+0.33, +0.54] | 411.6 ms |
| 10.2 Hz + quantised *(a real dongle)* | 389 | 0.251 | [+0.04, +0.42] | 437.8 ms |

**Sample rate costs more than half the model; resolution costs nothing.** Going from 100 Hz
to a dongle's 10 Hz takes R² from 0.450 to 0.219. Rounding every channel to its PID's
resolution takes it from 0.450 to 0.447 — inside the noise. That is a specific, actionable
split: a faster logger is worth building, a more precise one is not.

Gate **[7e]** exists because every number in that table is a difference from the control, so
the control has to be trustworthy. It re-runs the unaltered pipeline through the same
degradation harness and requires it to reproduce the committed ladder result exactly — 397
events, R² within 0.0005, MAE within 0.04 ms. If it drifted, the table would be measuring the
harness.

### And the missing channels cost nothing

Unlike the rate experiment, this one is **paired** — same events, same folds, same model,
only the input columns change — so it gets a paired interval. Seven of the 23 features die
with the four unavailable channels (`f_turbo`, `f_turbo_slope_1s`, `f_turbo_decay`,
`f_spool_ratio`, `f_exhaust_t`, `f_fuel_pw`, `f_wastegate`); the dependency map is derived by
perturbing each channel and seeing which features move, not by reading the source.

| Features | R² | 95% CI | MAE |
|---|---|---|---|
| All 23 | 0.450 | [+0.34, +0.54] | 409.9 ms |
| Only the 16 OBD-II can supply | 0.447 | [+0.32, +0.55] | 411.6 ms |
| **Paired difference** | **−0.004** | **[−0.053, +0.047]** | — |

The interval straddles zero. Dropping turbine speed, EGT, wastegate position and injector
pulse width — intuitively the most informative channels on the list — costs nothing
measurable. The caveat matters and is stated plainly: in *this simulator* turbine speed is a
deterministic function of the same state that drives boost, and boost is available. On real
hardware those channels might carry more. What this does establish is that the obvious
objection to running on OBD-II data is not the one that bites.

### The realistic ceiling

| | n | R² | 95% CI | MAE |
|---|---|---|---|---|
| 10.2 Hz, quantised, 16 features | 389 | **0.263** | [+0.09, +0.42] | 436.6 ms |

Both degradations at once. **On a real OBD-II logger this method would land near R² 0.26, not
0.45** — and the loss is almost entirely the sample rate. The way to recover it is a faster
logger (CAN at 50–100 Hz), not more exotic sensors.

![Phase 7 external validation](v2/reports/phase7_external.png)

---

## Known issues

| # | Issue | Impact |
|---|---|---|
| 1 | ~~Simulators discard the ground-truth lag they compute~~ | **Fixed (Phase 1)** — `generate_data_v3.py` writes `ground_truth.csv`; `labeling.py` recovers it at r = 0.96 |
| 2 | ~~Tip-in detector uses a percentile of `dThrottle`, which sits inside the noise band~~ | **Fixed (Phase 2)** — cumulative-rise detector; precision 3% → 97%, recall 1.00 |
| 3 | ~~v1's feature and label windows overlap~~ | **Fixed (Phase 3)** — causality proved mechanically by gate [3a] |
| 4 | ~~v1 target is 58.8% exact zeros~~ | **Fixed (Phase 3)** — one row per event, zero class removed |
| 5 | ~~v2 builds 1,440 features for 153 training rows~~ | **Fixed (Phase 3)** — 23 features for 397 rows, 17 rows per feature |
| 6 | ~~v1 fits the scaler on the full dataset before splitting~~ | **Fixed (Phase 4)** — scaler is a Pipeline step fitted inside every fold |
| 7 | ~~No baseline is printed next to any metric~~ | **Fixed (Phase 4)** — `report()` raises without one; gate [4a] proves it |
| 8 | ~~Overlapping stride-1 windows, no purging or embargo~~ | **Fixed (Phase 3/4)** — one row per event; grouped splits plus an 800-sample embargo |
| 9 | ~~`ui_dashboard.py` uses different physics and a different lag formula than training~~ | **Fixed (Phase 6)** — `dashboard.py` calls the pipeline's own detector, features and labeller; gate [6a] counts the calls and [6b] matches every on-screen "actual" to `labels_detected.csv` |
| 10 | ~~v2's true lag is nearly constant~~ | **Fixed (Phase 3b)** — per-session turbo sizing plus a real driveline; robust spread 710 ms IQR, 599 ms trimmed std |
| 11 | ~~A partial TensorFlow install crashes `turbo_lag_v5.py` on import~~ | **Moot (Phase 5)** — the rebuilt line uses PyTorch; the CNN rung runs, and loses to GBT. `turbo_lag_v5.py` is retained only as the legacy reference |
| 12 | **The simulator's driver is too obedient** — it holds throttle 4–8.5 s after every tip-in | *Found by Phase 7.* 75% of simulated events settle and yield a T90; on real logs only 24% do, `not_settled` being 41%. The labeller is fine; the driving model is not representative |
| 13 | **100 Hz is not a rate anyone logs at** | *Found by Phase 7.* Real dongles run 7–12 Hz, which costs more than half the model (R² 0.450 → 0.219). Nothing is wrong with the method, but the headline figure assumes instrumentation the target user does not have |

---

## Roadmap

**Phase 1 — Ground truth. ✅ Done.** `generate_data_v3.py` exports `true_delay_ms`,
`true_tau_ms` and `true_T90_ms` per event to a separate `ground_truth.csv` (never a feature).
`labeling.py` measures T90 from the noisy trace alone, so the method still works on real data
where no oracle exists. `validate_phase1.py` is the gate and is kept in the repo so the claim
stays checkable. Acceptance was `corr(measured, true) > 0.8`; **achieved 0.977 (0.858 with
the long tail removed), up from 0.266.** Lag spread widened to 1221 ± 809 ms.

**Phase 2 — Event detection. ✅ Done.** `detection.py` detects tip-ins from cumulative
throttle rise (≥20 points in 300 ms from a trailing-window base), causally, so the same
function can run on a live stream. The generator now also exports `ramps.csv` — every ramp
it wrote, qualifying or not — so the detector is scored against what the trace actually
contains rather than a convenient subset. Acceptance: precision and recall > 0.95 and median
index error ≤ 5 samples; **achieved 0.973 / 1.000 / 1 sample**, plus an end-to-end gate of
r ≥ 0.80 with no oracle in the loop, **achieved 0.977**.

**Phase 3 — Dataset shape. ✅ Done.** `features.py` builds one row per event from
`labels_detected.csv`: 397 rows, 23 physically-chosen features, zero class removed. Predicts
**T90**, not `L` and `τ` separately — Phase 1 showed those are not identifiable from a single
noisy step. Acceptance: causality proved by poisoning the future, no zero class, ≤ 25 finite
features with ≥ 10 rows each, no feature standing in for the target; **all four pass**.

**Phase 3b — Fix the engine model. ✅ Done.** Engine speed is now road speed times a gear
ratio, with a torque/drag vehicle model, kickdown, and `VehicleSpeed` exported. Acceptance:
`[1d]` passes on robust spread — **784 / 710 / 599 ms** — and the dataset became learnable,
leave-one-session-out R² **0.089 → 0.450**.

**Phase 4 — Honest evaluation. ✅ Done.** `evaluate.py` is the single source of every
metric: baselines enforced by an exception, leave-one-session-out plus a chronological split
with an 800-sample embargo and a naive row split as control, scaler fitted in-fold,
session-bootstrap intervals, and `reports/metrics.json` per run carrying seed, commit SHA and
dataset fingerprint. Acceptance: a baseline-free table is refused, shuffled labels score
≤ 0, every point estimate lies inside its own interval, and provenance is complete —
**all four pass**.

**Phase 5 — Model ladder. ✅ Done.** Eight rungs from the training-fold mean to a PyTorch
1-D CNN on the raw causal window, every one scored by `evaluate.py` and every one reported.
Acceptance: the whole ladder published with intervals, the top rung provably beating the
hardest baseline on a paired test, no winner declared between inseparable rungs, and the raw
window proved causally clean — **all four pass**. Result: **gradient boosting, R² 0.450
[0.34, 0.54], MAE 410 ms**, tied with the grey-box and chosen for being simpler.

**Phase 6 — Dashboard. ✅ Done.** `replay.py` plays a held-out session through the training
pipeline's own detector, feature builder and labeller; `dashboard.py` is a view over it with
no physics, no simulator and no second lag formula. Acceptance: the pipeline's functions
proved to be the ones called (by counting, not by import), the on-screen "actual" identical
to the training label, the session genuinely held out, and every prediction reproducible from
a truncated prefix — **all four pass**. Result: **MAE 401.9 ms, R² 0.206 on session 0**,
reproducing that fold of the harness exactly.

**Phase 7 — External validation. ✅ Done.** `external.py` ingests real OBD-II logs from a
turbocharged Seat Leon and runs the pipeline's own detector and labeller over them untuned.
Acceptance: the external data proved genuinely external and genuinely boosted, the pipeline's
own functions proved to be the ones called, channels the car lacks proved absent rather than
zero-filled, no accuracy claimed against unlabelled data, and the degradation harness proved
to reproduce the committed result — **all five pass**. Results: the labeller returns real
turbo lag at a median of 1155 ms with no retuning; **sample rate costs R² 0.450 → 0.219 while
quantisation costs nothing; the four unavailable channels cost −0.004 [−0.053, +0.047]**; and
the realistic ceiling on a real logger is **R² 0.263, MAE 437 ms**.

**Phase 8 — Close the two gaps Phase 7 found. ⬅ Next.** Both are in the simulator, not the
method. Give the driver model realistic pedal modulation so the measurable-event rate stops
being optimistic (issue 12), and generate at a rate the target hardware can actually reach so
the headline figure is one a real logger could reproduce (issue 13). Then re-run the ladder:
the interesting question is whether a model *trained* at 10 Hz beats one trained at 100 Hz and
deployed at 10, which is what the current numbers measure.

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
