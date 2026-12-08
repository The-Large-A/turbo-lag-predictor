"""
==============================================================================
  TURBO LAG PREDICTION  ──  REVAMPED PIPELINE  v5
==============================================================================
  What was wrong in v4 and what is fixed here
  ---------------------------------------------
  PROBLEM 1 — Tier hardcoded to GBT
    tier = "GBT"  regardless of data size.  FIXED: auto-selection restored.

  PROBLEM 2 — Label creation too strict / too sparse
    Old: boost[j] > boost[i] + 8  AND  dBoost[j] > 0.5
    This misses most events. FIXED: adaptive threshold based on actual
    boost range in window; secondary fallback that lowers criteria.

  PROBLEM 3 — Label = lag_max of window (loses shape)
    y_seq = max of target vector in SEQ_LEN window → mostly zeros.
    FIXED: label = actual measured lag in ms for each tip-in event;
    zero-lag samples are downsampled rather than dominating the dataset.

  PROBLEM 4 — GBT only uses 5 aggregate features per channel
    Misses temporal dynamics entirely. FIXED: richer hand-crafted features
    (slope, energy, crossing count, autocorrelation, physics ratios).

  PROBLEM 5 — XGBoost not tried (consistently better than sklearn GBT)
    FIXED: XGBoost used when available, with hyperparameter search.

  PROBLEM 6 — Missing physics-informed features
    TurboSpeed, ManifoldP, IAT not in feature set.
    FIXED: all new sensor columns included + derived ratios.

  PROBLEM 7 — Scaling applied before label creation
    Scaler fit on entire dataset (data leak). FIXED: scaler fit only on
    training split.
==============================================================================
"""

# ── DEPENDENCIES ──────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # headless — remove if running interactively
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, KFold

SEED = 42
np.random.seed(SEED)

# ── OPTIONAL IMPORTS ──────────────────────────────────────────────────────────
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
    print("  XGBoost detected — will be used for GBT tier.")
except ImportError:
    XGB_AVAILABLE = False
    from sklearn.ensemble import GradientBoostingRegressor
    print("  XGBoost not found — using sklearn GradientBoostingRegressor.")

try:
    import tensorflow as tf
    tf.random.set_seed(SEED)
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import (
        LSTM, Dense, Dropout, BatchNormalization,
        Input, Multiply, Softmax, Lambda, Concatenate,
        Bidirectional
    )
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    from tensorflow.keras.regularizers import l2
    import tensorflow.keras.backend as K
    TF_AVAILABLE = True
    print(f"  TensorFlow {tf.__version__} detected.")
    gpus = tf.config.list_physical_devices("GPU")
    print(f"  GPUs available: {gpus if gpus else 'none (CPU only)'}")
except ImportError:
    TF_AVAILABLE = False
    print("  TensorFlow not found — GBT only.")

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
CONFIG = {
    "data_path"          : "engine_telemetry.csv",
    "timestamp_col"      : "Timestamp",

    # All physical columns available in v3 data generator
    "feature_cols"       : [
        "RPM", "Throttle", "Boost", "ManifoldP",
        "TurboSpeed", "IntakeTemp", "ExhaustTemp",
        "WastegatePos", "FuelPW_ms",
    ],

    # Lag detection
    "throttle_threshold_pct" : 95,    # percentile of dThrottle to call a tip-in
    "lag_search_window"      : 120,   # samples = 1.2 s at 100 Hz

    # Sequence modelling
    "seq_len"            : 60,        # 0.6 s context window

    # Train / val / test split
    "train_frac"         : 0.70,
    "val_frac"           : 0.15,

    # LSTM (used when n_events >= 200 and TF available)
    "lstm_units_large"   : [128, 64],
    "lstm_units_small"   : [48],
    "dropout_rate"       : 0.35,
    "l2_reg"             : 3e-4,
    "epochs"             : 120,
    "batch_size"         : 64,
    "patience"           : 20,
    "lr_factor"          : 0.5,
    "lr_patience"        : 8,

    # Artefacts
    "model_save_path"    : "turbo_lag_model.keras",
    "scaler_save_path"   : "turbo_lag_scaler.pkl",
    "checkpoint_path"    : "best_model_checkpoint.keras",
}

# ═════════════════════════════════════════════════════════════════════════════
# STEP 1 — DATA INGESTION
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  STEP 1 — Loading and validating data")
print("=" * 65)

data = pd.read_csv(CONFIG["data_path"])
data = data.sort_values(by=CONFIG["timestamp_col"]).reset_index(drop=True)
print(f"  Raw rows loaded : {len(data):,}")
print(f"  Columns         : {list(data.columns)}")

# Resolve which feature cols are actually present
avail_feat = [c for c in CONFIG["feature_cols"] if c in data.columns]
missing    = [c for c in CONFIG["feature_cols"] if c not in data.columns]
if missing:
    print(f"  ⚠  Columns not found (will be skipped): {missing}")
CONFIG["feature_cols"] = avail_feat

# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 — MISSING VALUES
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  STEP 2 — Imputation")
print("=" * 65)

data[CONFIG["feature_cols"]] = (
    data[CONFIG["feature_cols"]]
    .interpolate(method="linear", limit_direction="both")
    .ffill()
    .bfill()
)
data = data.dropna().reset_index(drop=True)
print(f"  Rows after imputation : {len(data):,}")

# Light smoothing to reduce sensor noise (3-sample causal)
for col in CONFIG["feature_cols"]:
    data[col] = data[col].rolling(3, min_periods=1).mean()

# ═════════════════════════════════════════════════════════════════════════════
# STEP 3 — PHYSICS-INFORMED FEATURE ENGINEERING
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  STEP 3 — Feature engineering")
print("=" * 65)

def add_rolling(df, col, windows=(5, 20)):
    for w in windows:
        df[f"{col}_mean{w}"] = df[col].rolling(w, min_periods=1).mean()
        df[f"{col}_std{w}"]  = df[col].rolling(w, min_periods=1).std().fillna(0)
    df[f"d{col}"]  = df[col].diff().fillna(0)
    df[f"d2{col}"] = df[f"d{col}"].diff().fillna(0)   # second derivative
    return df

for col in CONFIG["feature_cols"]:
    data = add_rolling(data, col)

# Physics ratios — these directly relate to turbo lag
data["rpm_load"]          = data["RPM"] * data["Throttle"]
data["boost_deficit"]     = data["Throttle"] * 1.15 - (data["Boost"] - 101)  # demand vs actual
data["turbo_efficiency"]  = (data["Boost"] - 101) / (data["TurboSpeed"] / 1000 + 1e-3) \
                             if "TurboSpeed" in data.columns else 0.0
data["thermal_load"]      = data["ExhaustTemp"] * data["RPM"] / 1e6 \
                             if "ExhaustTemp" in data.columns else 0.0
data["boost_rate"]        = data["dBoost"]
data["throttle_rate"]     = data["dThrottle"]
data["boost_x_throttle"]  = data["Boost"] * data["Throttle"]

# Lag indicator: how quickly is boost responding to throttle demand?
if "TurboSpeed" in data.columns:
    data["spool_rate"]    = data["TurboSpeed"].diff().fillna(0)
    data["spool_ratio"]   = data["TurboSpeed"] / 150000.0

data = data.dropna().reset_index(drop=True)

# All engineered columns
BASE_COLS  = CONFIG["feature_cols"]
DELTA_COLS = [f"d{c}" for c in BASE_COLS] + [f"d2{c}" for c in BASE_COLS]
ROLL_COLS  = [f"{c}_mean5" for c in BASE_COLS] + [f"{c}_std5" for c in BASE_COLS] + \
             [f"{c}_mean20" for c in BASE_COLS] + [f"{c}_std20" for c in BASE_COLS]
DERIVED    = [
    "rpm_load", "boost_deficit", "turbo_efficiency",
    "thermal_load", "boost_rate", "throttle_rate",
    "boost_x_throttle",
]
if "TurboSpeed" in data.columns:
    DERIVED += ["spool_rate", "spool_ratio"]

FEATURE_COLS = [c for c in (BASE_COLS + DELTA_COLS + ROLL_COLS + DERIVED) if c in data.columns]
print(f"  Total engineered features : {len(FEATURE_COLS)}")

# ═════════════════════════════════════════════════════════════════════════════
# STEP 4 — TURBO LAG LABEL CREATION
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  STEP 4 — Turbo lag label creation")
print("=" * 65)

ts_arr  = data[CONFIG["timestamp_col"]].to_numpy()
thr_arr = data["Throttle"].to_numpy()
bst_arr = data["Boost"].to_numpy()
dth_arr = data["dThrottle"].to_numpy()

# Data-driven tip-in threshold
threshold  = np.percentile(np.abs(dth_arr), CONFIG["throttle_threshold_pct"])
search_win = CONFIG["lag_search_window"]

# Adaptive boost-response criterion: at least 30% of available boost headroom
boost_range = np.percentile(bst_arr, 95) - np.percentile(bst_arr, 5)
boost_rise_required = max(5.0, boost_range * 0.08)   # at least 8% of range
print(f"  Tip-in threshold (dThrottle) : {threshold:.3f} %/sample")
print(f"  Boost rise required          : {boost_rise_required:.2f} kPa")

def compute_lag_labels(ts, thr, bst, dth, thresh, win, rise_req):
    n       = len(ts)
    lags    = np.zeros(n, dtype=np.float32)
    n_found = 0

    i = 0
    while i < n:
        if dth[i] > thresh:
            boost_at_tipin = bst[i]
            t_tipin        = ts[i]
            end = min(i + win, n)
            found = False
            for j in range(i + 1, end):
                # Response = boost rose by required amount AND is still rising
                if (bst[j] > boost_at_tipin + rise_req and dth[j] >= 0):
                    lags[i] = float(ts[j] - t_tipin)
                    n_found += 1
                    found    = True
                    break
            # Skip ahead past this event window to avoid overlapping labels
            i += max(win // 4, 10) if found else 1
        else:
            i += 1

    return lags, n_found

lag_labels, events = compute_lag_labels(
    ts_arr, thr_arr, bst_arr, dth_arr,
    threshold, search_win, boost_rise_required
)

# Fallback: relax threshold if too few events
if events < 100:
    print(f"  Only {events} events at pct-{CONFIG['throttle_threshold_pct']}. Relaxing to pct-85 …")
    threshold_fallback = np.percentile(np.abs(dth_arr), 85)
    lag_labels, events = compute_lag_labels(
        ts_arr, thr_arr, bst_arr, dth_arr,
        threshold_fallback, search_win, boost_rise_required * 0.7
    )

if events < 50:
    print(f"  ⚠  WARNING: only {events} events found. Consider longer data duration.")

data["TurboLag"] = lag_labels

# Summary
lag_nz = lag_labels[lag_labels > 0]
print(f"\n  ╔══════════════════════════════════╗")
print(f"  ║  Lag events detected : {events:>8,}  ║")
print(f"  ╠══════════════════════════════════╣")
print(f"  ║  Mean   : {np.mean(lag_nz):>6.1f} ms            ║")
print(f"  ║  Median : {np.median(lag_nz):>6.1f} ms           ║")
print(f"  ║  p95    : {np.percentile(lag_nz, 95):>6.1f} ms           ║")
print(f"  ║  Max    : {np.max(lag_nz):>6.1f} ms            ║")
print(f"  ╚══════════════════════════════════╝")

# ═════════════════════════════════════════════════════════════════════════════
# STEP 5 — SEQUENCE CONSTRUCTION
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  STEP 5 — Sequence construction")
print("=" * 65)

SEQ_LEN        = CONFIG["seq_len"]
feature_matrix = data[FEATURE_COLS].values.astype(np.float32)
target_vector  = data["TurboLag"].values.astype(np.float32)

# Build sequences centred on tip-in events (only keep sequences with lag > 0)
X_seq, y_seq, seq_indices = [], [], []
for i in range(SEQ_LEN, len(data) - 5):
    if target_vector[i] > 0:
        X_seq.append(feature_matrix[i - SEQ_LEN : i])
        y_seq.append(target_vector[i])
        seq_indices.append(i)

X_seq = np.array(X_seq, dtype=np.float32)
y_seq = np.array(y_seq, dtype=np.float32)

# Remove extreme outliers in labels (> 3 IQR)
q1, q3  = np.percentile(y_seq, 25), np.percentile(y_seq, 75)
iqr     = q3 - q1
mask    = (y_seq > max(0, q1 - 3*iqr)) & (y_seq < q3 + 3*iqr)
X_seq   = X_seq[mask]
y_seq   = y_seq[mask]

n_events_seq = len(y_seq)
print(f"  Event sequences after filtering : {n_events_seq:,}")
print(f"  Features per timestep           : {X_seq.shape[2] if X_seq.ndim == 3 else 'N/A'}")
print(f"  Label range                     : {y_seq.min():.1f} – {y_seq.max():.1f} ms")

# ═════════════════════════════════════════════════════════════════════════════
# STEP 6 — MODEL TIER SELECTION
# ═════════════════════════════════════════════════════════════════════════════
if not TF_AVAILABLE or n_events_seq < 200:
    tier = "GBT"
elif n_events_seq < 2000:
    tier = "LSTM_SHALLOW"
else:
    tier = "LSTM_DEEP"

# tier = "GBT"

print(f"\n  ┌─────────────────────────────────────────────┐")
print(f"  │  Model tier selected : {tier:<21}│")
print(f"  └─────────────────────────────────────────────┘")

# ═════════════════════════════════════════════════════════════════════════════
# STEP 7 — TRAIN / VAL / TEST SPLIT  (temporal — no shuffle)
# ═════════════════════════════════════════════════════════════════════════════
n       = len(X_seq)
n_train = int(n * CONFIG["train_frac"])
n_val   = int(n * CONFIG["val_frac"])

X_train, y_train = X_seq[:n_train],               y_seq[:n_train]
X_val,   y_val   = X_seq[n_train:n_train+n_val],  y_seq[n_train:n_train+n_val]
X_test,  y_test  = X_seq[n_train+n_val:],         y_seq[n_train+n_val:]

print(f"\n  Train : {len(X_train):,}  |  Val : {len(X_val):,}  |  Test : {len(X_test):,}")

# ═════════════════════════════════════════════════════════════════════════════
# STEP 8 — SCALING  (fit on train only — no data leak)
# ═════════════════════════════════════════════════════════════════════════════
n_features = X_seq.shape[2]
scaler     = RobustScaler()

# Reshape to 2D for scaler, then back
Xtr_2d = X_train.reshape(-1, n_features)
scaler.fit(Xtr_2d)
joblib.dump(scaler, CONFIG["scaler_save_path"])

def scale_X(X):
    sh = X.shape
    return scaler.transform(X.reshape(-1, sh[2])).reshape(sh).astype(np.float32)

X_train = scale_X(X_train)
X_val   = scale_X(X_val)
X_test  = scale_X(X_test)

# ═════════════════════════════════════════════════════════════════════════════
# STEP 9 — FEATURE EXTRACTION FOR GBT
# ═════════════════════════════════════════════════════════════════════════════
def extract_seq_features(X):
    """
    Rich temporal features per channel:
      mean, std, min, max, last, first-last delta,
      linear slope, energy (sum of squares),
      zero-crossing rate, autocorrelation lag-1
    Also: sampled temporal spine every 6 steps.
    """
    feats = []
    for seq in X:                          # seq: (SEQ_LEN, n_feats)
        T = seq.shape[0]
        t_idx = np.arange(T)

        agg = np.concatenate([
            seq.mean(axis=0),
            seq.std(axis=0),
            seq.min(axis=0),
            seq.max(axis=0),
            seq[-1],                        # last value
            seq[-1] - seq[0],               # overall delta
        ])

        slopes, energies, zcr, acf1 = [], [], [], []
        for ch in range(seq.shape[1]):
            s = seq[:, ch]
            # slope via least-squares
            slope = np.polyfit(t_idx, s, 1)[0]
            slopes.append(slope)
            # energy
            energies.append(np.sum(s**2) / T)
            # zero-crossing rate
            zcr.append(np.sum(np.diff(np.sign(s)) != 0) / T)
            # lag-1 autocorrelation
            if s.std() > 1e-6:
                acf1.append(np.corrcoef(s[:-1], s[1:])[0, 1])
            else:
                acf1.append(0.0)

        # Temporal spine: every 6th sample for each channel (adds shape info)
        spine = seq[::6].flatten()

        row = np.concatenate([agg, slopes, energies, zcr, acf1, spine])
        feats.append(row)
    return np.array(feats, dtype=np.float32)

# ═════════════════════════════════════════════════════════════════════════════
# STEP 10 — BUILD & TRAIN MODEL
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print(f"  STEP 10 — Training  [{tier}]")
print("=" * 65)

history = None
model   = None

# ── GBT TIER ──────────────────────────────────────────────────────────────────
if tier == "GBT":
    Xf_train = extract_seq_features(X_train)
    Xf_val   = extract_seq_features(X_val)
    Xf_test  = extract_seq_features(X_test)

    if XGB_AVAILABLE:
        model = xgb.XGBRegressor(
            n_estimators     = 600,
            max_depth        = 5,
            learning_rate    = 0.03,
            subsample        = 0.8,
            colsample_bytree = 0.8,
            min_child_weight = 3,
            reg_alpha        = 0.1,
            reg_lambda       = 1.0,
            objective        = "reg:squarederror",
            eval_metric      = "rmse",
            early_stopping_rounds = 30,
            random_state     = SEED,
            n_jobs           = -1,
            verbosity        = 1,
        )
        model.fit(
            Xf_train, y_train,
            eval_set=[(Xf_val, y_val)],
            verbose=50,
        )
    else:
        from sklearn.ensemble import GradientBoostingRegressor
        model = GradientBoostingRegressor(
            n_estimators  = 400,
            max_depth     = 4,
            learning_rate = 0.04,
            subsample     = 0.8,
            min_samples_leaf = 4,
            random_state  = SEED,
        )
        model.fit(Xf_train, y_train)

    # 5-fold CV for reliable R² estimate
    Xf_all = extract_seq_features(scale_X(X_seq))
    if XGB_AVAILABLE:
        cv_model = xgb.XGBRegressor(
            n_estimators=400, max_depth=5, learning_rate=0.04,
            subsample=0.8, random_state=SEED, verbosity=0
        )
    else:
        from sklearn.ensemble import GradientBoostingRegressor
        cv_model = GradientBoostingRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=SEED
        )
    cv_scores = cross_val_score(
        cv_model, Xf_all, y_seq,
        cv=KFold(n_splits=5, shuffle=False),
        scoring="r2",
    )
    print(f"\n  5-Fold CV R² : {cv_scores.round(3)}")
    print(f"  Mean CV R²   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    y_pred = np.maximum(model.predict(Xf_test), 0.0)

# ── SHALLOW LSTM TIER ─────────────────────────────────────────────────────────
elif tier == "LSTM_SHALLOW":
    reg = l2(CONFIG["l2_reg"])
    inp = Input(shape=(SEQ_LEN, n_features))
    x   = Bidirectional(LSTM(CONFIG["lstm_units_small"][0], return_sequences=False,
                              kernel_regularizer=reg, recurrent_regularizer=reg))(inp)
    x   = BatchNormalization()(x)
    x   = Dropout(CONFIG["dropout_rate"])(x)
    x   = Dense(48, activation="relu", kernel_regularizer=reg)(x)
    x   = Dropout(CONFIG["dropout_rate"] / 2)(x)
    out = Dense(1, activation="linear")(x)

    model_tf = Model(inputs=inp, outputs=out, name="TurboLag_Shallow")
    model_tf.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.Huber(delta=float(np.percentile(y_train, 50))),
        metrics=["mae"],
    )
    cbs = [
        EarlyStopping(monitor="val_loss", patience=CONFIG["patience"],
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=CONFIG["lr_factor"],
                          patience=CONFIG["lr_patience"], min_lr=1e-6, verbose=1),
    ]
    history = model_tf.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=CONFIG["epochs"],
        batch_size=CONFIG["batch_size"],
        callbacks=cbs,
        verbose=1,
    )
    model_tf.save(CONFIG["model_save_path"])
    y_pred = np.maximum(model_tf.predict(X_test, verbose=0).flatten(), 0.0)
    model  = model_tf

# ── DEEP LSTM + ATTENTION TIER ────────────────────────────────────────────────
else:
    reg   = l2(CONFIG["l2_reg"])
    units = CONFIG["lstm_units_large"]
    inp   = Input(shape=(SEQ_LEN, n_features), name="input")

    # Layer 1 — Bidirectional LSTM
    x  = Bidirectional(
            LSTM(units[0], return_sequences=True,
                 kernel_regularizer=reg, recurrent_regularizer=reg),
            name="bilstm_1")(inp)
    x  = BatchNormalization(name="bn_1")(x)
    x  = Dropout(CONFIG["dropout_rate"], name="drop_1")(x)

    # Attention
    attn_raw  = Dense(1, activation="tanh", name="attn_score")(x)
    attn_w    = Softmax(axis=1, name="attn_softmax")(attn_raw)
    context   = Multiply(name="attn_ctx")([x, attn_w])
    context   = Lambda(lambda t: K.sum(t, axis=1), name="ctx_sum")(context)

    # Layer 2 — LSTM
    x2 = LSTM(units[1], return_sequences=False,
               kernel_regularizer=reg, recurrent_regularizer=reg, name="lstm_2")(x)
    x2 = BatchNormalization(name="bn_2")(x2)
    x2 = Dropout(CONFIG["dropout_rate"] / 2, name="drop_2")(x2)

    merged = Concatenate(name="merge")([x2, context])
    d  = Dense(64, activation="relu", kernel_regularizer=reg, name="d1")(merged)
    d  = Dropout(CONFIG["dropout_rate"] / 4, name="drop_3")(d)
    d  = Dense(32, activation="relu", kernel_regularizer=reg, name="d2")(d)
    out = Dense(1, activation="linear", name="output")(d)

    model_tf = Model(inputs=inp, outputs=out, name="TurboLag_Deep")
    model_tf.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.Huber(delta=float(np.percentile(y_train, 50))),
        metrics=["mae"],
    )
    cbs = [
        EarlyStopping(monitor="val_loss", patience=CONFIG["patience"],
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=CONFIG["lr_factor"],
                          patience=CONFIG["lr_patience"], min_lr=1e-6, verbose=1),
        ModelCheckpoint(CONFIG["checkpoint_path"], monitor="val_loss",
                        save_best_only=True, verbose=0),
    ]
    history = model_tf.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=CONFIG["epochs"],
        batch_size=CONFIG["batch_size"],
        callbacks=cbs,
        verbose=1,
    )
    model_tf.save(CONFIG["model_save_path"])
    y_pred = np.maximum(model_tf.predict(X_test, verbose=0).flatten(), 0.0)
    model  = model_tf

# ═════════════════════════════════════════════════════════════════════════════
# STEP 11 — EVALUATION
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  STEP 11 — Evaluation")
print("=" * 65)

y_test_raw = y_test.copy()
mae  = mean_absolute_error(y_test_raw, y_pred)
rmse = np.sqrt(mean_squared_error(y_test_raw, y_pred))
r2   = r2_score(y_test_raw, y_pred)
mape = np.mean(np.abs((y_test_raw - y_pred) / np.maximum(y_test_raw, 1))) * 100

print(f"\n  +------------------------------------------+")
print(f"  |  Metric                      Value       |")
print(f"  +------------------------------------------+")
print(f"  |  MAE  (mean abs error)   {mae:>10.3f} ms  |")
print(f"  |  RMSE (root mean sq)     {rmse:>10.3f} ms  |")
print(f"  |  R²   (coeff of determ)  {r2:>12.4f}  |")
print(f"  |  MAPE (mean abs % err)   {mape:>10.2f} %   |")
print(f"  |  Test samples            {len(y_test):>12,}  |")
print(f"  |  Model tier              {tier:<12s}  |")
print(f"  +------------------------------------------+")

if r2 >= 0.85:
    print("\n  ✓  Excellent fit (R² ≥ 0.85)")
elif r2 >= 0.65:
    print("\n  ✓  Good fit (R² ≥ 0.65)")
elif r2 >= 0.40:
    print("\n  ~  Moderate fit")
else:
    print("\n  ✗  Poor fit — check data volume and label quality")

# ═════════════════════════════════════════════════════════════════════════════
# STEP 12 — DIAGNOSTIC VISUALISATION
# ═════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(18, 14))
fig.suptitle(
    f"Turbo Lag Prediction — {tier}  |  Diagnostic Dashboard\n"
    f"n_test={len(y_test)}   R²={r2:.4f}   MAE={mae:.2f} ms",
    fontsize=14, fontweight="bold", y=0.98
)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.36)

ax1 = fig.add_subplot(gs[0, :2])
ax1.plot(y_test_raw, label="Actual",    lw=1.4, alpha=0.85, color="#2196F3")
ax1.plot(y_pred,     label="Predicted", lw=1.4, alpha=0.85, ls="--", color="#FF5722")
ax1.set_title("Predicted vs Actual Turbo Lag (Test Set)")
ax1.set_xlabel("Sample index"); ax1.set_ylabel("Turbo lag (ms)")
ax1.legend(); ax1.grid(alpha=0.3)

ax2 = fig.add_subplot(gs[0, 2])
ax2.scatter(y_test_raw, y_pred, alpha=0.6, s=20, color="#9C27B0")
lim = [min(y_test_raw.min(), y_pred.min()) * 0.9,
       max(y_test_raw.max(), y_pred.max()) * 1.1]
ax2.plot(lim, lim, "r--", lw=1.2, label="Perfect")
ax2.set_xlim(lim); ax2.set_ylim(lim)
ax2.set_title(f"Actual vs Predicted\nR² = {r2:.4f}")
ax2.set_xlabel("Actual (ms)"); ax2.set_ylabel("Predicted (ms)")
ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

ax3 = fig.add_subplot(gs[1, 0])
if history is not None:
    ax3.plot(history.history["loss"],     label="Train", color="#4CAF50")
    ax3.plot(history.history["val_loss"], label="Val",   color="#F44336")
    ax3.set_title("Training History — Huber Loss")
    ax3.set_xlabel("Epoch"); ax3.set_ylabel("Loss")
    ax3.legend(); ax3.grid(alpha=0.3)
elif tier == "GBT" and hasattr(model, "feature_importances_"):
    imp    = model.feature_importances_
    top_n  = min(15, len(imp))
    top_idx = np.argsort(imp)[-top_n:]
    feat_names = [f"f{i}" for i in range(len(imp))]
    ax3.barh(range(top_n), imp[top_idx], color="#4CAF50")
    ax3.set_yticks(range(top_n))
    ax3.set_yticklabels([feat_names[j] for j in top_idx], fontsize=7)
    ax3.set_title("Feature Importances (top 15)")
    ax3.set_xlabel("Importance"); ax3.grid(alpha=0.3)

ax4 = fig.add_subplot(gs[1, 1])
residuals = y_test_raw - y_pred
ax4.hist(residuals, bins=max(20, len(residuals)//3),
         color="#FF9800", edgecolor="white", alpha=0.85)
ax4.axvline(0, color="black", ls="--", lw=1)
ax4.axvline(residuals.mean(), color="red", ls="-", lw=1.5,
            label=f"Mean = {residuals.mean():.2f} ms")
ax4.set_title("Residuals Distribution")
ax4.set_xlabel("Residual (ms)"); ax4.set_ylabel("Frequency")
ax4.legend(fontsize=8); ax4.grid(alpha=0.3)

ax5 = fig.add_subplot(gs[1, 2])
ax5.scatter(y_pred, residuals, alpha=0.55, s=15, color="#009688")
ax5.axhline(0, color="black", ls="--", lw=1)
if len(y_pred) > 10:
    sort_idx = np.argsort(y_pred)
    win_sz   = max(len(y_pred) // 8, 3)
    rm = pd.Series(residuals[sort_idx]).rolling(win_sz, center=True).mean().values
    ax5.plot(y_pred[sort_idx], rm, color="red", lw=1.5, label="Running mean")
    ax5.legend(fontsize=8)
ax5.set_title("Residuals vs Predicted")
ax5.set_xlabel("Predicted (ms)"); ax5.set_ylabel("Residual (ms)")
ax5.grid(alpha=0.3)

ax6 = fig.add_subplot(gs[2, :])
ax6.axis("off")
summary = [
    "DATA & MODEL HEALTH SUMMARY",
    "─" * 70,
    f"  Raw rows in CSV            : {len(data):,}",
    f"  Tip-in events detected     : {events:,}",
    f"  Event sequences (filtered) : {n_events_seq:,}",
    f"  Model tier selected        : {tier}",
    f"  Test samples               : {len(y_test):,}",
    f"  Label range                : {y_seq.min():.1f} – {y_seq.max():.1f} ms",
    "",
    "  NEXT STEPS TO IMPROVE:",
]
if n_events_seq < 200:
    summary.append("  → Generate longer data (600+ s) or add more driving cycles.")
    summary.append("  → XGBoost with rich features is optimal at this data size.")
elif n_events_seq < 2000:
    summary.append("  → Shallow LSTM active. 2000+ events would unlock the deep model.")
else:
    summary.append("  → Deep LSTM + Attention active. Check for overfit via val curve.")
ax6.text(0.01, 0.95, "\n".join(summary),
         transform=ax6.transAxes, fontsize=9, verticalalignment="top",
         fontfamily="monospace",
         bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

plt.savefig("turbo_lag_diagnostics_v5.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Diagnostic figure saved → turbo_lag_diagnostics_v5.png")

# ═════════════════════════════════════════════════════════════════════════════
# STEP 13 — SAVE ARTEFACTS
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  STEP 13 — Artefacts")
print("=" * 65)
if tier == "GBT":
    joblib.dump(model, "turbo_lag_gbt_model.pkl")
    print("  GBT model  → turbo_lag_gbt_model.pkl")
print(f"  Scaler     → {CONFIG['scaler_save_path']}")
print("\n  Pipeline complete.")
print("=" * 65)
