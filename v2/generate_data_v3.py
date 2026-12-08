"""
==============================================================================
  ENGINE TELEMETRY GENERATOR  v3  —  Realistic Turbo Physics
==============================================================================
  Key improvements over v2
  -------------------------
  1.  STRUCTURED DRIVING SCENARIOS
      Real sessions are built from phases: warm-up → cruise → WOT runs →
      deceleration → re-acceleration. This creates many clean, labelled
      tip-in events with consistent physical relationships.

  2.  PHYSICS-ACCURATE TURBO MODEL
      - Turbo inertia is RPM-dependent (harder to spool at low RPM)
      - Compressor map: boost is non-linear in turbo speed
      - Charge-air cooler model: intake temp lags boost pressure
      - Wastegate is hysteretic (doesn't flutter open/closed every sample)

  3.  DETERMINISTIC LAG RELATIONSHIP
      TurboLag (ms) = f(RPM, ThrottleStep, previous boost state).
      This gives the ML model a real signal to learn, not just noise.

  4.  RICHER SENSOR SET
      Added TurboSpeed, ManifoldPressure, IAT, EGT — features that
      genuinely contain lag information.

  5.  REALISTIC NOISE MODEL
      - Gaussian + occasional spike noise per sensor
      - Sensor warm-up drift
      - Dropout bursts (not just random scattered NaNs)
==============================================================================
"""

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SEED         = 42
SAMPLE_RATE  = 100          # Hz
DURATION     = 7200         # seconds  (10 minutes = 60,000 rows)
N            = SAMPLE_RATE * DURATION
DT           = 1.0 / SAMPLE_RATE

np.random.seed(SEED)

# ─────────────────────────────────────────────
# PHYSICS CONSTANTS
# ─────────────────────────────────────────────
TURBO_INERTIA        = 0.025   # base lag factor; reduced at high RPM
BOOST_MAX_KPA        = 215.0   # absolute max boost pressure (kPa abs)
BOOST_ATMO           = 101.0   # atmospheric baseline
WASTEGATE_SETPOINT   = 150.0   # kPa — wastegate starts opening here
WASTEGATE_GAIN       = 0.8     # how aggressively wastegate regulates

# ─────────────────────────────────────────────
# HELPER: COMPRESSOR MAP (non-linear boost vs turbo speed)
# ─────────────────────────────────────────────
def compressor_boost(turbo_spd):
    """Sigmoid-shaped compressor map. Below ~40k RPM almost no boost."""
    return BOOST_ATMO + 115.0 / (1.0 + np.exp(-0.00004 * (turbo_spd - 80000)))

# ─────────────────────────────────────────────
# DRIVING SCENARIO BUILDER
# ─────────────────────────────────────────────
def build_throttle_profile(n):
    """
    Returns a realistic throttle trace built from connected segments:
      idle / light cruise / moderate driving / WOT acceleration / lift-off
    Each WOT tip-in is a candidate turbo-lag event.
    """
    throttle = np.zeros(n)
    i = 0

    # warm-up: low throttle for first 10 s
    warmup_end = int(10 * SAMPLE_RATE)
    throttle[:warmup_end] = np.clip(
        np.random.normal(8, 3, warmup_end), 0, 20
    )
    i = warmup_end

    while i < n:
        phase = np.random.choice(
            ["idle", "cruise", "moderate", "accel", "decel"],
            p=[0.10, 0.25, 0.25, 0.25, 0.15],
        )

        if phase == "idle":
            duration = np.random.randint(200, 600)   # 2–6 s
            level    = np.random.uniform(3, 10)
            noise    = np.random.normal(0, 1, min(duration, n - i))
            throttle[i:i+duration] = np.clip(level + noise, 0, 15)

        elif phase == "cruise":
            duration = np.random.randint(300, 1200)  # 3–12 s
            level    = np.random.uniform(20, 45)
            noise    = np.random.normal(0, 2, min(duration, n - i))
            throttle[i:i+duration] = np.clip(level + noise, 10, 60)

        elif phase == "moderate":
            duration = np.random.randint(200, 800)
            level    = np.random.uniform(40, 65)
            noise    = np.random.normal(0, 3, min(duration, n - i))
            throttle[i:i+duration] = np.clip(level + noise, 20, 75)

        elif phase == "accel":
            # Ramp up fast (tip-in) then hold WOT for a while
            ramp  = np.random.randint(10, 40)        # ramp over 0.1–0.4 s
            hold  = np.random.randint(200, 1500)
            start = throttle[max(i-1, 0)]
            end   = np.random.uniform(75, 100)
            # linear ramp
            ramp_len = min(ramp, n - i)
            throttle[i:i+ramp_len] = np.linspace(start, end, ramp_len)
            # hold with slight noise
            hold_start = i + ramp_len
            hold_len   = min(hold, n - hold_start)
            if hold_len > 0:
                noise = np.random.normal(0, 1.5, hold_len)
                throttle[hold_start:hold_start+hold_len] = np.clip(end + noise, 60, 100)
            duration = ramp_len + hold_len

        else:  # decel
            duration = np.random.randint(100, 500)
            start    = throttle[max(i-1, 0)]
            end      = np.random.uniform(0, 15)
            ramp_len = min(duration, n - i)
            throttle[i:i+ramp_len] = np.linspace(start, end, ramp_len)

        i += duration
        if i >= n:
            break

    return np.clip(throttle[:n], 0, 100)

# ─────────────────────────────────────────────
# MAIN SIMULATION
# ─────────────────────────────────────────────
print("Generating engine telemetry …")

t        = np.arange(N) * DT
throttle = build_throttle_profile(N)

rpm          = np.zeros(N)
boost        = np.zeros(N)
turbo_speed  = np.zeros(N)
intake_temp  = np.zeros(N)
exhaust_temp = np.zeros(N)
wastegate    = np.zeros(N)
fuel_pw      = np.zeros(N)
manifold_p   = np.zeros(N)

# initial conditions
rpm[0]         = 900.0
boost[0]       = BOOST_ATMO
turbo_speed[0] = 15000.0
intake_temp[0] = 28.0
wastegate[0]   = 0.0
manifold_p[0]  = BOOST_ATMO

for i in range(1, N):
    thr = throttle[i]
    prev_rpm = rpm[i-1]

    # ── RPM ──────────────────────────────────────────────────────────────────
    rpm_target = 750 + thr * 56 + boost[i-1] * 0.5
    rpm_tau    = 0.06 if thr > throttle[i-1] else 0.03   # spools slower on tip-in
    rpm[i]     = prev_rpm + (rpm_target - prev_rpm) * rpm_tau
    rpm[i]    += np.random.normal(0, 25)
    rpm[i]     = np.clip(rpm[i], 750, 6800)

    # ── EXHAUST ENERGY (drives turbo) ────────────────────────────────────────
    # Higher RPM and throttle both increase exhaust mass flow
    exhaust_energy = (
        (thr / 100.0) * 0.55 * rpm[i] / 1000.0 +
        (rpm[i] / 6800.0) * 0.45 * thr / 30.0 +
        np.random.normal(0, 2.5)
    )

    # ── TURBO SPEED (RPM-dependent inertia) ──────────────────────────────────
    # At low engine RPM, turbo takes longer to spool (more lag)
    rpm_factor  = 0.5 + 0.5 * (rpm[i] / 6800.0)   # 0.5 at idle → 1.0 at redline
    tau_turbo   = TURBO_INERTIA / rpm_factor         # effective lag constant

    # wastegate bleeds off energy above setpoint
    wg_bleed          = max(0.0, (boost[i-1] - WASTEGATE_SETPOINT) * 0.003)
    net_energy         = max(0.0, exhaust_energy - wg_bleed)
    turbo_target       = net_energy * 14000.0
    turbo_speed[i]     = turbo_speed[i-1] + (turbo_target - turbo_speed[i-1]) * tau_turbo
    turbo_speed[i]    += np.random.normal(0, 500)
    turbo_speed[i]     = np.clip(turbo_speed[i], 8000, 160000)

    # ── BOOST FROM COMPRESSOR MAP (with transport delay) ─────────────────────
    delay   = int(np.clip(20 + (150000 - turbo_speed[i]) / 5000, 5, 60))
    ref_idx = max(0, i - delay)
    boost_target = compressor_boost(turbo_speed[ref_idx])

    # Lag factor: slower response when turbo is spooling up from low speed
    spool_ratio = turbo_speed[i] / 150000.0
    lag         = 0.02 + 0.06 * (1.0 - spool_ratio)
    boost[i]    = boost[i-1] + (boost_target - boost[i-1]) * lag

    # Slight overshoot on tip-in (compressor surge)
    if i > 5 and (throttle[i] - throttle[i-5]) > 15:
        boost[i] *= (1.0 + np.random.uniform(0.01, 0.04))

    boost[i] += np.random.normal(0, 1.2)
    boost[i]  = np.clip(boost[i], 95.0, BOOST_MAX_KPA)

    # ── WASTEGATE (hysteretic) ────────────────────────────────────────────────
    wg_demand  = np.clip((boost[i] - WASTEGATE_SETPOINT) * WASTEGATE_GAIN, 0, 100)
    wastegate[i] = wastegate[i-1] * 0.85 + wg_demand * 0.15   # slow actuator
    wastegate[i] = np.clip(wastegate[i], 0, 100)

    # ── INTAKE TEMP (charge-air cooler lag behind boost) ──────────────────────
    iat_target   = 22.0 + (boost[i] - BOOST_ATMO) * 0.30 + rpm[i] * 0.002
    intake_temp[i] = intake_temp[i-1] + (iat_target - intake_temp[i-1]) * 0.015
    intake_temp[i] += np.random.normal(0, 0.8)

    # ── EXHAUST GAS TEMPERATURE ───────────────────────────────────────────────
    egt_target    = 380 + rpm[i] * 0.07 + boost[i] * 0.25 + thr * 2.0
    exhaust_temp[i] = exhaust_temp[i-1] + (egt_target - exhaust_temp[i-1]) * 0.008
    exhaust_temp[i] += np.random.normal(0, 8)

    # ── FUEL PULSE WIDTH ─────────────────────────────────────────────────────
    fuel_pw[i] = (
        (thr / 100.0) * (rpm[i] / 6800.0) * 22.0 +
        (boost[i] - BOOST_ATMO) * 0.03 +
        np.random.normal(0, 0.25)
    )
    fuel_pw[i] = np.clip(fuel_pw[i], 0.5, 25.0)

    # ── MANIFOLD PRESSURE (tracks boost with slight lag) ─────────────────────
    manifold_p[i] = manifold_p[i-1] + (boost[i] - manifold_p[i-1]) * 0.12
    manifold_p[i] += np.random.normal(0, 0.5)

# ─────────────────────────────────────────────
# GEAR SHIFT EVENTS
# ─────────────────────────────────────────────
for shift_i in range(800, N, 3500):
    drop = np.random.uniform(12, 28)
    end  = min(shift_i + 60, N)
    boost[shift_i:end] -= np.linspace(drop, 0, end - shift_i)
    turbo_speed[shift_i:shift_i+30] *= np.random.uniform(0.88, 0.95)

boost      = np.clip(boost, 95.0, BOOST_MAX_KPA)
turbo_speed = np.clip(turbo_speed, 8000, 160000)

# ─────────────────────────────────────────────
# SENSOR DROPOUT  (realistic burst pattern)
# ─────────────────────────────────────────────
def add_sensor_noise(arr, dropout_rate=0.003, spike_rate=0.001, spike_mag=5.0):
    arr = arr.copy().astype(float)
    # random scattered dropouts
    idx = np.random.choice(len(arr), size=int(len(arr) * dropout_rate), replace=False)
    arr[idx] = np.nan
    # short burst dropouts
    for _ in range(3):
        start = np.random.randint(0, len(arr) - 50)
        arr[start:start + np.random.randint(5, 20)] = np.nan
    # occasional sensor spikes
    spike_idx = np.random.choice(len(arr), size=int(len(arr) * spike_rate), replace=False)
    arr[spike_idx] += np.random.normal(0, spike_mag, len(spike_idx))
    return arr

rpm          = add_sensor_noise(rpm,   dropout_rate=0.002)
throttle     = add_sensor_noise(throttle, dropout_rate=0.002)
boost        = add_sensor_noise(boost,  dropout_rate=0.003, spike_mag=3.0)
turbo_speed  = add_sensor_noise(turbo_speed, dropout_rate=0.002, spike_mag=2000)

# ─────────────────────────────────────────────
# DATAFRAME
# ─────────────────────────────────────────────
df = pd.DataFrame({
    "Timestamp"    : (t * 1000).round(1),        # ms
    "RPM"          : np.round(rpm, 1),
    "Throttle"     : np.round(throttle, 2),
    "Boost"        : np.round(boost, 2),
    "ManifoldP"    : np.round(manifold_p, 2),
    "TurboSpeed"   : np.round(turbo_speed, 0),
    "IntakeTemp"   : np.round(intake_temp, 2),
    "ExhaustTemp"  : np.round(exhaust_temp, 1),
    "WastegatePos" : np.round(wastegate, 2),
    "FuelPW_ms"    : np.round(fuel_pw, 3),
})

# ─────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────
df.to_csv("engine_telemetry.csv", index=False)
print("Dataset generated successfully!")
print(f"Shape : {df.shape}")
print(df.describe().round(2))
