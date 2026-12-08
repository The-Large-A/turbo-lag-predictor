"""
==============================================================================
  ENGINE TELEMETRY GENERATOR  —  v3, Phase 1 revision
==============================================================================
  WHAT CHANGED IN THIS REVISION (and why)
  ---------------------------------------
  The previous revision computed the turbo's transport delay and spool rate at
  every timestep, used them, and then discarded them.  The training pipeline
  had to re-derive a substitute label by timing how long boost took to rise a
  fixed 8 kPa after a throttle-derivative spike.  Measured against the values
  this file already knew, that substitute correlated with real turbo lag at
  r = +0.02.  Everything downstream inherited that defect.

  1.  GROUND TRUTH IS NOW EXPORTED                                    [1a]
      A second file, ground_truth.csv, carries one row per tip-in event with
      the lag the simulator actually produced.  It is keyed by (session_id,
      event_id) and is deliberately kept OUT of engine_telemetry.csv so that
      an oracle column cannot drift into the feature matrix by accident.

      The headline oracle, true_T90_ms, is measured on a NOISE-FREE copy of
      the boost trace.  It is therefore the real observable, not a formula:
      the time from the throttle step until clean boost first reaches 90% of
      its post-event plateau.  true_delay_ms and true_tau_ms record the two
      underlying physical terms for models that predict them separately.

  2.  PHYSICALLY-GROUNDED LAG TERMS                                   [1d]
      The old lag terms were weak functions of one near-constant state, so
      the true lag only spanned 587 +/- 12 ms - there was nothing to predict.
      They are now derived the way a mean-value engine model derives them:

        spool time constant   tau   ~  turbo inertia / exhaust power
        transport dead time   L     ~  manifold volume / volumetric flow

      Both blow up at low engine speed and low load, which is exactly where
      turbo lag is worst, and both scale with the turbo's physical size.

  3.  PER-SESSION TURBO AND AMBIENT RANDOMISATION                     [1d]
      Each session draws its own turbocharger (inertia, compressor map centre
      and gain, wastegate setpoint) and its own ambient conditions (pressure
      i.e. altitude, and temperature).  A small fast-spooling turbo and a big
      laggy one now differ by hundreds of milliseconds, which is what gives
      the label something to vary over.  session_id also provides the natural
      grouping key for group-aware cross-validation later.

  4.  LOW-RPM TIP-INS                                                 [1d]
      Added a "lug" phase: throttle drops and is held low long enough for the
      turbo to spool down, then a hard tip-in follows.  These are the worst-
      lag events and the old profile almost never produced them.

  OUTPUTS
  -------
    engine_telemetry.csv  - sensor channels only, what a model may see.
                            session_id is a GROUPING KEY, never a feature.
    ground_truth.csv      - one row per tip-in event; oracle, never a feature.
==============================================================================
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict

# The oracle must use the SAME notion of "the response window" as the FOPDT
# labeller, or the two measure different things and the comparison is void.
from labeling import response_window_end, settled

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SEED             = 42
SAMPLE_RATE      = 100          # Hz
DT               = 1.0 / SAMPLE_RATE
N_SESSIONS       = 12
SESSION_SECONDS  = 600          # 12 x 600 s = 7200 s = 720,000 rows

TELEMETRY_CSV    = "engine_telemetry.csv"
GROUND_TRUTH_CSV = "ground_truth.csv"
RAMPS_CSV        = "ramps.csv"

# An event is only usable as a label if the throttle step and the boost
# response are both big enough to be unambiguous.
# ─────────────────────────────────────────────
#  DRIVELINE
# ─────────────────────────────────────────────
#  The engine used to be a first-order lag on throttle with a 0.18 s time
#  constant, which meant rpm reached its target in half a second whatever
#  gear the car was in.  That quietly destroyed the whole experiment: exhaust
#  power jumped immediately after every tip-in, so tau = inertia / exh_power
#  collapsed to its floor within ~200 ms and every event produced the same
#  lag.  The generator's own L and tau explained 5% of the T90 it produced.
#
#  Engine speed is not a function of throttle.  It is road speed times a gear
#  ratio.  Torque accelerates the car, the car's speed sets the rpm, and in a
#  tall gear that takes seconds - which is exactly when a turbo lags.
GEAR_RPM_PER_MPS = [0.0, 310.0, 180.0, 122.0, 92.0, 74.0, 61.0]
GEAR_FORCE       = [0.0, 3.10, 1.80, 1.22, 0.92, 0.74, 0.61]
IDLE_RPM    = 750.0
MAX_RPM     = 6500.0
SHIFT_UP    = 5600.0
SHIFT_DOWN  = 1500.0
KICKDOWN_RPM = 2900.0       # floor it below this and a gear drops
SHIFT_LOCK  = 80            # samples before another shift is allowed
VEH_MASS    = 1500.0        # kg
C_ROLL      = 220.0         # N, rolling resistance
C_DRAG      = 0.42          # N / (m/s)^2
TORQUE_GAIN = 3000.0        # N of drive force at gear factor 1.0, full torque

MIN_STEP_PCT        = 20.0      # throttle must rise at least this much
MIN_RISE_KPA        = 6.0       # clean boost must rise at least this much
MIN_WINDOW_SAMPLES  = 200       # 2 s; below this the response cannot be seen


# ─────────────────────────────────────────────
# TURBOCHARGER / AMBIENT SPECIFICATION
# ─────────────────────────────────────────────
@dataclass
class TurboSpec:
    """One physical turbo + the conditions it is breathing."""
    inertia_s:     float   # kg m^2-ish, expressed directly as a time scale
    transport_s:   float   # manifold volume, expressed as a time scale
    manifold_s:    float   # intake manifold filling constant (fast)
    map_center:    float   # compressor map sigmoid centre, turbo rpm
    map_gain:      float   # max boost the compressor can add, kPa
    energy_scale:  float   # exhaust power -> steady-state turbo speed
    wastegate_kpa: float   # boost at which the wastegate starts bleeding
    amb_pressure:  float   # kPa absolute - altitude
    amb_temp:      float   # degC


def sample_turbo(rng: np.random.Generator) -> TurboSpec:
    return TurboSpec(
        inertia_s     = rng.uniform(0.08, 0.38),
        transport_s   = rng.uniform(0.020, 0.075),
        manifold_s    = rng.uniform(0.025, 0.075),
        map_center    = rng.uniform(50_000, 88_000),
        map_gain      = rng.uniform(85.0, 135.0),
        energy_scale  = rng.uniform(32_000, 48_000),
        wastegate_kpa = rng.uniform(135.0, 175.0),
        amb_pressure  = rng.uniform(88.0, 102.0),
        amb_temp      = rng.uniform(5.0, 42.0),
    )


def compressor_boost(turbo_spd: float, spec: TurboSpec) -> float:
    """Sigmoid compressor map: little boost until the turbo is spinning."""
    return spec.amb_pressure + spec.map_gain / (
        1.0 + np.exp(-0.00005 * (turbo_spd - spec.map_center))
    )


# ─────────────────────────────────────────────
# DRIVING SCENARIO BUILDER
# ─────────────────────────────────────────────
def build_throttle_profile(n: int, rng: np.random.Generator):
    """
    Returns (throttle, tip_in_starts, all_ramps).

    tip_in_starts holds the index of the first sample of every hard throttle
    ramp - these are the candidate turbo-lag events.  "lug" phases deliberately
    precede a ramp with a long low-throttle stretch so the turbo spools down
    first, producing the worst-case lag the old profile almost never generated.

    all_ramps holds EVERY ramp, including the small ones that do not qualify
    as a tip-in.  A detector scored only against the qualifying subset would be
    charged with a false alarm for firing on a real 18-point throttle ramp,
    which is a different kind of error from firing on sensor noise.  Phase 2
    needs to tell those apart, so the generator exports both.
    """
    throttle = np.zeros(n)
    tip_in_starts = []
    all_ramps = []
    phase_starts = []
    # True wherever the driver is lugging: a tall gear held through the
    # low-throttle stretch AND the tip-in that follows it, because a real
    # driver who floors it without downshifting is the worst-lag case.
    lug_mode = np.zeros(n, dtype=bool)

    warm = int(10 * SAMPLE_RATE)
    throttle[:warm] = np.clip(rng.normal(8, 3, warm), 0, 20)
    i = warm

    def ramp_in(start, lo, hi, ramp_len):
        """Write a linear tip-in ramp; record it if the step is big enough."""
        rl = min(ramp_len, n - start)
        if rl <= 1:
            return rl
        throttle[start:start + rl] = np.linspace(lo, hi, rl)
        step = hi - lo
        all_ramps.append(dict(ramp_index=start, ramp_len=rl,
                              throttle_lo=round(float(lo), 2),
                              throttle_hi=round(float(hi), 2),
                              step_pct=round(float(step), 2),
                              is_tipin=bool(step >= MIN_STEP_PCT)))
        if step >= MIN_STEP_PCT:
            tip_in_starts.append(start)
        return rl

    while i < n:
        phase_starts.append(i)
        phase = rng.choice(
            ["idle", "cruise", "moderate", "accel", "lug", "decel"],
            p=[0.08, 0.20, 0.18, 0.26, 0.16, 0.12],
        )

        if phase == "idle":
            dur = int(rng.integers(150, 450))
            throttle[i:i + dur] = np.clip(
                rng.uniform(3, 10) + rng.normal(0, 1, min(dur, n - i)), 0, 15)

        elif phase == "cruise":
            dur = int(rng.integers(250, 800))
            throttle[i:i + dur] = np.clip(
                rng.uniform(20, 45) + rng.normal(0, 2, min(dur, n - i)), 10, 60)

        elif phase == "moderate":
            dur = int(rng.integers(200, 600))
            throttle[i:i + dur] = np.clip(
                rng.uniform(40, 65) + rng.normal(0, 3, min(dur, n - i)), 20, 75)

        elif phase == "accel":
            # tip-in from wherever we are, then hold
            lo = throttle[max(i - 1, 0)]
            hi = rng.uniform(75, 100)
            rl = ramp_in(i, lo, hi, int(rng.integers(8, 30)))
            hold = min(int(rng.integers(400, 850)), n - (i + rl))
            if hold > 0:
                throttle[i + rl:i + rl + hold] = np.clip(
                    hi + rng.normal(0, 1.5, hold), 55, 100)
            dur = rl + hold

        elif phase == "lug":
            # let engine speed and turbo speed decay, THEN tip in hard
            lug = min(int(rng.integers(180, 500)), n - i)
            lug_level = rng.uniform(2, 12)
            throttle[i:i + lug] = np.clip(
                lug_level + rng.normal(0, 1, lug), 0, 18)
            start = i + lug
            hi = rng.uniform(80, 100)
            rl = ramp_in(start, throttle[max(start - 1, 0)], hi,
                         int(rng.integers(8, 25)))
            hold = min(int(rng.integers(400, 850)), n - (start + rl))
            if hold > 0:
                throttle[start + rl:start + rl + hold] = np.clip(
                    hi + rng.normal(0, 1.5, hold), 55, 100)
            dur = lug + rl + hold
            lug_mode[i:min(i + dur, n)] = True

        else:  # decel
            dur = int(rng.integers(100, 400))
            rl = min(dur, n - i)
            throttle[i:i + rl] = np.linspace(
                throttle[max(i - 1, 0)], rng.uniform(0, 15), rl)

        i += max(dur, 1)

    throttle = np.clip(throttle[:n], 0, 100)

    # ── phase boundaries are tip-ins too ────────────────────────────────
    # A phase change writes a new throttle level directly, so cruise -> accel
    # can jump 35 points in a single sample without going through ramp_in.
    # Physically that is a tip-in - the sharpest kind - and the turbo responds
    # to it.  Leaving it out of the manifest would charge the Phase 2 detector
    # with a false alarm for correctly finding a real one, so the manifest is
    # reconciled against the trace here rather than trusting the bookkeeping.
    known = {r["ramp_index"] for r in all_ramps}
    for b in phase_starts:
        if b < 10 or b >= n - 40:
            continue
        if any(abs(b - k) <= 10 for k in known):
            continue                      # already recorded by ramp_in
        lo = float(np.median(throttle[b - 10:b]))
        hi = float(np.median(throttle[b + 1:b + 31]))
        step = hi - lo
        if step <= 0:
            continue
        # every upward boundary step is recorded, not only the qualifying ones:
        # the sub-threshold band is what lets Phase 2 separate "fired on a real
        # 17-point step" from "fired on nothing".
        all_ramps.append(dict(ramp_index=b, ramp_len=1,
                              throttle_lo=round(lo, 2), throttle_hi=round(hi, 2),
                              step_pct=round(step, 2),
                              is_tipin=bool(step >= MIN_STEP_PCT)))
        if step >= MIN_STEP_PCT:
            tip_in_starts.append(b)

    all_ramps.sort(key=lambda r: r["ramp_index"])
    tip_in_starts.sort()
    return throttle, tip_in_starts, all_ramps, lug_mode


# ─────────────────────────────────────────────
# ONE SESSION
# ─────────────────────────────────────────────
def simulate_session(spec: TurboSpec, n: int, rng: np.random.Generator):
    """Integrate the engine + turbo. Returns a dict of arrays."""
    throttle, tip_in_starts, all_ramps, lug_mode = build_throttle_profile(n, rng)

    rpm         = np.zeros(n)
    turbo       = np.zeros(n)
    boost_clean = np.zeros(n)      # <- oracle: no sensor noise, never exported
    wastegate   = np.zeros(n)
    intake_t    = np.zeros(n)
    exhaust_t   = np.zeros(n)
    fuel_pw     = np.zeros(n)
    manifold_p  = np.zeros(n)
    true_delay  = np.zeros(n)      # dead time L, ms
    true_tau    = np.zeros(n)      # spool time constant, ms
    speed       = np.zeros(n)      # road speed, m/s  (a real OBD-II channel)
    gear_arr    = np.zeros(n)      # oracle only, never exported

    rpm[0]         = 850.0
    turbo[0]       = 12_000.0
    speed[0]       = 12.0
    gear           = 3
    shift_timer    = 0
    shift_events   = []
    v              = 12.0
    boost_clean[0] = spec.amb_pressure
    manifold_p[0]  = spec.amb_pressure
    intake_t[0]    = spec.amb_temp + 5.0
    exhaust_t[0]   = 380.0

    for i in range(1, n):
        thr = throttle[i]

        boost_over_atmo = boost_clean[i - 1] - spec.amb_pressure
        load = thr / 100.0

        # ── GEAR ─────────────────────────────────────────────────────────
        if lug_mode[i]:
            if not lug_mode[i - 1]:
                # entering a lug: take the tallest gear that will not stall
                usable = [g for g in range(1, 7)
                          if v * GEAR_RPM_PER_MPS[g] >= IDLE_RPM + 120.0]
                gear = max(usable) if usable else 1
                shift_timer = SHIFT_LOCK
        elif shift_timer > 0:
            shift_timer -= 1
        elif rpm[i - 1] > SHIFT_UP and gear < 6:
            gear += 1
            shift_timer = SHIFT_LOCK
            shift_events.append(i)
        elif rpm[i - 1] < SHIFT_DOWN and gear > 1:
            gear -= 1
            shift_timer = SHIFT_LOCK
            shift_events.append(i)
        elif thr > 70.0 and rpm[i - 1] < KICKDOWN_RPM and gear > 1:
            # kickdown: flooring it in a tall gear drops a gear.  Without this
            # the car never leaves 5th/6th and the turbo never sees its map.
            # Note lug_mode is handled above, so a deliberate lug still holds
            # its tall gear - that contrast is the signal Phase 5 needs.
            gear -= 1
            shift_timer = SHIFT_LOCK
            shift_events.append(i)
        gear_arr[i] = gear

        # ── ENGINE SPEED IS KINEMATIC: road speed x gear ratio ───────────
        rpm[i] = float(np.clip(max(IDLE_RPM, v * GEAR_RPM_PER_MPS[gear]),
                               IDLE_RPM, MAX_RPM))
        speed_n = rpm[i] / 6800.0

        # ── VEHICLE: torque -> drive force -> acceleration ───────────────
        # Boost feeds torque, torque accelerates the car, speed sets rpm, rpm
        # sets exhaust power, exhaust power sets the lag.  A real loop, so a
        # tall gear genuinely holds the turbo down instead of being a label.
        boost_ratio = float(np.clip(boost_over_atmo / max(spec.map_gain, 1.0),
                                    0.0, 1.2))
        shape = float(np.clip(1.0 - ((rpm[i] - 3000.0) / 3200.0) ** 2,
                              0.25, 1.0))
        torque = load * shape * (0.40 + 0.60 * boost_ratio)
        f_drive = TORQUE_GAIN * torque * GEAR_FORCE[gear]
        f_resist = C_ROLL + C_DRAG * v * v
        v = float(np.clip(v + (f_drive - f_resist) / VEH_MASS * DT, 1.5, 72.0))
        speed[i] = v

        # ── EXHAUST POWER AVAILABLE TO THE TURBINE ───────────────────────
        exh_power = 0.08 + 3.2 * load * speed_n + 0.5 * speed_n

        # ── THE TWO LAG TERMS (this is the physics that matters) ─────────
        # Shaft dynamics: J dw/dt = T_net, so the time constant grows as the
        # available exhaust power falls. Worst at low rpm AND low load.
        tau_s = float(np.clip(spec.inertia_s / max(0.12, exh_power), 0.03, 2.00))
        # Transport dead time: exhaust transit + manifold fill, i.e. volume
        # divided by volumetric flow. Also worst at low rpm and low load.
        flow = max(0.05, speed_n * (0.10 + load))
        delay_s = float(np.clip(spec.transport_s / flow, 0.02, 0.90))
        # Bounds chosen so T90 = L + ln(10)*tau spans roughly 0.09 - 2.6 s,
        # the realistic range for a passenger-car turbo, and so that even the
        # laggiest event completes inside one wide-open-throttle hold.

        true_tau[i]   = tau_s * 1000.0
        true_delay[i] = delay_s * 1000.0

        # ── TURBO SHAFT SPEED (first order, time constant tau_s) ─────────
        wg_bleed   = max(0.0, boost_clean[i - 1] - spec.wastegate_kpa) * 0.004
        net_power  = max(0.0, exh_power - wg_bleed)
        target_spd = net_power * spec.energy_scale
        a_spool    = min(1.0, DT / tau_s)
        turbo[i] = np.clip(
            turbo[i - 1] + (target_spd - turbo[i - 1]) * a_spool
            + rng.normal(0, 350),
            5_000.0, 170_000.0)

        # ── BOOST: compressor map of the DELAYED shaft speed, then the ───
        #    (fast) intake manifold filling lag.
        ref_idx  = max(0, i - int(delay_s * SAMPLE_RATE))
        b_target = compressor_boost(turbo[ref_idx], spec)
        a_man    = min(1.0, DT / spec.manifold_s)
        boost_clean[i] = boost_clean[i - 1] + (b_target - boost_clean[i - 1]) * a_man
        boost_clean[i] = np.clip(
            boost_clean[i], spec.amb_pressure - 6.0,
            spec.amb_pressure + spec.map_gain * 1.05)

        # ── WASTEGATE (slow, hysteretic actuator) ────────────────────────
        wg_demand = np.clip((boost_clean[i] - spec.wastegate_kpa) * 0.8, 0, 100)
        wastegate[i] = np.clip(wastegate[i - 1] * 0.85 + wg_demand * 0.15, 0, 100)

        # ── CHARGE-AIR COOLER / INTAKE TEMPERATURE (lags boost) ──────────
        iat_target = spec.amb_temp + 4.0 + boost_over_atmo * 0.30 + rpm[i] * 0.0015
        intake_t[i] = intake_t[i - 1] + (iat_target - intake_t[i - 1]) * 0.015

        # ── EXHAUST GAS TEMPERATURE ──────────────────────────────────────
        egt_target = 360.0 + rpm[i] * 0.07 + boost_clean[i] * 0.25 + thr * 2.0
        exhaust_t[i] = exhaust_t[i - 1] + (egt_target - exhaust_t[i - 1]) * 0.008

        # ── FUEL PULSE WIDTH ─────────────────────────────────────────────
        fuel_pw[i] = np.clip(
            load * speed_n * 22.0 + (boost_clean[i] - spec.amb_pressure) * 0.03,
            0.4, 25.0)

        # ── MANIFOLD PRESSURE (tracks boost with a small lag) ────────────
        manifold_p[i] = manifold_p[i - 1] + (boost_clean[i] - manifold_p[i - 1]) * 0.12

    # ── GEAR SHIFTS: a physical event, so it belongs in the clean trace ──
    # Driven by the shifts that actually happened, not by a fixed period.
    for s in shift_events:
        drop = rng.uniform(10, 26)
        e = min(s + 55, n)
        boost_clean[s:e] -= np.linspace(drop, 0, e - s)
        turbo[s:min(s + 30, n)] *= rng.uniform(0.88, 0.95)
    boost_clean = np.clip(boost_clean, spec.amb_pressure - 8.0,
                          spec.amb_pressure + spec.map_gain * 1.05)

    return dict(
        throttle=throttle, rpm=rpm, turbo=turbo, boost_clean=boost_clean,
        wastegate=wastegate, intake_t=intake_t, exhaust_t=exhaust_t,
        fuel_pw=fuel_pw, manifold_p=manifold_p, speed=speed, gear=gear_arr,
        true_delay=true_delay, true_tau=true_tau,
        tip_in_starts=tip_in_starts, all_ramps=all_ramps,
    )


# ─────────────────────────────────────────────
# ORACLE: measure T90 on the NOISE-FREE trace
# ─────────────────────────────────────────────
def measure_true_t90(boost_clean, throttle, i0, n):
    """
    The real observable, by definition rather than by formula:
    time from the throttle step until clean boost first reaches 90% of its
    post-event plateau.  Returns (t90_ms, b0, plateau) or None if the event is
    not measurable.

    The window ends at lift-off (shared rule, see labeling.response_window_end)
    and the event is rejected unless boost has actually settled inside it -
    otherwise the "plateau" is just wherever boost happened to be when the
    driver lifted, which under-reads the lag.
    """
    end = response_window_end(throttle, i0, n)
    if end - i0 < MIN_WINDOW_SAMPLES:
        return None

    seg = boost_clean[i0:end]
    b0 = float(boost_clean[i0])
    plateau = float(np.median(seg[int(seg.size * 0.75):]))
    rise = plateau - b0
    if rise < MIN_RISE_KPA:
        return None
    if not settled(seg, b0, rise):
        return None

    hit = np.flatnonzero(seg >= b0 + 0.9 * rise)
    if hit.size == 0:
        return None
    return float(hit[0]) * DT * 1000.0, b0, plateau


# ─────────────────────────────────────────────
# SENSOR MODEL (applied only to the exported channels)
# ─────────────────────────────────────────────
def add_sensor_noise(arr, rng, sigma, dropout=0.002, n_bursts=3, spike=0.0):
    out = arr.astype(float).copy()
    out += rng.normal(0, sigma, out.size)
    if spike > 0:
        idx = rng.choice(out.size, size=int(out.size * 0.001), replace=False)
        out[idx] += rng.normal(0, spike, idx.size)
    idx = rng.choice(out.size, size=int(out.size * dropout), replace=False)
    out[idx] = np.nan
    for _ in range(n_bursts):
        s = int(rng.integers(0, max(1, out.size - 60)))
        out[s:s + int(rng.integers(5, 20))] = np.nan
    return out


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    n = SESSION_SECONDS * SAMPLE_RATE
    frames, truth_rows, spec_rows, ramp_rows = [], [], [], []
    t_offset_ms = 0.0
    event_uid = 0

    print(f"Generating {N_SESSIONS} sessions x {SESSION_SECONDS} s "
          f"@ {SAMPLE_RATE} Hz = {N_SESSIONS * n:,} rows")

    for s_id in range(N_SESSIONS):
        rng  = np.random.default_rng(SEED * 1000 + s_id)
        spec = sample_turbo(rng)
        sim  = simulate_session(spec, n, rng)

        # ── every scripted ramp, for scoring the Phase 2 detector ────────
        for r in sim["all_ramps"]:
            ramp_rows.append(dict(session_id=s_id, **r))

        # ── oracle rows, one per tip-in ──────────────────────────────────
        kept = 0
        for local_id, i0 in enumerate(sim["tip_in_starts"]):
            m = measure_true_t90(sim["boost_clean"], sim["throttle"], i0, n)
            if m is None:
                continue
            t90, b0, plateau = m
            truth_rows.append(dict(
                session_id     = s_id,
                event_id       = event_uid,
                tip_in_index   = i0,
                tip_in_ms      = t_offset_ms + i0 * DT * 1000.0,
                rpm_at_tipin   = round(float(sim["rpm"][i0]), 1),
                throttle_before= round(float(sim["throttle"][max(i0 - 1, 0)]), 2),
                throttle_after = round(float(np.max(
                    sim["throttle"][i0:min(i0 + 40, n)])), 2),
                true_delay_ms  = round(float(sim["true_delay"][i0]), 2),
                true_tau_ms    = round(float(sim["true_tau"][i0]), 2),
                true_T90_ms    = round(t90, 1),
                boost_before   = round(b0, 2),
                boost_plateau  = round(plateau, 2),
            ))
            event_uid += 1
            kept += 1

        # ── exported sensor channels (noise applied here, not before) ────
        frames.append(pd.DataFrame({
            "Timestamp"   : (t_offset_ms + np.arange(n) * DT * 1000.0).round(1),
            "session_id"  : s_id,
            "RPM"         : np.round(add_sensor_noise(sim["rpm"], rng, 22.0), 1),
            "VehicleSpeed": np.round(add_sensor_noise(sim["speed"], rng, 0.15), 2),
            "Throttle"    : np.round(add_sensor_noise(sim["throttle"], rng, 0.9), 2),
            "Boost"       : np.round(add_sensor_noise(sim["boost_clean"], rng, 1.1,
                                                      spike=3.0), 2),
            "ManifoldP"   : np.round(add_sensor_noise(sim["manifold_p"], rng, 0.5), 2),
            "TurboSpeed"  : np.round(add_sensor_noise(sim["turbo"], rng, 450.0,
                                                      spike=2000.0), 0),
            "IntakeTemp"  : np.round(add_sensor_noise(sim["intake_t"], rng, 0.8), 2),
            "ExhaustTemp" : np.round(add_sensor_noise(sim["exhaust_t"], rng, 8.0), 1),
            "WastegatePos": np.round(add_sensor_noise(sim["wastegate"], rng, 0.6), 2),
            "FuelPW_ms"   : np.round(add_sensor_noise(sim["fuel_pw"], rng, 0.25), 3),
        }))

        spec_rows.append(dict(session_id=s_id, n_events=kept, **asdict(spec)))
        t_offset_ms += n * DT * 1000.0
        print(f"  session {s_id:2d}  inertia={spec.inertia_s:.3f}s  "
              f"map_centre={spec.map_center:7.0f}  amb={spec.amb_pressure:5.1f} kPa"
              f"   usable events: {kept}")

    telemetry = pd.concat(frames, ignore_index=True)
    truth     = pd.DataFrame(truth_rows)
    specs     = pd.DataFrame(spec_rows)
    ramps     = pd.DataFrame(ramp_rows)

    # mark which ramps the oracle could actually measure
    measured = set(zip(truth["session_id"] if len(truth_rows) else [],
                       truth["tip_in_index"] if len(truth_rows) else []))

    telemetry.to_csv(TELEMETRY_CSV, index=False)
    truth.to_csv(GROUND_TRUTH_CSV, index=False)
    specs.to_csv("session_specs.csv", index=False)
    ramps["oracle_measured"] = [
        (sid, idx) in measured
        for sid, idx in zip(ramps["session_id"], ramps["ramp_index"])
    ]
    ramps.to_csv(RAMPS_CSV, index=False)

    print("\n" + "=" * 68)
    print(f"  {TELEMETRY_CSV:<22} {telemetry.shape[0]:>9,} rows x {telemetry.shape[1]} cols")
    print(f"  {GROUND_TRUTH_CSV:<22} {truth.shape[0]:>9,} events")
    print(f"  session_specs.csv      {specs.shape[0]:>9,} sessions")
    print(f"  {RAMPS_CSV:<22} {ramps.shape[0]:>9,} ramps  "
          f"({int(ramps['is_tipin'].sum()):,} qualify as tip-ins, "
          f"{int(ramps['oracle_measured'].sum()):,} measurable)")
    print("=" * 68)
    t = truth["true_T90_ms"]
    print(f"  true_T90_ms   mean {t.mean():7.1f}   std {t.std():6.1f}   "
          f"min {t.min():6.1f}   max {t.max():7.1f}")
    print(f"  true_delay_ms mean {truth['true_delay_ms'].mean():7.1f}   "
          f"std {truth['true_delay_ms'].std():6.1f}")
    print(f"  true_tau_ms   mean {truth['true_tau_ms'].mean():7.1f}   "
          f"std {truth['true_tau_ms'].std():6.1f}")
    print(f"\n  [1d] acceptance  std(true_T90_ms) > 150 ms : "
          f"{'PASS' if t.std() > 150 else 'FAIL'}  ({t.std():.1f} ms)")


if __name__ == "__main__":
    main()
