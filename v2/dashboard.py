"""
==============================================================================
  PHASE 6 - LIVE DASHBOARD
==============================================================================
  A view, and only a view.  Every number on screen is produced by replay.py,
  which in turn calls the training pipeline's own detector, feature builder
  and labeller.  This file contains no physics, no simulator, no lag formula
  and no feature code - that is the entire point of it.

  The old ui_dashboard.py had all four: its own engine model, its own
  "actual_lag = 150 + d_th * 2 + deficit * 0.5", and private copies of
  rolling_mean / rolling_std.  Its two on-screen numbers were not comparable
  with each other or with anything the model had been trained on.

  The replay records are computed causally - a prediction for an event at i0
  uses no sample after i0 + 300 ms, which gate [6d] proves by re-running the
  detector on truncated prefixes - so revealing them in time order is a
  faithful live view rather than a reconstruction.

  Usage:  python dashboard.py [session_id]
          python dashboard.py --headless     (drives the player with no window,
                                              so the logic can be tested)
==============================================================================
"""

import sys

import numpy as np
import pandas as pd

import replay

DT = 0.01
SPEED = 20.0          # playback samples per UI tick
TICK_MS = 40
TRACE_SECONDS = 20.0


class ReplayPlayer:
    """
    The whole dashboard, minus pixels.  Holds a playback cursor and answers
    what should be on screen at the current moment.  No Tk import anywhere in
    here, so it runs under a test.
    """

    def __init__(self, session_id=None):
        df = pd.read_csv("dataset.csv")
        telemetry = pd.read_csv("engine_telemetry.csv")
        self.feats = [c for c in df.columns if c.startswith("f_")]
        self.sid = int(df.session_id.min()) if session_id is None \
            else int(session_id)

        self.model, self.n_train = replay.train_holding_out(
            df, self.feats, self.sid)
        self.ch = replay.load_channels(telemetry, self.sid)
        self.records = replay.replay_session(
            telemetry, self.sid, self.model, self.feats)
        self.n = len(self.ch["Throttle"])
        self.cursor = 0
        self.shown = []        # events whose tip-in the cursor has passed

    # ---- playback ----
    def step(self, advance=SPEED):
        self.cursor = int(min(self.cursor + advance, self.n - 1))
        self.shown = [r for r in self.records
                      if r["tip_in_index"] <= self.cursor]
        return self.cursor

    def done(self):
        return self.cursor >= self.n - 1

    # ---- what to draw ----
    def trace(self, name, seconds=TRACE_SECONDS):
        w = int(seconds / DT)
        lo = max(0, self.cursor - w)
        return np.arange(lo, self.cursor + 1) * DT, self.ch[name][lo:self.cursor + 1]

    def latest(self):
        return self.shown[-1] if self.shown else None

    def running_error(self):
        done = [r for r in self.shown if r["actual_ms"] is not None]
        if not done:
            return None
        err = [abs(r["predicted_ms"] - r["actual_ms"]) for r in done]
        return dict(n=len(done), mae=float(np.mean(err)))

    def readout(self):
        i = self.cursor
        return dict(
            t_s=i * DT,
            rpm=float(self.ch["RPM"][i]),
            throttle=float(self.ch["Throttle"][i]),
            boost=float(self.ch["Boost"][i]),
            speed=float(self.ch["VehicleSpeed"][i]),
        )


# ─────────────────────────────────────────────
#  TK VIEW
# ─────────────────────────────────────────────
BG = "#11151c"
FG = "#e6edf3"
MUTED = "#8b949e"
GREEN = "#3fb950"
BLUE = "#58a6ff"
RED = "#f85149"


class Dashboard:
    def __init__(self, root, player):
        import tkinter as tk
        self.tk = tk
        self.root = root
        self.p = player
        root.title("Turbo lag - session {} replay "
                   "(model never saw this turbo)".format(player.sid))
        root.configure(bg=BG)

        self.canvas = tk.Canvas(root, width=940, height=330, bg=BG,
                                highlightthickness=0)
        self.canvas.pack(padx=12, pady=(12, 6))

        grid = tk.Frame(root, bg=BG)
        grid.pack(fill="x", padx=12)
        self.vals = {}
        for i, k in enumerate(["time", "rpm", "throttle", "boost", "km/h"]):
            tk.Label(grid, text=k.upper(), fg=MUTED, bg=BG,
                     font=("Consolas", 9)).grid(row=0, column=i, padx=18)
            v = tk.Label(grid, text="-", fg=FG, bg=BG,
                         font=("Consolas", 16, "bold"))
            v.grid(row=1, column=i, padx=18)
            self.vals[k] = v

        box = tk.Frame(root, bg=BG)
        box.pack(fill="x", padx=12, pady=(10, 12))
        self.lbl_pred = tk.Label(box, text="predicted T90:   -", fg=BLUE,
                                 bg=BG, font=("Consolas", 14, "bold"))
        self.lbl_pred.pack(anchor="w")
        self.lbl_act = tk.Label(box, text="actual T90:      -", fg=GREEN,
                                bg=BG, font=("Consolas", 14, "bold"))
        self.lbl_act.pack(anchor="w")
        self.lbl_err = tk.Label(box, text="", fg=MUTED, bg=BG,
                                font=("Consolas", 11))
        self.lbl_err.pack(anchor="w")
        tk.Label(box, text="both numbers come from the training pipeline's own "
                           "code - detection.py, features.py, labeling.py",
                 fg=MUTED, bg=BG, font=("Consolas", 9)).pack(anchor="w",
                                                             pady=(8, 0))
        self.loop()

    def _poly(self, name, y0, h, colour, lo, hi):
        xs, ys = self.p.trace(name)
        if len(ys) < 2:
            return
        span = max(hi - lo, 1e-6)
        yy = np.clip((ys - lo) / span, 0, 1)
        x0, x1 = xs[0], xs[-1]
        xw = max(x1 - x0, 1e-6)
        pts = []
        for x, v in zip(xs, yy):
            pts += [40 + (x - x0) / xw * 880, y0 + h - v * h]
        self.canvas.create_line(*pts, fill=colour, width=1)

    def loop(self):
        p = self.p
        p.step()
        c = self.canvas
        c.delete("all")

        c.create_text(40, 14, text="throttle %", fill=MUTED, anchor="w",
                      font=("Consolas", 9))
        self._poly("Throttle", 22, 120, BLUE, 0, 100)
        c.create_text(40, 164, text="boost kPa", fill=MUTED, anchor="w",
                      font=("Consolas", 9))
        b = p.ch["Boost"]
        self._poly("Boost", 172, 130, RED, float(b.min()), float(b.max()))

        for r in p.shown[-8:]:
            x = 40 + (r["t_s"] - p.trace("Throttle")[0][0]) / TRACE_SECONDS * 880
            if 40 <= x <= 920:
                c.create_line(x, 22, x, 302, fill="#30363d", dash=(2, 3))

        rd = p.readout()
        self.vals["time"].config(text="{:6.1f}s".format(rd["t_s"]))
        self.vals["rpm"].config(text="{:5.0f}".format(rd["rpm"]))
        self.vals["throttle"].config(text="{:5.1f}".format(rd["throttle"]))
        self.vals["boost"].config(text="{:5.1f}".format(rd["boost"]))
        self.vals["km/h"].config(text="{:5.1f}".format(rd["speed"] * 3.6))

        last = p.latest()
        if last:
            self.lbl_pred.config(text="predicted T90: {:7.0f} ms"
                                 .format(last["predicted_ms"]))
            if last["actual_ms"] is not None:
                self.lbl_act.config(text="actual T90:    {:7.0f} ms"
                                    .format(last["actual_ms"]))
            else:
                self.lbl_act.config(text="actual T90:    {} (not measurable)"
                                    .format(last["status"]))
        err = p.running_error()
        if err:
            self.lbl_err.config(text="running MAE over {} completed events: "
                                     "{:.0f} ms".format(err["n"], err["mae"]))
        if not p.done():
            self.root.after(TICK_MS, self.loop)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sid = int(args[0]) if args else None

    if "--headless" in sys.argv:
        p = ReplayPlayer(sid)
        steps = 0
        while not p.done():
            p.step(advance=2000)
            p.readout()
            p.trace("Throttle")
            p.latest()
            p.running_error()
            steps += 1
        err = p.running_error()
        print("headless replay of session {}: {} steps, {} events shown"
              .format(p.sid, steps, len(p.shown)))
        print("  completed events {}   running MAE {:.1f} ms"
              .format(err["n"], err["mae"]))
        return 0

    import tkinter as tk
    root = tk.Tk()
    Dashboard(root, ReplayPlayer(sid))
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
