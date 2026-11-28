"""X-1: a windowed, guardrailed learning-rate controller (docs/x1_spec_v1.md).

Three parts:

  decide(...)      the decision rule and guardrails of spec sections 5 and 6, as a
                   pure function of the window's probe losses and the tune
                   metrics, so it can be replayed offline on any probe.jsonl
                   (outputs/probe/x1_offline_check.py does this).
  X1Multiplier     a ParamScheduler whose value X-1 sets. detectron2's
                   LRMultiplier multiplies every param group's INITIAL lr by
                   it, so the backbone's x0.1 (Mask2Former's per-parameter
                   groups) is kept exactly whatever X-1 does.
  X1Hook           the trainer hook: cadence (spec section 4), reading the
                   probe and tune metrics from the event storage, applying the
                   new LR, and the JSONL decision trace (spec section 7).

Step counting follows the spec: "step t" is the t-th completed training
iteration, so detectron2 iteration index i is step i + 1. Probes land at steps
that are multiples of P (ProbeHook fires when (i + 1) % P == 0); decisions at
steps t_k = (k + 1)(X + B); the window for decision k is the probes at steps in
(t_{k-1} + B, t_k], with t_{-1} = 0. The probe taken before training (step 0)
is never in a window.

Split-half with an odd number of probes: the middle probe is dropped, so both
halves have h = n // 2 probes and the standard error uses 2h.

Not in v1: resuming. The controller's state (LR value, window history) is not
in the checkpoint, so an X-1 run must run start to finish.
"""

import json
import math
import os
import statistics

from detectron2.engine import HookBase
from fvcore.common.param_scheduler import ParamScheduler

SPEC = {
    "spec": "docs/x1_spec_v1.md",
    "X": 1784,              # window, steps (decided 2026-11-24)
    "B": 1,                 # settling buffer, steps
    "P": 100,               # probe period, steps (decided 2026-11-24)
    "z_crit": 2.0,
    "vol_factor": 1.5,      # volatile if s > 1.5 x median s of earlier windows
    "vol_min_windows": 2,   # never volatile on the first two windows
    "a_stalled_volatile": 0.85,
    "a_stalled_ceiling": 0.85,  # calm stall with LR at lr_max (rule (a), 2026-11-24)
    "a_worsening": 0.75,
    "nudge": 0.05,          # stalled-calm multiplier 1 + nudge (1 - p)
    "veto_metric": "spacenet/f1_tuned",
    "veto_margin": 0.03,
    "lr_min": 1e-6,
    "lr_max": 1e-4,         # = BASE_LR
    "env_factor": 4.0,
    "env_floor": 1e-6,
}


def envelope(p, base_lr, floor):
    """Half-cosine from base_lr at p = 0 to floor at p = 1 (spec section 6)."""
    return floor + 0.5 * (base_lr - floor) * (1.0 + math.cos(math.pi * p))


def window_stats(losses):
    """Split-half trend D, noise s and z for one window (spec section 5)."""
    n = len(losses)
    h = n // 2
    first, second = losses[:h], losses[n - h:]
    D = statistics.mean(second) - statistics.mean(first)
    diffs = [losses[i + 1] - losses[i] for i in range(n - 1)]
    s = statistics.stdev(diffs) / math.sqrt(2.0)
    z = D / (max(s, 1e-8) * math.sqrt(4.0 / (2 * h)))
    return D, s, z


def decide(losses, earlier_s, p, lr_old, tune_prev, tune_last, spec=SPEC):
    """One X-1 decision. Returns the trace fields (without iter bookkeeping).

    losses     probe losses in the window, in step order
    earlier_s  the s of every earlier window (for the volatility test)
    p          progress t / T_total at the decision step
    tune_prev, tune_last  the last two tune values of the veto metric before
               this decision, or None
    """
    D, s, z = window_stats(losses)
    volatile = (len(earlier_s) >= spec["vol_min_windows"]
                and s > spec["vol_factor"] * statistics.median(earlier_s))
    zc = spec["z_crit"]
    if z < -zc:
        state, a = "improving", 1.0
    elif z > zc:
        state, a = "worsening", spec["a_worsening"]
    elif volatile:
        state, a = "stalled_volatile", spec["a_stalled_volatile"]
    elif lr_old >= spec["lr_max"] * (1.0 - 1e-9):
        # (a) At the ceiling an up-nudge can only be clamped, so a calm stall
        # tests a lower step size instead.
        state, a = "stalled_calm_at_ceiling", spec["a_stalled_ceiling"]
    else:
        state, a = "stalled_calm", 1.0 + spec["nudge"] * (1.0 - p)
    veto = (a > 1.0 and tune_prev is not None and tune_last is not None
            and tune_last < tune_prev - spec["veto_margin"])
    if veto:
        a = 1.0
    env = envelope(p, spec["lr_max"], spec["env_floor"])
    band_lo = env / spec["env_factor"]
    band_hi = min(spec["env_factor"] * env, spec["lr_max"])
    lr_prop = lr_old * a

    def gap(lr):                      # distance outside the band, 0 inside
        return max(band_lo - lr, lr - band_hi, 0.0)

    if a == 1.0:
        status, lr_new = "held", lr_old
    elif not (spec["lr_min"] <= lr_prop <= spec["lr_max"]):
        status, lr_new = "rejected:clamp", lr_old
    elif gap(lr_prop) == 0.0:
        status, lr_new = "applied", lr_prop
    elif gap(lr_prop) < gap(lr_old):
        # (c) Outside the band but closer to it than the current LR: applied.
        status, lr_new = "applied:toward_band", lr_prop
    else:
        status, lr_new = "rejected:envelope", lr_old
    return {"p": p, "n_probes": len(losses), "probe_mean": statistics.mean(losses),
            "D": D, "s": s, "z": z, "volatile": volatile, "state": state,
            "tune_f1t_prev": tune_prev, "tune_f1t_last": tune_last, "veto": veto,
            "a_proposed": a, "lr_old": lr_old, "lr_proposed": lr_prop, "lr_new": lr_new,
            "env": env, "band_lo": band_lo, "band_hi": band_hi, "status": status}


def window_bounds(k, X, B):
    """(lo, hi] in steps for decision k; decision k happens at step hi."""
    t_prev = k * (X + B)
    return t_prev + B, (k + 1) * (X + B)


class X1Multiplier(ParamScheduler):
    """ParamScheduler that returns whatever value X-1 last set.

    LRMultiplier calls it with the progress fraction and multiplies each param
    group's initial lr by the result.
    """

    def __init__(self, value=1.0):
        self.value = value

    def __call__(self, where):
        return self.value


class X1Hook(HookBase):
    """Runs X-1 decisions during training and writes the decision trace."""

    def __init__(self, cfg, path, multiplier, spec=SPEC, header_extra=None):
        self.spec = dict(spec)
        self.path = path
        self.mult = multiplier
        self.base_lr = cfg.SOLVER.BASE_LR
        self.T = cfg.SOLVER.MAX_ITER
        self.X, self.B, self.P = self.spec["X"], self.spec["B"], self.spec["P"]
        self.k = 0
        self.earlier_s = []
        self.header_extra = header_extra or {}
        assert self.base_lr == self.spec["lr_max"], "X-1 spec assumes BASE_LR = lr_max"
        assert self.X >= 6 * self.P, "window must hold at least 6 probes"

    def _write(self, rec):
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def before_train(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._write({"header": True, **self.spec, "T_total": self.T,
                     "base_lr": self.base_lr, **self.header_extra})

    def after_step(self):
        step = self.trainer.iter + 1
        lo, hi = window_bounds(self.k, self.X, self.B)
        if step != hi:
            return
        st = self.trainer.storage
        hist = st.histories()
        probes = [(v, it + 1) for v, it in hist["probe/total_loss"].values()] \
            if "probe/total_loss" in hist else []
        losses = [v for v, s in probes if lo < s <= hi]
        tune = [(v, it + 1) for v, it in hist[self.spec["veto_metric"]].values()] \
            if self.spec["veto_metric"] in hist else []
        tune = [t for t in tune if t[1] <= step]
        tune_prev = tune[-2][0] if len(tune) >= 2 else None
        tune_last = tune[-1][0] if tune else None
        ap = [(v, it) for v, it in hist["segm/AP"].values()] if "segm/AP" in hist else []
        sched = self.trainer.scheduler
        opt = self.trainer.optimizer
        lr_old = self.base_lr * self.mult.value
        rec = decide(losses, self.earlier_s, step / self.T, lr_old, tune_prev, tune_last,
                     self.spec)
        if rec["status"].startswith("applied"):
            self.mult.value = rec["lr_new"] / self.base_lr
            # The LRScheduler hook already stepped for the next iteration with
            # the old value; set the groups directly so the change takes effect
            # at step t_k + 1. Its next step recomputes the same values.
            for g, base in zip(opt.param_groups, sched.base_lrs):
                g["lr"] = base * self.mult.value
        ratios = [g["lr"] / base for g, base in zip(opt.param_groups, sched.base_lrs)]
        lrs = sorted({round(g["lr"], 15) for g in opt.param_groups})
        self.earlier_s.append(rec["s"])
        rec = {"iter": self.trainer.iter, "step": step, "k": self.k,
               "window": [lo, hi], "tune_ap_last": ap[-1][0] if ap else None, **rec,
               "hold_until": step + self.X + self.B,
               "group_mult_min": min(ratios), "group_mult_max": max(ratios),
               "group_lrs": lrs}
        self._write(rec)
        st.put_scalar("x1/lr", rec["lr_new"], smoothing_hint=False)
        st.put_scalar("x1/z", rec["z"], smoothing_hint=False)
        self.k += 1
