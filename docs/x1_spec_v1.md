# X-1: a windowed, guardrailed learning-rate controller — spec v1

Status: **LOCKED 2026-11-25** as v1, before the schedule study started.
Implemented in `src/detlab/x1.py`; schedules in `scripts/train_spacenet6.py`.
Checked before locking: offline replay and formula checks
(`outputs/probe/x1_offline_check.py`), the hook on a simulated trainer with
both new rules forced (`outputs/probe/x1_hook_check.py`), and two short GPU
runs (`outputs/probe/x1_plumbing*`). This file is the preregistration for X-1
and is not edited; changes go in a v2. Every X-1 trace header records the
SHA-256 of this file, `x1.py` and the train script, and the git commit.

**Decided 2026-11-24, after the pilot (section 8):** P = 100; X = 1,784; the
veto and the selection rule use tuned-threshold F1 on `tune`, with AP as the
secondary check and tiebreak (sections 5 and 10). After the Mask R-CNN check
(val F1 0.364 against Mask2Former's 0.382), the study is the reduced one:
`m2f`, `cosine`, `x1`, 2 seeds each (section 10). After the offline replay
(`outputs/probe/x1_offline_check.py`), two rule changes: a calm stall at the
LR ceiling cuts (section 5), and a move toward the envelope band is applied
even when it falls short of it (section 6). Veto margin 0.03, envelope factor
4, B = 1, cosine floor 1e-6, E = 1,784.

## 1. Purpose

X-1 is one of three learning-rate schedules compared on SpaceNet 6, arm 1
(optical), Mask2Former Swin-T:

| Name | Shape |
|---|---|
| `m2f` | Mask2Former's own: x0.1 at 0.889 and 0.963 of the run (the arm-1 v1 run) |
| `cosine` | half-cosine from BASE_LR to a floor of 1e-6 |
| `x1` | this spec |

`step2` (x0.1 at 0.70, 0.85) and `step3` (x0.1 at 0.55, 0.75, 0.90) were in
the five-schedule design and are not run in the reduced study.

Everything except the schedule is held fixed: model, weights, optimizer
(AdamW, weight decay 0.05, backbone x0.1, gradient clipping 0.01), batch 2,
500 queries, input, seed list, data.

## 2. Data

- Train on `spacenet6_tunetrain` (1,784 tiles; 892 iterations per epoch).
- Score on `spacenet6_tune` (298 tiles). `spacenet6_val` is not used in the
  study at all.
- The chosen schedule is then applied, unchanged and stated in fractions of the
  run, to all four arms.
- **Arm protocol (decided 2026-11-24, replacing the earlier plan to train the
  arms on all 2,349 `spacenet6_train` tiles):** every arm (optical, SAR,
  teacher-student, fusion) trains on `spacenet6_tunetrain` only, the same
  1,784 tiles as the study runs. Its score threshold is chosen on `tune`,
  which that arm never trained on, and applied unchanged to val; val F1 at
  that threshold is reported with val AP. Arms and study share one protocol.
- The arm-1 run trained on all 2,349 tiles (`outputs/spacenet6_m2f_swinT/`)
  and the Mask R-CNN check (`outputs/spacenet6_mrcnn_r50fpn/`) are
  diagnostics, compared with each other under the same conditions, not
  reported results. Arm 1 is re-run on `tunetrain` before it counts.

## 3. Signals

### 3.1 Probe loss (smoothness and trend)

Raw training loss mostly measures which tiles were drawn. On the arm-1 run a
20-step median varied by SD 2.0 around its trend, and separating the plateau's
slope (-0.08 per 1,000 steps) from flat needed windows of about 4,700 steps
(outputs/probe/x_bounds.py). X-1 therefore reads a **probe loss**: the total
training loss on the same fixed set of tiles each time.

- **Probe set (decided 2026-11-24):** 64 tiles from `tunetrain`, chosen once
  with a fixed seed, stratified by building count (16 per quartile) and spread
  across strips, and **kept in training**. The probe measures how well the
  model fits data it is learning from, which is the optimization signal a
  learning rate controls. The alternative, removing them from training to make
  a small held-out loss, was not taken: it overlaps with what `tune` measures.
- **Computed as:** `torch.no_grad()`, the test mapper (no flip), the model in
  training mode so it returns losses, but with every DropPath and Dropout
  module switched to eval. Swin-T's drop-path rate is 0.3, and leaving it on
  would put random noise back into a signal meant to have none. Same AMP
  setting as training.
- **Cadence (decided 2026-11-24):** every P = 100 steps. Measured cost 13.9 s
  per pass with the mapped tiles cached in memory (4.0 GB of RAM), so about
  41 min per 17,840-step run; the first pass, which maps them, takes 29 s.

### 3.2 Tune metrics (checkpoint trajectory, precision/recall)

- Full evaluation on `tune` every E steps: E = 2 epochs = 1,784.
- Used only as a **veto** in v1 (section 5).
- **Metric (decided 2026-11-24): tuned-threshold F1**, the SpaceNet F1 at the
  score threshold that maximizes it on `tune`. In the pilot, F1 at a fixed 0.5
  threshold moved by SD 0.025-0.035 between checkpoints 500 steps apart,
  driven by precision (0.42-0.56) while recall held at 0.45-0.47: the score
  calibration drifts against a fixed threshold. Tuned F1 moved by SD about
  0.01, and AP by about 0.5 (19.1-19.9). Tuned F1 compares checkpoints; it is
  not a reported result (section 10).

## 4. Cadence and windows

The rule: measure over X steps, change, then count X+1 steps before the next
decision, so the first step after a change is never inside a measured window.
Generalized with a settling buffer B:

- Decisions happen at steps t_k = t_{k-1} + X + B, starting at t_0 = X + B.
- The window for decision k is the probes taken in (t_{k-1} + B, t_k].
- B = 1 (as first designed). The arm-1 run showed a tenfold LR drop
  reaching the loss within 100 steps, but X-1's changes are small, and their
  settling time is unmeasured. B is the place to widen if a pilot shows it.
- **X (decided 2026-11-24): 1,784 steps** = 2 epochs of `tunetrain`, so about
  17 probes per window and 9 decisions in a 20-epoch study. The pilot's
  late slope at constant LR (-0.73 per 1,000 steps) against its probe noise
  (SD 0.40) gives z about 3.4 at X = 1,784 and 1.2 at 892; at 892, real slow
  improvement would often read as stalled. One tune evaluation (E = 1,784)
  falls in each window. Floor: at least 6 probes per window (6P), which the
  split-half test below needs.
- Warmup: Mask2Former's base config sets WARMUP_ITERS 10 and WARMUP_FACTOR 1.0
  (Base-COCO-InstanceSegmentation.yaml), so there is no LR ramp under the first
  window and t_0 is not moved.

## 5. Decision rule

At each decision, from the probe losses L_1..L_n in the window:

- trend D = mean(second half) - mean(first half)
- noise s = SD of successive differences / sqrt(2)
- z = D / (max(s, 1e-8) * sqrt(4/n)); the floor only guards a degenerate
  window with zero spread
- **volatile** if s > 1.5 x the median s of all earlier windows (never on the
  first two windows)

| State | Condition | Proposed multiplier a |
|---|---|---|
| improving | z < -2 | 1.00 (hold) |
| stalled, calm | -2 <= z <= 2, not volatile, LR below BASE_LR | 1 + 0.05 (1 - p) (up-nudge, shrinking from 1.05 at the start to 1.00 at the end) |
| stalled, calm, at the ceiling | -2 <= z <= 2, not volatile, LR = BASE_LR | 0.85 |
| stalled, volatile | -2 <= z <= 2, volatile | 0.85 |
| worsening | z > 2 | 0.75 |

**Tune veto:** if a tune evaluation since the last decision shows tuned F1
lower than the previous one by more than the veto margin, any a > 1 becomes
1.00. Margin 0.03. In the pilot the SD of the difference between successive
checkpoints was 0.019 (4 late differences; the largest drop 0.017), so noise
alone vetoes an up-nudge with probability about 2-5% per decision, 16-39%
at least once in a run. 0.04 would bring that to 0.4-1.6% per decision; worth
revisiting if tune F1 proves jumpier in the study. The veto only ever blocks
an up-nudge of at most 5%.

**Ceiling rule (decided 2026-11-24).** Without it the LR never left 1e-4 in
the offline replay: a calm stall proposes only an up-nudge, which the clamp
rejects at BASE_LR, and a plateau is neither worsening nor volatile. At the
ceiling a calm stall now tests a lower step size instead.

## 6. Guardrails and the progress envelope

- Hard clamp: 1e-6 <= LR <= BASE_LR (1e-4).
- **Progress envelope:** with p = t / T_total, env(p) is the cosine curve from
  BASE_LR to 1e-6. The new LR must lie in [env(p) / 4, min(4 env(p), BASE_LR)]
  (factor 4). This builds the expectation that the LR falls over
  the run into the guardrails without dictating each step: late in the run,
  an up-nudge that would push LR far above the envelope is refused.
- **The up-nudge shrinks with progress** by construction: section 5 proposes
  1 + 0.05 (1 - p), not a fixed 1.05. (A fixed 1.05 against a cap of
  1 + 0.05 (1 - p) would have been rejected at every decision after step 0.)
- **Rejection, not clipping:** if the proposed LR leaves the hard clamp,
  nothing changes, and the controller holds the current LR for X + B steps
  before measuring again. The same holds for a proposal outside the envelope
  band, **unless it is closer to the band than the current LR** (decided
  2026-11-24): that move is applied (`applied:toward_band`). Without this, a
  0.85 cut from 1e-4 is rejected after about 72% of the run and a 0.75 cut
  after about 80%, because neither lands inside the band. The LR is never
  snapped to the band edge; every change stays a multiple of the current LR.
- **Not in v1:** guardrails that adjust themselves from the trajectory
  (section 9).

## 7. Decision trace (JSONL)

Header line: spec version, T_total, X, B, P, E, probe tile list hash, seed,
git commit.

One line per decision: `iter`, `p`, `n_probes`, `probe_mean`, `D`, `s`, `z`,
`volatile`, `state`, `tune_f1t_prev`, `tune_f1t_last`, `tune_ap_last`, `veto`, `a_proposed`,
`lr_old`, `lr_new`, `env`, `band_lo`, `band_hi`, `status`
(`applied` | `applied:toward_band` | `held` | `rejected:<which guardrail>`),
`hold_until`, and the spread of group LR multipliers (`group_mult_min`,
`group_mult_max`), which must be equal: every param group, the backbone's
x0.1 included, is scaled by the same factor.

Also logged every step for every schedule, not only X-1: total loss and LR.
The probe loss is logged every P steps for every schedule too, so the three can
be compared on the same signal.

## 8. Pilot before locking

These numbers are about the measurement setup, not about which schedule wins,
and they are measured before any study run is scored:

1. Probe cost per pass, and probe-loss SD over a few steps with LR constant.
2. Tune-evaluation wall time, and tune F1 noise: two checkpoints near the end
   of a constant-LR stretch from one short run.

**Measured 2026-11-24** (`outputs/schedule_pilot/`; tunetrain, constant LR 1e-4,
4,000 steps, probe every 100, tune evaluation every 500, seed 0):

| Quantity | Value |
|---|---|
| Probe pass, cached | 13.9 s (first pass 29 s, half of it mapping) |
| Probe loss | 37.4 at step 99 to 24.4 at 3,999; slope -0.73 per 1,000 from step 2,000 |
| Probe noise around trend | SD 0.40 (detrended and successive-difference agree) |
| Single-step training loss | SD 5.2, about 13 x the probe |
| Tune F1 @0.5, steps 1,499-4,000 | 0.463, 0.441, 0.498, 0.456, 0.482, 0.444 |
| Tune tuned F1, same steps | 0.500, 0.507, 0.521, 0.504, 0.527, 0.517 |
| Tune AP, same steps | 18.45, 18.58, 19.70, 19.05, 19.85, 19.88 |
| Tune evaluation | 2.7-5.2 min at floor 0.01, 7.8 min at floor 0; no late slowdown |
| Memory | GPU peak 18.7 GB; WSL never below 51 GB available, no swap |
| Wall time | 1 h 36 min, of which 38 min evaluation and probes |

## 9. Deferred to v2

- Guardrails adjusted from trajectory relative to remaining budget.
- Tune metrics as a graded signal, not only a veto.

## 10. Study protocol

- **Budget (decided 2026-11-24):** 20 `tunetrain` epochs = 17,840 iterations
  for every schedule, the same epoch count the arms run. Shorter would shrink
  the m2f schedule's post-drop tail, which is the effect under study. At this
  length m2f drops at 15,860 and 17,180.
- **Seeds (decided 2026-11-24):** 2 per schedule, the same two (0 and 1) for
  all three, 6 runs in all. The difference between the two `m2f` seeds is the
  first noise estimate; a third seed is added only if two leading schedules
  fall within it.
- Estimated cost from the pilot's rates: 4.3 h of training per run at
  0.87 s per step, 41 min of probes, and 10 tune evaluations of 3-8 min,
  about 5.5 h per run and 33 h for the 6 runs.
- Schedules are set with `--schedule m2f|cosine|x1 --max-iter 17840`: m2f
  drops x0.1 after steps 15,860 and 17,180 (round(0.889 N), round(0.963 N)),
  cosine follows the envelope formula (checked to 2e-11), and the backbone's
  x0.1 holds under all three (`outputs/probe/x1_offline_check.py`). X-1 makes
  9 decisions, at steps 1,785 to 16,065.
- **Selection rule (decided 2026-11-24):** primary metric tuned F1 on `tune`
  at the last step, mean over seeds; AP on `tune` is the secondary check and
  breaks ties. A schedule beats `m2f` only if its margin exceeds the seed
  spread; among schedules within that spread, the simpler one is chosen (in
  order m2f, cosine, x1).
- The `m2f` runs are trained exactly as an arm-1 run under the arm protocol
  (section 2); scored on val at the tune-selected threshold, seed 0 serves as
  arm 1's reported result.
- **Reported number (decided 2026-11-24):** the score threshold is chosen on
  `tune`, applied unchanged to val, and val F1 at that threshold is reported
  with val AP. **Resolved 2026-11-24:** the threshold would have been chosen on
  training tiles if the arms trained on all 2,349, which include `tune`'s
  band 3; they train on `tunetrain` instead (section 2).

## Addendum 2026-11-26: study result and arm 1

Appended after the study. This addendum is a post-hoc record of results and
decisions, not a change to the method: the rule on line 9 ("not edited;
changes go in a v2") applies to sections 1-10, which are unchanged from the
locked text. The locked file, which every study trace header hashes, is the one at
commit 08c38cd (SHA-256 `99d1bcbe…0a1e8c`, also in
`outputs/study/code_sha256.txt`). This addendum changes the file's hash.

**Study result.** All six runs completed (`outputs/study/`, 11-25 02:25 to
11-26 13:11 UTC). Last-step metrics on `tune`:

| Schedule | Tuned F1, s0 / s1 | Mean tuned F1 | Mean AP |
|---|---|---|---|
| m2f | 0.5424 / 0.5566 | 0.5495 | 21.32 |
| cosine | 0.5636 / 0.5653 | 0.5644 | 22.58 |
| x1 | 0.5355 / 0.5174 | 0.5264 | 20.16 |

Under the selection rule (section 10), `cosine` is selected: its margin over
`m2f` (0.0149) exceeds the `m2f` seed spread (0.0142), by 0.0007, so no third
seed is called for. AP agrees. `x1` is 0.023 below `m2f`. In both `x1` runs
the LR held at 1e-4 while the probe loss was improving, cut once to 8.5e-5 at
the ceiling (step 8,925 on seed 0, 10,710 on seed 1), and every later cut was
rejected by the envelope, so the LR stayed at 8.5-8.7e-5 to the end. The veto
did not fire.

**Arm 1 (decided 2026-11-26).** Arm 1's reported result is the `cosine` seed 0
run, replacing the `m2f` seed 0 run named in section 10. It was scored with
`model_final.pth` (SHA-256 `b76a18bf…`): the threshold was chosen on `tune`
(0.8982, reproducing the run's own post-training evaluation) and applied
unchanged to val (`outputs/arm1_val/`):

| Val (705 tiles, 53,391 buildings) | |
|---|---|
| F1 at 0.8982 | **0.405** (precision 0.668, recall 0.291) |
| AP / AP50 / AP75 | **12.18** / 27.57 / 8.81 |

The threshold tuned on val itself would give 0.408 (at 0.836).

## Addendum 2026-11-27: arms 2–4

Appended after the arm runs, under the same rule as the 2026-11-26 addendum:
a post-hoc record of results and decisions; sections 1-10 are unchanged.

**Protocol.** Each arm ran as arm 1 did: `spacenet6_tunetrain`, `cosine` over
17,840 steps, seed 0, tune evaluation every 1,784 steps, probe every 100. The
threshold was chosen on `tune` by the run's final evaluation and applied
unchanged in one val pass (`outputs/arms/<arm>_val/`). Each run's
`outputs/arms/<arm>.code_sha256.txt` records the code, initial weights and
final weights hashes and the commit.

**Arm inputs.**
- Arm 2 (SAR, 4 channels): stem from the SpaceNet 6 baseline display
  convention, R = HH, G = VV, B = (HV + VH)/2 (commit ef42d13; initial weights
  `m2f_swinT_coco_sar4_q500.pkl`, SHA-256 `118c8f4d…`). The band order is the
  documented one (b1 HH, b2 HV, b3 VH, b4 VV) and is not confirmed by the data.
- Arm 3 (optical teacher → SAR student): specified and locked in
  `docs/arm3_spec_v1.md` (commit 9157c3c). Teacher is the arm-1 model
  (`b76a18bf…`, frozen); the student is the arm-2 network from the same initial
  weights; res3-res5 and mask_features are distilled with λ_feat 1.0 and λ_mask
  0.5. Only the student is evaluated.
- Arm 4 (early fusion, 8 channels): optical and SAR stems concatenated, each
  scaled by 1/√2 so the stem output's RMS stays near the single-sensor values
  (measured 0.208 against 0.176 optical and 0.220 SAR; commit 79b113f; initial
  weights `m2f_swinT_coco_both8_q500.pkl`, `086582d4…`). Its val pass ran
  `train_spacenet6.py` at 9157c3c, whose non-distillation path builds the same
  model and data mapper.

**Results** (val: 705 tiles, 53,391 buildings):

| Arm | Tune threshold | Tune tuned F1 / AP | Val F1 (P / R) | Val AP / AP50 / AP75 | Val-tuned F1 |
|---|---|---|---|---|---|
| 1 optical | 0.898 | 0.564 / 22.58 | **0.405** (0.668 / 0.291) | **12.18** / 27.57 / 8.81 | 0.408 @ 0.836 |
| 2 SAR | 0.871 | 0.344 / 6.97 | **0.248** (0.426 / 0.175) | **3.64** / 12.59 / 0.86 | 0.249 @ 0.818 |
| 3 distilled SAR | 0.875 | 0.346 / 7.55 | **0.246** (0.435 / 0.172) | **4.02** / 12.67 / 1.29 | 0.249 @ 0.837 |
| 4 fusion | 0.892 | 0.541 / 21.57 | **0.389** (0.644 / 0.278) | **11.30** / 26.21 / 7.57 | 0.391 @ 0.849 |

- Arm 3 against arm 2: val F1 −0.002, val AP +0.38; on tune, F1 +0.002 and
  AP +0.58. One seed per arm. The two `cosine` seeds of the study differed
  by 0.0017 in tune F1 and the two `m2f` seeds by 0.0142.
- Arm 4 against arm 1: val F1 −0.016, val AP −0.88; on tune, F1 −0.023 and
  AP −1.01.
- In every arm the tune-chosen threshold is within 0.003 val F1 of the
  threshold tuned on val itself.

**Runs.** GPU peak 19.0 GB (arm 2), 19.3 GB (arm 3), 19.0 GB (arm 4). Training
wall time 6 h 0 min for arm 4 and 7 h 0 min for arm 3, whose teacher forward
adds to each step; each val pass took about 25 min.
Final weights SHA-256: arm 2 `70032076…`, arm 3 `d2ea4c87…`, arm 4 `e5f4ce9e…`.
