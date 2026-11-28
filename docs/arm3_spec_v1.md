# Arm 3: optical teacher → SAR student distillation — spec v1

Status: **LOCKED 2026-11-27**, before the arm-3 run. Implemented in
`src/detlab/distill.py` (`DistillM2F`) and `scripts/train_spacenet6.py`
(`--distill-teacher`). Later changes go in a v2; dated addenda below the
locked text record results and decisions only.

## 1. Question

Does training a SAR-only Mask2Former against a frozen optical model's features
improve it over arm 2, with no optical input at inference? Arm 3 is compared
with arm 2 (SAR, cosine, seed 0: val F1 0.248, val AP 3.64).

## 2. Models

- **Teacher (frozen):** the arm-1 model, `outputs/study/cosine_s0/model_final.pth`
  (SHA-256 `b76a18bf…`), Mask2Former Swin-T, 4 optical channels. Kept in
  eval mode in every phase (no DropPath or dropout); no parameter is trainable
  or in the optimizer; it runs under `torch.no_grad()` inside the training
  step's autocast.
- **Student:** the arm-2 network, 4 SAR channels, initialised from
  `.cache/weights/m2f_swinT_coco_sar4_q500.pkl` (SHA-256 `118c8f4d…`), the
  same file arm 2 started from, so arm 3 differs from arm 2 only by the
  distillation terms and the adapters.
- **Adapters:** one 1×1 convolution per distilled map on the student side
  (res3 192, res4 384, res5 768, mask_features 256 channels; 841,280
  parameters), initialised to the identity, trained at the head LR, and not
  used at inference.

## 3. Data and alignment

The loader is `--sensor both`: each tile is one 8-channel tensor (optical B,
G, R, NIR; SAR b1–b4) with one rotate180 and one horizontal flip, so teacher
and student inputs are pixel-aligned by construction. The teacher takes
channels 0–3, the student channels 4–7. Each sensor keeps its own band
normalisation, identical to arms 1 and 2.

## 4. Loss

L = L_M2F(student, ground truth) + λ_feat · Σ_{l ∈ res3, res4, res5} D(A_l(S_l), T_l)
  + λ_mask · D(A_m(S_m), T_m)

- S, T: student and teacher backbone stages; S_m, T_m: the pixel decoder's
  mask_features (stride 4).
- D: mean squared difference after standardising each channel of each map
  over the valid pixels of its image. Per channel D = 2(1 − r), r the spatial
  correlation, so each term lies in [0, 4] whatever the feature scale.
- Valid pixels: SAR input not all zero (nodata and batch padding), pooled to
  each map's size by area and thresholded at 0.5.
- **λ_feat = 1.0, λ_mask = 0.5.**
- No loss on queries or logits: Mask2Former's queries are matched per image,
  not slot-aligned between two decoders.
- Logged separately in `steps.jsonl` as `loss_distill_feat` and
  `loss_distill_mask`; `total_loss` includes them.

Measured before locking (CPU, 2 tunetrain tiles, step 0;
`outputs/probe/arm3_cpu_check.log`): task loss 48.7, distill_feat 5.29,
distill_mask 0.80, so the distillation terms start at 12% of the task loss.

## 5. Training and scoring

As arms 1, 2 and 4: `spacenet6_tunetrain`, cosine over 17,840 steps to 1e-6,
BASE_LR 1e-4, backbone ×0.1, batch 2, AMP, seed 0, tune evaluation every
1,784 steps, probe every 100 steps (its loss includes the distillation terms).
The score threshold is chosen on `spacenet6_tune` by the run's final
evaluation and applied unchanged in one val pass. Only the student is
evaluated; the CPU check confirmed its output does not change when the
optical channels are replaced with noise.

## 6. Gates before the full run

A 60-step GPU smoke run must exit 0, log both distillation terms with finite
values, and peak below 22 GB. A failed gate stops the chain; nothing launches.

## 7. Checks made before locking

`outputs/probe/arm3_cpu_check.log`:
- the teacher equals the arm-1 checkpoint on all 482 keys;
- the student stem equals the SAR stem file;
- the adapters are the identity;
- 0 teacher parameters are trainable or in the optimizer;
- optimizer LRs: student backbone 1e-5, head and adapters 1e-4;
- the teacher stays in eval mode after `model.train()`;
- all losses are finite and backward gives no teacher gradients;
- evaluation output does not depend on channels 0–3.

## Addendum 2026-11-27: result

Appended after the run; sections 1-7 are unchanged from the locked text
(commit 9157c3c, SHA-256 `f6f41324…`, recorded in
`outputs/arms/arm3_distill_cosine_s0.code_sha256.txt`).

**Gates.** The 60-step smoke run (`outputs/probe/arm3_smoke/`) exited 0, logged
both distillation terms finite on all 60 steps, and peaked at 15.2 GB. Step 0:
distill_feat 5.48, distill_mask 0.77; step 59: 5.02, 0.77.

**Run.** `outputs/arms/arm3_distill_cosine_s0/`, 11-27 08:10 to 15:10 UTC, GPU
peak 19.3 GB, final weights SHA-256 `d2ea4c87…`.

| | Arm 2 (SAR) | Arm 3 (distilled) |
|---|---|---|
| Tune threshold | 0.871 | 0.875 |
| Tune tuned F1 / AP | 0.344 / 6.97 | 0.346 / 7.55 |
| Val F1 (P / R) | 0.248 (0.426 / 0.175) | 0.246 (0.435 / 0.172) |
| Val AP / AP50 / AP75 | 3.64 / 12.59 / 0.86 | 4.02 / 12.67 / 1.29 |

Val F1 −0.002 and val AP +0.38 against arm 2, one seed each. All four arms
are tabulated in the 2026-11-27 addendum to `docs/x1_spec_v1.md`.
