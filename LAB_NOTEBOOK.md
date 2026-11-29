# Lab Notebook

Running record of the SpaceNet 6 work, FA26 Independent Study. Process and
decisions, written as work happened. The same entries appear in the
[geoai-detection](https://github.com/benjbritton/geoai-detection/blob/master/LAB_NOTEBOOK.md)
notebook, where the work began.

---

## 2026-11-22 - SpaceNet 6: the data, and a validation band that shares a third of its buildings with training

SpaceNet 6 (Rotterdam) pairs every 450 m tile with two images of the same
ground: a commercial satellite photograph (PS-RGBNIR, 0.5 m) and an airborne
SAR image (four polarizations, 0.5 m). The work was developed in
[geoai-detection](https://github.com/benjbritton/geoai-detection), whose lab
notebook carries these same entries. The commit hashes cited here refer to
that development history, which is not published; see Provenance in the
README.

### What the inventory establishes

- **3,401 tiles cover only 39 km².** Each spot on the ground is imaged by about
  17 tiles from different SAR strips. A random split would put the same
  buildings on both sides.
- **About 34% of every tile is nodata**, the SAR strip edge, with the same mask
  on the optical.
- **The public test tiles carry no georeferencing and no labels**, so
  validation has to come from the training set.
- **Strips are flown from two directions.** 102 of the 204 look from the north
  and 102 from the south; the baseline rotates south-looking tiles 180° so every
  tile shares one look direction, and so does this pipeline.

### The leak

The CosmiQ baseline holds out an east band, assigning tiles by their west edge.
Tiles are 450 m wide, so its training tiles reach into the band. Measured by
the global Building_ID, **1,720 of the 5,066 validation buildings (34%) also
appear in training tiles.**

Validation here is the same band, unchanged, but the 347 training tiles that
cross its boundary are dropped: 2,349 train and 705 val tiles, with 12 shared
buildings (the ones straddling the line), marked iscrowd and excluded at
scoring. An extra-buffer sweep is recorded alongside: 200 m reaches zero shared
buildings at a cost of 112 more training tiles. 16% of val tiles have no
buildings, against 7% overall.

### Build and checks

- **One geometry for both sensors.** Every optical tile has a SAR twin on the
  same pixel grid (transforms agree to 1.9e-6 m), so footprints are converted
  once and both arms read the same labels. Rotation happens in the mapper at
  load; no rotated rasters are written.
- **Overlay check.** COCO masks against the source GeoJSON rasterized
  independently: median IoU 0.992-0.994 on 100 tiles per split, against
  0.00-0.04 with the rotation left out.
- **Optical band order measured, not assumed:** B, G, R, NIR, by chromaticity
  correlation against PS-RGB.
- **SAR band order documented, not confirmed.** The files carry no band
  descriptions. The channels pair as b1/b4 and b2/b3, consistent with the
  documented HH, HV, VH, VV, but the b2/b3 pair is brightest even on water,
  which calibrated backscatter would not do. The bands are labeled b1-b4 with
  the polarizations recorded as nominal. SAR values already look log-scaled
  and are normalized as they are.

### Files

`scripts/spacenet6_inventory.py`, `make_spacenet6_split.py`,
`make_spacenet6_coco.py`, `spacenet6_overlay_qa.py`, `spacenet6_sar_bands.py`;
the split in `configs/spacenet6_split.json`, band statistics in
`configs/spacenet6_band_stats.json`. Commits f0497d8, a7f683f, 3493da9.

---

## 2026-11-23 - Mask2Former on four bands: stem, queries, and the cost of evaluation

Mask2Former with a Swin-T backbone, from COCO instance weights, in its own
image layer on the detectron2 base (`docker/Dockerfile.mask2former`, upstream
commit 9b0651c) so the base image stays as the earlier results used it.

### The stem

The patch embedding is widened to the input's channel count, built by a fixed
rule from the pretrained RGB filters: optical maps them onto disk order B, G, R
and initializes NIR from their mean. With NIR zeroed, the 4-channel stem
matches the original 3-channel one to 3e-6 (3.2 with the wrong band order).

### 500 queries

Mask2Former's default of 100 object queries leaves **29.7% of train and 40.0%
of val buildings unreachable**: the densest tiles hold 419 and 447 buildings.
500 queries covers all of them; the extra queries repeat the 100 pretrained
ones. Batch 2 fits (14.9 GB peak over 20 iterations, 0.89 s/iter); batch 4
does not. `expandable_segments` fails on WSL2, so the default allocator stays.

### Two fixes found by the first training step

- **Empty tiles** had no `gt_masks` field, which Mask2Former reads
  unconditionally. The mapper now writes a (0, H, W) tensor.
- **A TorchScript fault on torch 2.5.1:** if the scripted dice loss is first
  called with zero targets, every later call raises "Global alloc not supported
  yet". The four scripted loss names now point at the plain functions they wrap.

### Evaluation cost

500 masks per tile as float32 is 1.6 GB on the GPU; the two evaluators each
copied it to the CPU mask by mask, 64.5 min per val pass. Preparing them once
per tile (drop below a score floor on the GPU, cast to bool, move once) gives
identical predictions, AP and F1 at floor 0 in 18.1 min, and unchanged AP and
F1 at floor 0.01 in 9.6 min. Periodic evaluation uses 0.01; every reported
evaluation uses 0.

### Files

`src/detlab/models/swin_nch.py`, `scripts/make_m2f_stem_weights.py`,
`scripts/train_spacenet6.py`, `src/detlab/eval_prep.py`. Commits d94e689,
5dcb485, 6fe996c, 442d542.

---

## 2026-11-24 to 26 - The schedule study: cosine selected, and X-1 held by its envelope

Before any arm, the learning-rate schedule was settled on a set that is
neither trained on nor val, so no arm's val number is tuned to the choice.

### A tuning split

CosmiQ band 3 of the training pool, next to val, becomes `tune` (298 tiles,
8,713 building instances). `tunetrain` keeps the 1,784 training tiles whose
ground lies wholly outside it (116,385 instances, all 203 strips); 267 tiles
are dropped and 6 buildings are shared and marked iscrowd. Every arm trains
on `tunetrain`.

### X-1

X-1 is a windowed, guarded learning-rate controller written for this study. It
reads a probe loss on a fixed set of tiles every 100 steps and decides in
windows of 1,784 steps (one tunetrain epoch) whether to hold, cut or nudge the
rate, inside a progress envelope that bounds how far it may move. The spec was
locked before the study (`docs/x1_spec_v1.md`, commit 08c38cd), after a pilot
at constant LR set the probe period and window. Writing it found one rule that
could never fire: the up-nudge proposed a fixed 1.05 against a cap that falls
below that after step 0. It was fixed before locking.

### Reference point

Mask R-CNN R50-FPN on the SpaceNet 2 recipe, optical, trained on the 2,349
train tiles for 2,940 iterations at batch 16 and scored on val at threshold
0.5: **F1 0.364, AP 9.57.** A pipeline check, run before the tuning split
existed, and the only result here that looked at val before the arms.

### Result

Three schedules, two seeds each, 20 tunetrain epochs (17,840 steps), scored on
`tune` at the last step:

| Schedule | Tuned F1, s0 / s1 | Mean tuned F1 | Mean AP |
|---|---|---|---|
| m2f (step) | 0.5424 / 0.5566 | 0.5495 | 21.32 |
| **cosine** | 0.5636 / 0.5653 | **0.5644** | **22.58** |
| x1 | 0.5355 / 0.5174 | 0.5264 | 20.16 |

Cosine is selected under the rule written beforehand: its margin over m2f
(0.0149) exceeds the m2f seed spread (0.0142), so no third seed was called for.
AP agrees.

**What X-1 did.** In both runs the rate held at 1e-4 while the probe loss
improved, was cut once to 8.5e-5 at the ceiling (step 8,925 on seed 0, 10,710
on seed 1), and every later cut was rejected by the envelope, so the rate stayed
near 8.5e-5 to the end. The controller's signal called for cuts; the envelope
is what held them back. A revised envelope is a v2 question, testable on the
same protocol.

**Arm 1 is the cosine seed 0 run.** Its threshold, chosen on tune (0.898), was
applied unchanged to val: **F1 0.405** (precision 0.668, recall 0.291), **AP
12.18**. Tuned on val itself it would be 0.408.

### Files

`src/detlab/x1.py`, `src/detlab/study_hooks.py`,
`scripts/make_spacenet6_tuning_split.py`; runs in `outputs/study/`; the result
and the arm 1 decision in the 2026-11-26 addendum to `docs/x1_spec_v1.md`.
Commits 4b8a455 through d6953db.

---

## 2026-11-26 to 27 - Four arms: what a second sensor adds

Every arm ran arm 1's protocol: tunetrain, cosine over 17,840 steps, seed 0,
threshold chosen on tune and applied unchanged in one val pass.

### The arms

- **Arm 2, SAR (4 bands).** Stem from the SpaceNet 6 baseline display
  convention, R = HH, G = VV, B = (HV + VH)/2.
- **Arm 3, distilled SAR.** The arm 2 network trained alongside a frozen arm 1
  model that sees the optical bands of the same tile. 1×1 adapters map the
  student's res3-res5 features (λ 1.0) and pixel-decoder features (λ 0.5) onto
  the teacher's, compared after per-channel standardization. The teacher is
  dropped at inference. Locked in `docs/arm3_spec_v1.md` (commit 9157c3c)
  before the run; a 60-step smoke gate logged both terms finite and peaked at
  15.2 GB.
- **Arm 4, early fusion (8 bands).** Optical and SAR stems side by side, each
  scaled by 1/√2 so the stem output keeps single-sensor magnitude (RMS 0.208
  against 0.176 optical and 0.220 SAR).

### Results

Val, 705 tiles, 53,391 buildings:

| Arm | Tune threshold | Val F1 (P / R) | Val AP / AP50 / AP75 |
|---|---|---|---|
| 1 optical | 0.898 | **0.405** (0.668 / 0.291) | **12.18** / 27.57 / 8.81 |
| 4 fusion | 0.892 | 0.389 (0.644 / 0.278) | 11.30 / 26.21 / 7.57 |
| 3 distilled SAR | 0.875 | 0.246 (0.435 / 0.172) | 4.02 / 12.67 / 1.29 |
| 2 SAR | 0.871 | 0.248 (0.426 / 0.175) | 3.64 / 12.59 / 0.86 |

- **SAR alone reaches about 60% of optical F1** and 30% of its AP.
- **Early fusion lowered both scores**: F1 −0.016 and AP −0.88 on val, −0.023
  and −1.01 on tune.
- **Distillation left F1 unchanged and raised AP by 0.38**, almost all at the
  strict overlap threshold (AP75 0.86 to 1.29): the student outlines some
  buildings more tightly but does not find more.
- **Recall is the limit in every arm.** 81% of val footprints are under 256 m²
  (median 32 m²), and optical AP on small footprints is 7.5 against 33.0 on
  medium ones.
- **The tune threshold transfers.** In every arm it lands within 0.003 val F1
  of the threshold tuned on val itself.

### Competing explanations, untested

The fusion gap is consistent across both splits and larger than either seed
spread (0.0017 cosine, 0.0142 m2f, both on tune), but rests on one run. The
distillation F1 difference sits inside both spreads. Four explanations, each
testable:

- **Layover.** Radar returns are displaced toward the sensor, while footprints
  are drawn as seen from above, so early fusion combines two images that
  disagree about where the building is. A later fusion point would test it.
- **A photograph model.** All pretrained weights come from color photographs;
  the fused network may lean on the optical channels and treat radar as noise,
  which would look like arm 1 with a small penalty, as arm 4 does.
- **Resolution.** If most footprints are below what speckle and layover let
  radar delineate, no teacher can supply them, and distillation can only
  sharpen what radar already sees, as the AP75 gain suggests.
- **Weak or misaimed distillation.** Its terms were about 12% of the task loss
  at the start; heavier weights, or matching final mask predictions instead of
  intermediate features, are untested.

### Limits

- One seed per arm.
- The SAR band order is the documented one, not confirmed by the data.
- Wall time 6 h for arm 4 and 7 h for arm 3, whose teacher forward adds to
  every step; GPU peaks 19.0-19.3 GB.

### Files

Runs in `outputs/arms/`, each with a `code_sha256.txt` of code, starting and
final weights; results in the 2026-11-27 addenda to `docs/x1_spec_v1.md` and
`docs/arm3_spec_v1.md`. Commits ef42d13, 79b113f, 9157c3c, 6d20972.

---

## 2026-11-28 - SpaceNet 6 becomes its own repository, with a report for readers new to SAR

The SpaceNet 6 work does not depend on the Chactún or SpaceNet 2 code beyond
a few shared modules, and reads more clearly on its own. It is now
[github.com/benjbritton/SpaceNet6](https://github.com/benjbritton/SpaceNet6):
a fresh history with the code byte-identical to what arm 3 hashed, the shared
modules copied under the same license, and a `NOTICE` that lists the four
tracked figures as CC BY-SA 4.0 derivatives of the dataset. No weights are
released. The development commits are not part of this repository's history.

A lab report written for readers who have not used SAR or SpaceNet covers what
a radar image records (double bounce, layover, speckle, polarization), the
three properties of the dataset that shape the experiment (many looks per
building, two look directions, small footprints), the leak and its repair, the
four arms, and what the comparisons can and cannot support. It is kept as a
local draft for review; the repository README carries the results and the
reproduction commands.
