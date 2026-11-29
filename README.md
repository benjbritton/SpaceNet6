# SpaceNet6

**What does a second sensor buy a building detector?** This repository trains
one instance-segmentation model four ways on SpaceNet 6 — Rotterdam, imaged by
a satellite camera and by airborne synthetic aperture radar (SAR) — and scores
each once on held-out ground. FA26 Independent Study, Benjamin Jay Britton.

Radar matters for mapping because it sees through cloud and at night. It also
records the world by geometry and material rather than color: buildings appear
as bright lines where their walls face the sensor, lean toward it, and change
appearance with the direction they were imaged from. The question here is how
much of the photograph's skill radar can reach, and whether the photograph can
help — fused into the input, or used only during training as a teacher.

![Each arm's predictions on one validation tile](posts/figures/fig_sn6_arms.png)

*Predictions on one validation tile at each arm's tune-chosen cut-off. Green:
matched a labeled footprint; red: matched nothing; yellow: missed. Imagery
and footprints: SpaceNet 6, CC BY-SA 4.0.*

The full write-up, for readers new to SAR or SpaceNet (what a radar image
records, how the exercise was designed, and what it shows), is the
[lab report](posts/SpaceNet6_OpticalSAR_M2_report_112826v1.md).

## Results

Mask2Former Swin-T, the same recipe for every arm, one seed each:

| Arm | Sees at inference | Val F1 | Val precision / recall | Val AP |
|---|---|---|---|---|
| 1 · optical | 4 optical bands | **0.405** | 0.668 / 0.291 | **12.18** |
| 4 · fusion | 4 optical + 4 SAR bands | 0.389 | 0.644 / 0.278 | 11.30 |
| 3 · distilled SAR | 4 SAR bands; trained to match arm 1's features | 0.246 | 0.435 / 0.172 | 4.02 |
| 2 · SAR | 4 SAR bands (HH, HV, VH, VV) | 0.248 | 0.426 / 0.175 | 3.64 |

- **SAR alone reaches about 60% of optical F1** and 30% of its AP.
- **Early fusion lowered both scores** (F1 −0.016, AP −0.88 on val; −0.023
  and −1.01 on tune).
- **Distillation from the optical model left F1 unchanged** and raised AP by
  0.38, almost all at the strict overlap threshold (AP75 0.86 → 1.29): the SAR
  student outlines some buildings more tightly but does not find more.
- **Recall is the limit in every arm.** 81% of validation footprints are under
  256 m² (median 32 m²: sheds, garages, units of terraced rows), and AP on
  small footprints is 7.5 for optical against 33.0 on medium ones.

## What makes the measurement sound

- **A leak-free split.** Every spot in Rotterdam is covered by about seventeen
  overlapping tiles from different radar strips. The baseline's held-out east
  band shared **34% of its buildings** with training tiles; here every training
  tile whose ground reaches into it is dropped. A `tune` band is carved the
  same way, and every choice is made on it.
- **One validation pass per arm.** The score cut-off is chosen on `tune` and
  applied unchanged; in every arm it lands within 0.003 F1 of the best
  cut-off on validation itself.
- **The schedule settled first.** A pre-registered six-run study compared
  Mask2Former's step schedule, cosine decay and **X-1**, a learning-rate
  controller written for this work that reads a fixed-tile probe loss. Cosine
  was selected by the rule written beforehand (mean tune F1 0.564 against
  0.550 and 0.526) and used for every arm.
- **Designs locked before the runs.** The X-1 study and the distillation arm
  each have a specification committed before training, with results recorded
  as dated addenda: [`docs/x1_spec_v1.md`](docs/x1_spec_v1.md),
  [`docs/arm3_spec_v1.md`](docs/arm3_spec_v1.md).
- **Provenance.** Every run records SHA-256 hashes of its code, starting
  weights and final weights.

## How the arms differ

All four start from COCO-trained Mask2Former weights; only the first layer
changes, built by a fixed rule from the pretrained color filters:

- **Optical:** B, G, R from the color filters, NIR from their mean.
- **SAR:** the SpaceNet 6 baseline's display convention, R = HH, G = VV,
  B = (HV + VH)/2. South-looking strips are rotated 180° so every tile shares
  one look direction.
- **Fusion:** both four-band layers side by side, each scaled by 1/√2 so the
  combined input keeps the single-sensor signal strength.
- **Distillation:** a SAR student trained alongside a frozen copy of arm 1 that
  sees the optical bands of the same tile. 1×1 adapters map the student's
  backbone stages (res3–res5, λ 1.0) and pixel-decoder features (λ 0.5) onto
  the teacher's, compared after per-channel standardization. The teacher is
  dropped at inference.

## Directions this repository is set up for

- **Multi-look SAR.** Each building appears in about ten radar strips from two
  directions; combining them is untried.
- **Polarization.** The four bands follow the documented order HH, HV, VH, VV,
  but HV and VH correlate weakly (r 0.30–0.44) where reciprocity predicts near
  identity. Settling the order, then testing polarimetric features, is open.
- **Later fusion,** after each sensor has its own branch, which tests whether
  layover (radar returns displaced toward the sensor) is what early fusion
  pays for.
- **X-1 v2.** The controller's safety envelope, not its signal, kept it from
  cutting the learning rate; a revised envelope can be re-tested on the same
  protocol.
- **More seeds,** to put intervals on the fusion and distillation comparisons.

## Layout

| Path | What it is |
|---|---|
| `src/detlab/datasets/spacenet6.py` | dataset registration, band normalization, the paired-sensor mapper |
| `src/detlab/models/swin_nch.py` | N-channel Swin-T stem and the per-sensor stem conventions |
| `src/detlab/distill.py` | arm 3: teacher wrapper, adapters, distillation losses |
| `src/detlab/x1.py`, `study_hooks.py` | the X-1 controller, per-step log, fixed-tile probe |
| `src/detlab/eval_prep.py`, `spacenet_f1.py` | SpaceNet F1 with the cut-off sweep |
| `scripts/train_spacenet6.py` | training entry point for every arm |
| `scripts/score_at_threshold.py` | the single validation pass at a given cut-off |
| `scripts/make_*.py`, `spacenet6_*.py` | splits, COCO build, band statistics, stem weights, checks |
| `configs/` | model configs, split membership, band statistics |
| `docker/` | detectron2 base image and the Mask2Former layer |
| `docs/` | the locked specifications and their addenda |
| `posts/SpaceNet6_OpticalSAR_M2_report_112826v1.md` | the lab report, and its figures in `posts/figures/` |
| `LAB_NOTEBOOK.md` | the dated record of the work: process, decisions and results |

## Reproducing

**Requirements:** Linux, Docker with the NVIDIA Container Toolkit, a GPU with
at least 20 GB (runs peaked at 19.3 GB), and about 125 GB of disk for the
SpaceNet 6 train tarball (42 GB) and its extracted tiles (81 GB). Each arm
trains in five to seven hours on an RTX A5000.

```bash
docker build -t m2/detectron2:cu124-torch251 -f docker/Dockerfile.detectron2 docker/
docker build -t m2/detectron2-m2f:cu124-torch251 -f docker/Dockerfile.mask2former docker/
export IMAGE=m2/detectron2-m2f:cu124-torch251
```

Download `SN6_buildings_AOI_11_Rotterdam_train.tar.gz` from the SpaceNet
registry on AWS Open Data and extract it so that
`data/spacenet6/train/AOI_11_Rotterdam/` holds `PS-RGBNIR`, `SAR-Intensity`
and `geojson_buildings` (`data/` may be a symlink). The splits and band
statistics are tracked in `configs/`.

```bash
bash scripts/run.sh python scripts/make_spacenet6_coco.py
for s in optical sar both; do
  bash scripts/run.sh python scripts/make_m2f_stem_weights.py --sensor $s --queries 500
done

COMMON="--no-wandb --train-dataset spacenet6_tunetrain --eval-dataset spacenet6_tune \
  --schedule cosine --max-iter 17840 --eval-period 1784 --probe-period 100 --seed 0"
bash scripts/run.sh python scripts/train_spacenet6.py --sensor optical $COMMON --output outputs/arms/arm1_optical_cosine_s0
bash scripts/run.sh python scripts/train_spacenet6.py --sensor sar     $COMMON --output outputs/arms/arm2_sar_cosine_s0
bash scripts/run.sh python scripts/train_spacenet6.py --sensor both    $COMMON --output outputs/arms/arm4_both_cosine_s0
bash scripts/run.sh python scripts/train_spacenet6.py --sensor both \
  --distill-teacher outputs/arms/arm1_optical_cosine_s0/model_final.pth $COMMON --output outputs/arms/arm3_distill_cosine_s0
```

Take `tuned_threshold` from a run's final `eval:` line and score validation
once (add `--distill-teacher <teacher>` for arm 3):

```bash
bash scripts/run.sh env REPORT_THR=<threshold> python scripts/score_at_threshold.py \
  --sensor sar --no-wandb --eval-only outputs/arms/arm2_sar_cosine_s0/model_final.pth \
  --eval-dataset spacenet6_val --output outputs/arms/arm2_sar_cosine_s0_val
```

## Provenance

This repository starts a fresh history; the work was developed in
[geoai-detection](https://github.com/benjbritton/geoai-detection). Commit
hashes cited in `docs/` (08c38cd, ef42d13, 79b113f, 9157c3c) and in each run's
`code_sha256.txt` refer to that development history. The code here is
byte-identical to what arm 3 hashed; arms 1, 2 and 4 ran earlier versions of
`train_spacenet6.py` (and arms 1 and 2 of `swin_nch.py`), which this tree
extends. Arm 1 is the cosine seed 0 run of the schedule study, and the reported
validation passes ran `score_at_threshold.py` from `outputs/arms/`.

## License and data

Code and written record: MIT (`LICENSE`). SpaceNet 6 ([Shermeyer et al.
2020](https://arxiv.org/abs/2004.06500)) is by SpaceNet Partners under CC BY-SA
4.0; the figures in `posts/figures/` are derived from its imagery and labels
and carry that license. No trained weights are released, since they would carry
the ShareAlike obligation. `NOTICE` lists the attribution, the tracked files
that describe the dataset, and the third-party terms.
