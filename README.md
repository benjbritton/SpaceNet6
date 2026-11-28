# SpaceNet6

Building footprints from optical and SAR imagery on SpaceNet 6 (Rotterdam),
with Mask2Former Swin-T on detectron2. FA26 Independent Study, Benjamin Jay
Britton.

Four arms are trained under one protocol and scored once on the held-out east
band:

| Arm | Input at inference | Val F1 | Val AP |
|---|---|---|---|
| 1 optical | 4 optical bands | **0.405** | **12.18** |
| 4 fusion | 4 optical + 4 SAR bands (early fusion) | 0.389 | 11.30 |
| 3 distilled SAR | 4 SAR bands, trained against the frozen arm 1 model | 0.246 | 4.02 |
| 2 SAR | 4 SAR bands | 0.248 | 3.64 |

One training seed per arm. The training schedule (cosine) was chosen in a
six-run study against Mask2Former's step schedule and X-1, a windowed
learning-rate controller. The full tables, the arm designs and the protocol
are in the two specs:

- [`docs/x1_spec_v1.md`](docs/x1_spec_v1.md): the X-1 controller and the
  schedule study (locked 2026-11-25), with addenda recording the study result
  and all four arms.
- [`docs/arm3_spec_v1.md`](docs/arm3_spec_v1.md): the optical-teacher →
  SAR-student distillation (locked 2026-11-27), with its result.

## Protocol

- **Splits.** Val is the CosmiQ baseline's east band (705 tiles, 53,391
  buildings), used once per arm. From the 2,349 tiles west of it, `tune` is
  the 298-tile band next to val and `tunetrain` the 1,784 tiles whose ground
  lies wholly outside the tune tiles' ground. Every arm trains on `tunetrain`.
- **Training.** COCO instance-segmentation weights with the patch-embedding
  stem widened to the input's channels, 500 queries, AdamW at 1e-4 (backbone
  ×0.1), batch 2, AMP, cosine to 1e-6 over 17,840 steps, seed 0.
- **Scoring.** The score threshold maximising SpaceNet F1 (IoU 0.5) on `tune`
  at the end of training is applied unchanged to val; val F1 at that threshold
  is reported with COCO mask AP.

## Layout

| Path | What it is |
|---|---|
| `src/detlab/datasets/spacenet6.py` | dataset registration, band normalisation, the paired-sensor mapper |
| `src/detlab/models/swin_nch.py` | N-channel Swin-T stem and the stem conventions for each sensor |
| `src/detlab/distill.py` | arm 3: teacher wrapper, adapters and distillation losses |
| `src/detlab/x1.py`, `study_hooks.py` | the X-1 controller, the per-step log and the fixed-tile probe |
| `src/detlab/eval_prep.py`, `spacenet_f1.py` | SpaceNet F1 with the threshold sweep, prepared once per tile |
| `scripts/train_spacenet6.py` | the training entry point for every arm |
| `scripts/score_at_threshold.py` | the single val pass at a given threshold |
| `scripts/make_*.py`, `spacenet6_*.py` | splits, COCO build, band statistics, stem weights, checks |
| `configs/` | model configs, split membership, band statistics |
| `docker/` | the detectron2 base image and the Mask2Former layer |

## Reproducing

**Requirements.** Linux with Docker and the NVIDIA Container Toolkit, a GPU
with at least 20 GB (the runs peaked at 19.3 GB), and about 125 GB of disk for
the SpaceNet 6 train tarball (42 GB) and its extracted tiles (81 GB). The test
tarball is not used.

**Images.**

```bash
docker build -t m2/detectron2:cu124-torch251 -f docker/Dockerfile.detectron2 docker/
docker build -t m2/detectron2-m2f:cu124-torch251 -f docker/Dockerfile.mask2former docker/
export IMAGE=m2/detectron2-m2f:cu124-torch251
```

**Data.** Download `SN6_buildings_AOI_11_Rotterdam_train.tar.gz` from the
SpaceNet registry on AWS Open Data and extract it so that
`data/spacenet6/train/AOI_11_Rotterdam/` holds `PS-RGBNIR`, `SAR-Intensity`
and `geojson_buildings`. `data/` may be a symlink; `scripts/run.sh` mounts its
target.

**Preparation.** The split, band statistics and tuning split are tracked in
`configs/`; the scripts that made them are kept so they can be checked.

```bash
bash scripts/run.sh python scripts/make_spacenet6_coco.py        # data/spacenet6/coco/
bash scripts/run.sh python scripts/make_m2f_stem_weights.py --sensor optical --queries 500
bash scripts/run.sh python scripts/make_m2f_stem_weights.py --sensor sar --queries 500
bash scripts/run.sh python scripts/make_m2f_stem_weights.py --sensor both --queries 500
```

**Arms.** Common arguments:

```bash
COMMON="--no-wandb --train-dataset spacenet6_tunetrain --eval-dataset spacenet6_tune \
  --schedule cosine --max-iter 17840 --eval-period 1784 --probe-period 100 --seed 0"
bash scripts/run.sh python scripts/train_spacenet6.py --sensor optical $COMMON --output outputs/arms/arm1_optical_cosine_s0
bash scripts/run.sh python scripts/train_spacenet6.py --sensor sar     $COMMON --output outputs/arms/arm2_sar_cosine_s0
bash scripts/run.sh python scripts/train_spacenet6.py --sensor both    $COMMON --output outputs/arms/arm4_both_cosine_s0
bash scripts/run.sh python scripts/train_spacenet6.py --sensor both \
  --distill-teacher outputs/arms/arm1_optical_cosine_s0/model_final.pth $COMMON --output outputs/arms/arm3_distill_cosine_s0
```

**Val pass.** Take `tuned_threshold` from the run's final `eval:` line and
score val once at it (add `--distill-teacher <teacher>` for arm 3):

```bash
bash scripts/run.sh env REPORT_THR=<threshold> python scripts/score_at_threshold.py \
  --sensor sar --no-wandb --eval-only outputs/arms/arm2_sar_cosine_s0/model_final.pth \
  --eval-dataset spacenet6_val --output outputs/arms/arm2_sar_cosine_s0_val
```

## Provenance

This repository starts a fresh history. The work was developed in
[geoai-detection](https://github.com/benjbritton/geoai-detection), and the
commit hashes cited in `docs/` (08c38cd, ef42d13, 79b113f, 9157c3c) and
recorded in each run's `code_sha256.txt` refer to that development history.
The code files here are byte-identical to the versions arm 3 hashed, so its
recorded SHA-256 values can be checked against this tree; arms 1, 2 and 4 ran
earlier versions of `train_spacenet6.py` (and arms 1 and 2 of `swin_nch.py`),
which this tree extends. Arm 1 was the
`cosine` seed 0 run of the schedule study (`outputs/study/cosine_s0/`), and the
reported val passes ran `score_at_threshold.py` from `outputs/arms/`.

## Licence

Code and written record: MIT (`LICENSE`). SpaceNet 6 is CC BY-SA 4.0, and
nothing derived from it is tracked here; see `NOTICE` for the attribution, the
three tracked files that describe the dataset, and the third-party terms.
