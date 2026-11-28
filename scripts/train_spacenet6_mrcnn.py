#!/usr/bin/env python
"""Mask R-CNN R50-FPN on SpaceNet 6 optical: the SpaceNet 2 recipe on arm 1's data.

Run inside the Mask2Former image (it carries detectron2 and the model zoo):

    IMAGE=m2/detectron2-m2f:cu124-torch251 bash scripts/run.sh \
        python scripts/train_spacenet6_mrcnn.py --no-wandb

A check on arm 1, not a fifth arm. Config chain: model-zoo
mask_rcnn_R_50_FPN_3x <- configs/spacenet2_mask_rcnn_R50_FPN.yaml (the SN2
recipe) <- configs/spacenet6_mask_rcnn_R50_FPN.yaml (what SN6 forces).

SHARED WITH ARM 1 (scripts/train_spacenet6.py)
  datasets and buffered split, SpaceNet6Mapper (rotate180, per-band z-score,
  nodata 0, horizontal-only flips), the evaluators behind PreparedEvaluators
  (COCO segm with max dets = DETECTIONS_PER_IMAGE, SpaceNet F1 @IoU 0.5), the
  score floor (0.01 periodic, 0 for the reported evaluation), seeding,
  steps.jsonl, and the GPU cache emptied around evaluation.

SN2 RECIPE, UNCHANGED
  detectron2 SGD (momentum 0.9, wd 1e-4), batch 16, LR 0.02, warmup 1000,
  ROI batch 512 per image, AMP, input 640-800 train / 800 test.

STEM
  COCO R50 conv1 takes B, G, R (MSRA weights, INPUT.FORMAT BGR). PS-RGBNIR is
  B, G, R, NIR on disk, so channels 0-2 take the pretrained filters as they are
  and NIR takes their mean -- the same rule as arm 1's swin_nch.expand_stem,
  where the RGB-to-BGR reordering is needed and here is not. Written once to
  .cache/weights/mrcnn_r50fpn_coco_optical4.pkl with a JSON sidecar.

INPUT SCALE
  The COCO R50 was trained on mean-subtracted 0-255 pixels (PIXEL_STD 1), so
  its input spread is ~57 per channel, and its BatchNorm is frozen, so it
  cannot adapt to arm 1's unit-variance input. The mapper's std is divided by
  57.4 (mean of 57.12, 57.375, 58.395, the ImageNet std x 255), which makes the
  input z x 57.4. Nodata and padding stay at exactly 0.
"""

import argparse
import hashlib
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import build_detection_test_loader, build_detection_train_loader
from detectron2.engine import DefaultTrainer
from detectron2.utils.env import seed_all_rng
from detectron2.utils.logger import setup_logger

from detlab.datasets import spacenet6
import train_spacenet6 as ts

BASE = "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
REPO = ts.REPO
SN2_CONFIG = os.path.join(REPO, "configs", "spacenet2_mask_rcnn_R50_FPN.yaml")
CONFIG = os.path.join(REPO, "configs", "spacenet6_mask_rcnn_R50_FPN.yaml")
WEIGHTS = os.path.join(ts.WEIGHTS_DIR, "mrcnn_r50fpn_coco_optical4.pkl")
INPUT_SCALE = 57.4
STEM_KEY = "backbone.bottom_up.stem.conv1.weight"


class MaskRCNNTrainer(ts.SpaceNet6Trainer):
    """Arm 1's trainer with detectron2's own optimizer and schedule, R-CNN masks."""

    @classmethod
    def build_train_loader(cls, cfg):
        return build_detection_train_loader(
            cfg, mapper=spacenet6.SpaceNet6Mapper(cfg, True, cls.norm, masks_as_tensor=False))

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        return build_detection_test_loader(
            cfg, dataset_name,
            mapper=spacenet6.SpaceNet6Mapper(cfg, False, cls.norm, masks_as_tensor=False))

    @classmethod
    def build_optimizer(cls, cfg, model):
        return DefaultTrainer.build_optimizer(cfg, model)

    @classmethod
    def build_lr_scheduler(cls, cfg, optimizer):
        return DefaultTrainer.build_lr_scheduler(cfg, optimizer)


def make_weights(src):
    """4-channel stem from the COCO checkpoint; idempotent, checked by sidecar."""
    side_path = WEIGHTS[:-4] + ".json"
    if os.path.exists(WEIGHTS) and os.path.exists(side_path):
        return json.load(open(side_path))
    with open(src, "rb") as f:
        ck = pickle.load(f, encoding="latin1")
    model = ck["model"]
    w = np.asarray(model[STEM_KEY])
    assert w.shape[1] == 3, w.shape
    out = np.concatenate([w, w.mean(axis=1, keepdims=True)], axis=1)
    model[STEM_KEY] = out
    ck["model"] = model
    os.makedirs(os.path.dirname(WEIGHTS), exist_ok=True)
    with open(WEIGHTS, "wb") as f:
        pickle.dump(ck, f)
    side = {"source": os.path.relpath(src, REPO),
            "source_url": model_zoo.get_checkpoint_url(BASE),
            "sensor": "optical", "in_chans": 4,
            "stem_rule": "channels 0-2 = COCO conv1 (B,G,R) as is; channel 3 (NIR) = their mean",
            "weights_sha256": hashlib.sha256(open(WEIGHTS, "rb").read()).hexdigest()}
    json.dump(side, open(side_path, "w"), indent=1)
    return side


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--iters", type=int, default=None)
    p.add_argument("--eval-period", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--eval-dataset", default=None, help="override DATASETS.TEST")
    p.add_argument("--no-wandb", action="store_true",
                   help="required for now: W&B is on hold")
    p.add_argument("--no-eval", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.no_wandb:
        sys.exit("W&B logging for SpaceNet 6 is on hold; pass --no-wandb")
    setup_logger()
    os.chdir(REPO)
    print("registered:", spacenet6.register())

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(BASE))
    cfg.merge_from_file(SN2_CONFIG)
    cfg.merge_from_file(CONFIG)
    # Four input channels; the mapper normalizes, so the model must not.
    cfg.MODEL.PIXEL_MEAN = [0.0] * 4
    cfg.MODEL.PIXEL_STD = [1.0] * 4
    if args.iters is not None:
        cfg.SOLVER.MAX_ITER = args.iters
        cfg.SOLVER.STEPS = tuple(s for s in cfg.SOLVER.STEPS if s < args.iters)
    if args.eval_period is not None:
        cfg.TEST.EVAL_PERIOD = args.eval_period
    if args.seed is not None:
        cfg.SEED = args.seed
    if args.eval_dataset is not None:
        cfg.DATASETS.TEST = (args.eval_dataset,)
    if args.no_eval:
        cfg.DATASETS.TEST = ()
        cfg.TEST.EVAL_PERIOD = 0
    if args.output is not None:
        cfg.OUTPUT_DIR = args.output
    if not os.path.isabs(cfg.OUTPUT_DIR):
        cfg.OUTPUT_DIR = os.path.join(REPO, cfg.OUTPUT_DIR)

    from detectron2.utils.file_io import PathManager
    src = PathManager.get_local_path(model_zoo.get_checkpoint_url(BASE))
    side = make_weights(src)
    cfg.MODEL.WEIGHTS = WEIGHTS
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(cfg.OUTPUT_DIR, "config.yaml"), "w") as f:
        f.write(cfg.dump())

    seed_all_rng(None if cfg.SEED < 0 else cfg.SEED)
    norm = spacenet6.BandNorm.from_json(spacenet6.STATS_JSON, "optical")
    norm = spacenet6.BandNorm(norm.mean, norm.std / INPUT_SCALE, "optical")
    MaskRCNNTrainer.norm = norm
    MaskRCNNTrainer.probe_period = 0

    print("model         : Mask R-CNN R50-FPN, SN2 recipe | weights", cfg.MODEL.WEIGHTS)
    print("weights sha256:", side["weights_sha256"][:12])
    print("seed          :", "random" if cfg.SEED < 0 else cfg.SEED)
    print("iterations    :", cfg.SOLVER.MAX_ITER, "| steps", cfg.SOLVER.STEPS,
          "| batch", cfg.SOLVER.IMS_PER_BATCH, "| lr", cfg.SOLVER.BASE_LR,
          "| warmup", cfg.SOLVER.WARMUP_ITERS, "| amp", cfg.SOLVER.AMP.ENABLED)
    print("dets / input  :", cfg.TEST.DETECTIONS_PER_IMAGE, "| x%.1f" % INPUT_SCALE,
          "| sizes", cfg.INPUT.MIN_SIZE_TRAIN, cfg.INPUT.MIN_SIZE_TEST,
          "| flip", cfg.INPUT.RANDOM_FLIP, "| masks", cfg.INPUT.MASK_FORMAT)
    print("datasets      : train", cfg.DATASETS.TRAIN, "| test", cfg.DATASETS.TEST,
          "| filter empty", cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS)

    trainer = MaskRCNNTrainer(cfg)
    trainer.resume_or_load(resume=False)
    MaskRCNNTrainer.eval_score_floor = 0.01
    t0 = time.time()
    trainer.train()
    print("training wall : %.1f min" % ((time.time() - t0) / 60))

    results = None
    if cfg.DATASETS.TEST:
        MaskRCNNTrainer.eval_score_floor = 0.0
        t1 = time.time()
        results = MaskRCNNTrainer.test(cfg, trainer.model)
        print("final eval    : %.1f min" % ((time.time() - t1) / 60))
    print("eval:", results)
    if results:
        with open(os.path.join(cfg.OUTPUT_DIR, "final_eval.json"), "w") as f:
            json.dump(results, f, indent=1, default=float)
    print("artifacts in:", cfg.OUTPUT_DIR)


if __name__ == "__main__":
    main()
