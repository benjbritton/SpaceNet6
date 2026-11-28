#!/usr/bin/env python
"""Train Mask2Former Swin-T on SpaceNet 6 (Rotterdam), one sensor, tracked in W&B.

Run inside the Mask2Former image -- see scripts/run.sh.

    IMAGE=m2/detectron2-m2f:cu124-torch251 bash scripts/run.sh \
        python scripts/train_spacenet6.py --sensor optical --smoke --offline \
        --project spacenet6-pending

Arm 1 is --sensor optical (PS-RGBNIR), arm 2 is --sensor sar (SAR-Intensity;
stem from the SpaceNet 6 baseline convention, see detlab.models.swin_nch), and
arm 4 is --sensor both (8-channel early fusion: the optical stem, then the SAR
stem, both x 1/sqrt(2)).

Follows scripts/train_spacenet.py. What differs, and why:
1. Model, optimizer, schedule are Mask2Former's: the config is built by
   swin_nch.m2f_cfg, and build_optimizer / build_lr_scheduler are taken from
   Mask2Former's own train_net.Trainer rather than detectron2's SGD defaults.
2. Weights are a converted file (scripts/make_m2f_stem_weights.py) with a JSON
   sidecar. The script refuses to start if the sidecar's sensor, channel count
   or query count disagrees with the config.
3. COCO evaluation is segm only, with max dets raised to DETECTIONS_PER_IMAGE:
   Mask2Former returns placeholder zero boxes, and COCO's default cap of 100
   detections would truncate tiles with up to 447 buildings.
4. Seeds explicitly, as train_spacenet.py does: cfg.SEED alone is inert.
5. Evaluators sit behind detlab.eval_prep.PreparedEvaluators, which moves each
   tile's masks to the CPU once, as bool, above a score floor. Periodic
   evaluation uses floor 0.01 by default; the evaluation after training and
   --eval-only use 0 unless --eval-score-floor is given.
6. For the schedule study (docs/x1_spec_v1.md): every run writes steps.jsonl
   (loss and LR at every step); --probe-period adds the fixed-tile probe loss
   (probe.jsonl); --train-dataset / --eval-dataset select tunetrain / tune.
   The GPU cache is emptied before and after each evaluation.
7. --schedule m2f|cosine|x1 with --max-iter N sets the schedule over an N-step
   horizon: m2f drops x0.1 at round(0.889 N) and round(0.963 N); cosine runs
   from BASE_LR to 1e-6; x1 is detlab.x1 (needs --probe-period). --stop-iter
   ends a run early without changing the schedule's horizon, unlike --iters.
8. Arm 3 is --sensor both --distill-teacher <arm-1 model_final.pth>: the model
   is detlab.distill.DistillM2F, a 4-channel SAR student (initialised from the
   arm-2 stem file) plus the frozen optical teacher. The 8-channel loader keeps
   the two inputs pixel-aligned; the student alone is evaluated, on channels
   4-7. Spec: docs/arm3_spec_v1.md.
"""

import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from detectron2.data import build_detection_test_loader, build_detection_train_loader
from detectron2.utils.env import seed_all_rng
from detectron2.utils.logger import setup_logger

from detlab.datasets import spacenet6
from detlab.eval_prep import PreparedEvaluators
from detlab.models import swin_nch          # registers the backbone, applies m2f_compat
from detlab.spacenet_f1 import SpaceNetF1Evaluator
from detlab.trainer import LabTrainer
from detlab.wandb_registry import resolve as resolve_project
from train_net import Trainer as M2FTrainer   # /opt/Mask2Former/train_net.py

EXPERIMENT_KEY = "spacenet6"
ARM = {"optical": 1, "sar": 2, "both": 4}

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIG = os.path.join(REPO, "configs", "spacenet6_m2f_swinT.yaml")
SPLIT_JSON = os.path.join(REPO, "configs", "spacenet6_split.json")
WEIGHTS_DIR = os.path.join(REPO, ".cache", "weights")


class SpaceNet6Trainer(LabTrainer):
    """LabTrainer with Mask2Former's optimizer and schedule and the SN6 mapper.

    `norm` is a class attribute because detectron2 calls the loader builders
    as classmethods. Set it before constructing the trainer.
    """

    norm = None
    eval_score_floor = 0.0
    probe_period = 0                       # 0 = no probe (docs/x1_spec_v1.md 3.1)
    probe_dataset = "spacenet6_tunetrain"
    probe_tiles = 64
    schedule = None                        # None = the config's own (m2f at 23,500)
    x1_mult = None
    x1_spec = None
    distill_teacher = None                 # arm 3: path of the frozen teacher's weights
    student_init = None                    # arm 3: the student's initial weights
    eval_only = False

    @classmethod
    def build_model(cls, cfg):
        model = super().build_model(cfg)
        if not cls.distill_teacher:
            return model
        from detectron2.checkpoint import DetectionCheckpointer
        from detectron2.modeling import build_model
        from detlab.distill import DistillM2F
        # Student and teacher are the same 4-channel network; each loads its
        # own weights here. In training the trainer's own load is skipped
        # (resume_or_load); with --eval-only it loads the whole saved wrapper.
        DetectionCheckpointer(model).load(cls.student_init)
        teacher = build_model(cfg)
        DetectionCheckpointer(teacher).load(cls.distill_teacher)
        return DistillM2F(model, teacher).to(cfg.MODEL.DEVICE)

    def resume_or_load(self, resume=True):
        if self.distill_teacher and not self.eval_only:
            return None
        return super().resume_or_load(resume=resume)

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        from detectron2.evaluation import COCOEvaluator

        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        print("eval score floor:", cls.eval_score_floor)
        return PreparedEvaluators([
            COCOEvaluator(dataset_name, tasks=("segm",), output_dir=output_folder,
                          max_dets_per_image=cfg.TEST.DETECTIONS_PER_IMAGE),
            SpaceNetF1Evaluator(dataset_name),
        ], score_floor=cls.eval_score_floor)

    @classmethod
    def mapper(cls, cfg, is_train):
        # Arm 3 reads 8 channels into a 4-channel model (DistillM2F splits
        # them), so the mapper's check is made against the data's channel
        # count; both networks' PIXEL_MEAN/STD are 0 and 1 as for every arm.
        if cls.distill_teacher:
            cfg = cfg.clone()
            cfg.defrost()
            n = len(cls.norm.mean)
            cfg.MODEL.PIXEL_MEAN, cfg.MODEL.PIXEL_STD = [0.0] * n, [1.0] * n
        return spacenet6.SpaceNet6Mapper(cfg, is_train, cls.norm, masks_as_tensor=True)

    @classmethod
    def build_train_loader(cls, cfg):
        return build_detection_train_loader(cfg, mapper=cls.mapper(cfg, True))

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        return build_detection_test_loader(cfg, dataset_name, mapper=cls.mapper(cfg, False))

    @classmethod
    def build_optimizer(cls, cfg, model):
        return M2FTrainer.build_optimizer(cfg, model)

    @classmethod
    def build_lr_scheduler(cls, cfg, optimizer):
        if cls.schedule == "x1":
            # Mask2Former's warmup (10 iters at factor 1.0) is a no-op, so
            # X-1 starts at BASE_LR with no wrapper.
            from detectron2.solver.lr_scheduler import LRMultiplier
            return LRMultiplier(optimizer, multiplier=cls.x1_mult,
                                max_iter=cfg.SOLVER.MAX_ITER)
        return M2FTrainer.build_lr_scheduler(cfg, optimizer)

    @classmethod
    def test(cls, cfg, model, evaluators=None):
        # Inside training, inference ran at 1.8-2.5 s per tile against 0.17 s
        # standalone (arm-1 v1 run), with the GPU full. Returning the training
        # process's cached blocks before evaluating brought it to 0.17 s per
        # tile at every evaluation of the 4,000-iteration schedule pilot
        # (outputs/schedule_pilot), with no slowdown late in the run.
        torch.cuda.empty_cache()
        try:
            return super().test(cfg, model, evaluators)
        finally:
            torch.cuda.empty_cache()

    def build_hooks(self):
        from detlab.study_hooks import ProbeHook, StepLogHook

        hook_list = super().build_hooks()
        step_log = StepLogHook(os.path.join(self.cfg.OUTPUT_DIR, "steps.jsonl"))
        if self.distill_teacher:
            step_log.KEYS = StepLogHook.KEYS + ("loss_distill_feat", "loss_distill_mask")
        extra = [step_log]
        if self.probe_period > 0:
            mapper = self.mapper(self.cfg, True)
            # Labels kept, augmentation dropped: the test-time augmentation list
            # (a resize that is a no-op at 900 px) replaces the training one.
            from detectron2.data import detection_utils as utils
            from detectron2.data import transforms as T
            mapper.augmentations = T.AugmentationList(utils.build_augmentation(self.cfg, False))
            extra.append(ProbeHook(self.cfg, mapper, self.probe_dataset,
                                   os.path.join(self.cfg.OUTPUT_DIR, "probe.jsonl"),
                                   period=self.probe_period, n_tiles=self.probe_tiles))
        if self.schedule == "x1":
            from detlab.x1 import X1Hook
            # Spec section 7 header: what exactly ran. Content hashes rather
            # than only the commit, so an uncommitted tree is still pinned.
            probe = [h for h in extra if type(h).__name__ == "ProbeHook"]
            files = ("docs/x1_spec_v1.md", "src/detlab/x1.py", "scripts/train_spacenet6.py")
            header = {"seed": self.cfg.SEED, "E": self.cfg.TEST.EVAL_PERIOD,
                      "probe_tiles_sha256": probe[0].digest if probe else None,
                      "git_head": _git_head(),
                      "sha256": {f: hashlib.sha256(open(os.path.join(REPO, f), "rb").read())
                                 .hexdigest() for f in files}}
            extra.append(X1Hook(self.cfg, os.path.join(self.cfg.OUTPUT_DIR, "x1_trace.jsonl"),
                                self.x1_mult, spec=self.x1_spec, header_extra=header))
        # PeriodicWriter stays last so it flushes what these hooks stored.
        return hook_list[:-1] + extra + hook_list[-1:]


def _git_head():
    """Commit hash from .git without needing git in the image."""
    try:
        head = open(os.path.join(REPO, ".git", "HEAD")).read().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        path = os.path.join(REPO, ".git", ref)
        if os.path.exists(path):
            return open(path).read().strip()
        for line in open(os.path.join(REPO, ".git", "packed-refs")):
            if line.strip().endswith(" " + ref):
                return line.split()[0]
    except OSError:
        pass
    return None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sensor", choices=["optical", "sar", "both"], default="optical")
    p.add_argument("--distill-teacher", default=None, metavar="WEIGHTS",
                   help="arm 3: frozen optical teacher (an arm-1 model_final.pth); "
                        "needs --sensor both; the model is a 4-channel SAR student")
    p.add_argument("--weights", default=None,
                   help="converted checkpoint; default .cache/weights/"
                        "m2f_swinT_coco_<sensor><n>_q<queries>.pkl")
    p.add_argument("--seed", type=int, default=None,
                   help="training RNG; NOT the split, fixed in spacenet6_split.json")
    p.add_argument("--iters", type=int, default=None,
                   help="MAX_ITER, keeping only the config's STEPS below it")
    p.add_argument("--schedule", choices=["m2f", "cosine", "x1"], default=None,
                   help="LR schedule over the --max-iter horizon (schedule study)")
    p.add_argument("--max-iter", type=int, default=None,
                   help="schedule horizon; with --schedule m2f the drops scale to it")
    p.add_argument("--stop-iter", type=int, default=None,
                   help="end training after N iterations; the schedule keeps its horizon")
    p.add_argument("--x1-window", type=int, default=None,
                   help="override X-1's window X (plumbing checks only)")
    p.add_argument("--x1-start-mult", type=float, default=None,
                   help="start X-1 at this fraction of BASE_LR (plumbing checks only, so "
                        "an up-nudge can be applied)")
    p.add_argument("--eval-period", type=int, default=None)
    p.add_argument("--batch", type=int, default=None, help="SOLVER.IMS_PER_BATCH")
    p.add_argument("--lr", type=float, default=None, help="SOLVER.BASE_LR")
    p.add_argument("--output", default=None)
    p.add_argument("--project", default=None,
                   help="override the registry. There is no spacenet6 entry yet, "
                        "so a W&B run needs this until one is added")
    p.add_argument("--run-name", default=None)
    p.add_argument("--offline", action="store_true",
                   help="W&B offline: the run is kept under wandb/ and can be "
                        "uploaded later with `wandb sync -p <project> <run dir>`")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--eval-only", default=None, metavar="WEIGHTS",
                   help="skip training; load these weights and evaluate")
    p.add_argument("--eval-dataset", default=None,
                   help="override DATASETS.TEST, e.g. spacenet6_tune")
    p.add_argument("--train-dataset", default=None,
                   help="override DATASETS.TRAIN, e.g. spacenet6_tunetrain for the "
                        "schedule study")
    p.add_argument("--probe-period", type=int, default=0,
                   help="fixed-tile probe loss every N steps (0 = off); see "
                        "docs/x1_spec_v1.md section 3.1")
    p.add_argument("--probe-dataset", default="spacenet6_tunetrain")
    p.add_argument("--probe-tiles", type=int, default=64)
    p.add_argument("--eval-score-floor", type=float, default=None,
                   help="drop predictions below this score before evaluating; default "
                        "0.01 for periodic evaluation, 0 for --eval-only. The "
                        "evaluation after training always uses 0")
    p.add_argument("--no-eval", action="store_true",
                   help="skip evaluation entirely, for memory/throughput probes")
    p.add_argument("--smoke", action="store_true",
                   help="500 iters, no periodic eval, one eval at the end")
    return p.parse_args()


def model_sensor(args):
    """The sensor the network is built for: the SAR student under distillation."""
    return "sar" if args.distill_teacher else args.sensor


def build_cfg(args):
    if args.sensor not in swin_nch.IN_CHANS:
        sys.exit("--sensor %s: stem initialisation is not defined yet (only %s)"
                 % (args.sensor, ", ".join(swin_nch.IN_CHANS)))
    if args.distill_teacher and args.sensor != "both":
        sys.exit("--distill-teacher needs --sensor both (paired optical + SAR tiles)")
    ms = model_sensor(args)
    cfg = swin_nch.m2f_cfg(ms)
    cfg.merge_from_file(CONFIG)

    n, q = cfg.MODEL.SWIN.IN_CHANS, cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES
    cfg.MODEL.WEIGHTS = args.weights or os.path.join(
        WEIGHTS_DIR, "m2f_swinT_coco_%s%d%s.pkl" % (ms, n, "" if q == 100 else "_q%d" % q))
    args.init_weights = cfg.MODEL.WEIGHTS       # before --eval-only replaces it

    if args.smoke:
        cfg.SOLVER.MAX_ITER = 500
        cfg.SOLVER.STEPS = []
        cfg.TEST.EVAL_PERIOD = 0
        cfg.SOLVER.CHECKPOINT_PERIOD = 100000
        cfg.OUTPUT_DIR = os.path.join(REPO, "outputs", "spacenet6_smoke")
    if args.iters is not None:
        cfg.SOLVER.MAX_ITER = args.iters
        cfg.SOLVER.STEPS = [s for s in cfg.SOLVER.STEPS if s < args.iters]
    if args.max_iter is not None:
        if args.iters is not None:
            sys.exit("--iters and --max-iter are exclusive")
        cfg.SOLVER.MAX_ITER = args.max_iter
    if args.schedule is not None:
        if args.max_iter is None:
            sys.exit("--schedule needs --max-iter")
        n = cfg.SOLVER.MAX_ITER
        if args.schedule == "m2f":
            cfg.SOLVER.LR_SCHEDULER_NAME = "WarmupMultiStepLR"
            cfg.SOLVER.STEPS = (round(0.889 * n), round(0.963 * n))
        elif args.schedule == "cosine":
            cfg.SOLVER.LR_SCHEDULER_NAME = "WarmupCosineLR"
            cfg.SOLVER.BASE_LR_END = 1e-6
            cfg.SOLVER.STEPS = ()
        else:
            cfg.SOLVER.STEPS = ()
    if args.eval_period is not None:
        cfg.TEST.EVAL_PERIOD = args.eval_period
    if args.batch is not None:
        cfg.SOLVER.IMS_PER_BATCH = args.batch
    if args.lr is not None:
        cfg.SOLVER.BASE_LR = args.lr
    if args.seed is not None:
        cfg.SEED = args.seed
    if args.eval_dataset is not None:
        cfg.DATASETS.TEST = (args.eval_dataset,)
    if args.train_dataset is not None:
        cfg.DATASETS.TRAIN = (args.train_dataset,)
    if args.eval_only is not None:
        cfg.MODEL.WEIGHTS = args.eval_only
    if args.no_eval:
        cfg.DATASETS.TEST = ()
        cfg.TEST.EVAL_PERIOD = 0
    if args.output is not None:
        cfg.OUTPUT_DIR = args.output
    if not os.path.isabs(cfg.OUTPUT_DIR):
        cfg.OUTPUT_DIR = os.path.join(REPO, cfg.OUTPUT_DIR)
    return cfg


def check_weights(cfg, args):
    """The converted file must match the config it is loaded into."""
    if args.eval_only:
        return None
    side_path = cfg.MODEL.WEIGHTS[:-4] + ".json"
    if not os.path.exists(side_path):
        sys.exit("no sidecar %s; make the weights with scripts/make_m2f_stem_weights.py "
                 "--sensor %s --queries %d" % (side_path, model_sensor(args),
                                               cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES))
    side = json.load(open(side_path))
    want = {"sensor": model_sensor(args), "in_chans": cfg.MODEL.SWIN.IN_CHANS,
            "num_queries": cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES}
    got = {k: side.get(k, 100 if k == "num_queries" else None) for k in want}
    if got != want:
        sys.exit("weights %s were made for %s, config needs %s" % (cfg.MODEL.WEIGHTS, got, want))
    return side


def main():
    args = parse_args()
    setup_logger()
    if args.offline:
        os.environ["WANDB_MODE"] = "offline"

    os.chdir(REPO)
    print("registered:", spacenet6.register())

    cfg = build_cfg(args)
    side = check_weights(cfg, args)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    seed_all_rng(None if cfg.SEED < 0 else cfg.SEED)
    arm = 3 if args.distill_teacher else ARM.get(args.sensor)
    print("arm / sensor  :", arm, "/", args.sensor,
          "| channels", cfg.MODEL.SWIN.IN_CHANS)
    print("weights       :", cfg.MODEL.WEIGHTS)
    if args.distill_teacher:
        if not os.path.exists(args.distill_teacher):
            sys.exit("no teacher weights at %s" % args.distill_teacher)
        from detlab import distill
        with open(args.distill_teacher, "rb") as f:
            t_sha = hashlib.sha256(f.read()).hexdigest()
        print("distill       : student sar (init %s) | teacher %s sha256 %s | levels %s + mask_features"
              " | lambda feat %s mask %s" % (os.path.basename(args.init_weights), args.distill_teacher,
                                            t_sha, ",".join(distill.LEVELS), distill.LAMBDA_FEAT,
                                            distill.LAMBDA_MASK))
        SpaceNet6Trainer.distill_teacher = args.distill_teacher
        SpaceNet6Trainer.student_init = args.init_weights
    SpaceNet6Trainer.eval_only = bool(args.eval_only)
    print("seed          :", "random" if cfg.SEED < 0 else cfg.SEED)
    print("queries / dets:", cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES, "/",
          cfg.TEST.DETECTIONS_PER_IMAGE)
    print("iterations    :", cfg.SOLVER.MAX_ITER, "| batch", cfg.SOLVER.IMS_PER_BATCH,
          "| lr", cfg.SOLVER.BASE_LR, "| optimizer", cfg.SOLVER.OPTIMIZER,
          "| backbone x", cfg.SOLVER.BACKBONE_MULTIPLIER, "| amp", cfg.SOLVER.AMP.ENABLED)
    print("filter empty  :", cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS,
          "(False keeps the 107 no-building training tiles)")

    SpaceNet6Trainer.norm = spacenet6.BandNorm.from_json(spacenet6.STATS_JSON, args.sensor)
    SpaceNet6Trainer.probe_period = args.probe_period
    SpaceNet6Trainer.probe_dataset = args.probe_dataset
    SpaceNet6Trainer.probe_tiles = args.probe_tiles
    SpaceNet6Trainer.schedule = args.schedule
    if args.schedule == "x1":
        from detlab import x1
        spec = dict(x1.SPEC)
        if args.x1_window is not None:
            spec["X"] = args.x1_window
        if args.x1_window is None and args.probe_period != spec["P"]:
            sys.exit("x1 needs --probe-period %d (spec P)" % spec["P"])
        if args.probe_period <= 0:
            sys.exit("x1 needs the probe (--probe-period)")
        spec["P"] = args.probe_period      # differs from the spec only in plumbing
        if not cfg.DATASETS.TEST or cfg.TEST.EVAL_PERIOD <= 0:
            sys.exit("x1 needs a periodic tune evaluation for its veto")
        if args.x1_start_mult is not None and args.x1_window is None:
            sys.exit("--x1-start-mult is for plumbing checks; it needs --x1-window")
        SpaceNet6Trainer.x1_mult = x1.X1Multiplier(args.x1_start_mult or 1.0)
        SpaceNet6Trainer.x1_spec = spec
    print("schedule      :", args.schedule or "config", "| horizon", cfg.SOLVER.MAX_ITER,
          "| steps", tuple(cfg.SOLVER.STEPS), "| scheduler", cfg.SOLVER.LR_SCHEDULER_NAME
          if args.schedule != "x1" else "X-1", "| stop at", args.stop_iter or cfg.SOLVER.MAX_ITER)
    print("datasets      : train", cfg.DATASETS.TRAIN, "| test", cfg.DATASETS.TEST,
          "| probe", (args.probe_dataset, args.probe_tiles, args.probe_period)
          if args.probe_period else "off")

    run = None
    if not args.no_wandb:
        import wandb

        with open(SPLIT_JSON, "rb") as f:
            split_sha = hashlib.sha256(f.read()).hexdigest()
        run = wandb.init(
            project=resolve_project(EXPERIMENT_KEY, args.project),
            name=args.run_name or "spacenet6-arm%s-m2f-swinT-%s-seed%d-%s" % (
                ARM.get(args.sensor, "x"), args.sensor, cfg.SEED,
                time.strftime("%Y%m%d-%H%M%S")),
            config={
                "arm": ARM.get(args.sensor),
                "sensor": args.sensor,
                "model": "Mask2Former Swin-T",
                "init": side["source_url"] if side else args.eval_only,
                "weights_sha256": side["weights_sha256"] if side else None,
                "queries": cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES,
                "dets_per_image": cfg.TEST.DETECTIONS_PER_IMAGE,
                "split_sha256": split_sha,
                "train_dataset": list(cfg.DATASETS.TRAIN),
                "test_dataset": list(cfg.DATASETS.TEST),
                "probe_period": args.probe_period,
                "schedule": args.schedule,
                "stop_iter": args.stop_iter,
                "seed": cfg.SEED,
                "max_iter": cfg.SOLVER.MAX_ITER,
                "base_lr": cfg.SOLVER.BASE_LR,
                "ims_per_batch": cfg.SOLVER.IMS_PER_BATCH,
                "optimizer": cfg.SOLVER.OPTIMIZER,
                "backbone_multiplier": cfg.SOLVER.BACKBONE_MULTIPLIER,
                "filter_empty": cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS,
                "amp": cfg.SOLVER.AMP.ENABLED,
                "input_size": cfg.INPUT.MIN_SIZE_TRAIN[0],
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
            },
        )
        print("W&B run:", run.url if run.url else "offline, under %s" % run.dir)

    trainer = SpaceNet6Trainer(cfg)
    trainer.resume_or_load(resume=False)
    if args.stop_iter is not None:
        if not 0 < args.stop_iter <= cfg.SOLVER.MAX_ITER:
            sys.exit("--stop-iter must lie in (0, MAX_ITER]")
        trainer.max_iter = args.stop_iter    # the scheduler keeps MAX_ITER as horizon
    if args.eval_only:
        SpaceNet6Trainer.eval_score_floor = args.eval_score_floor or 0.0
        results = SpaceNet6Trainer.test(cfg, trainer.model)
        print("eval-only on %s:" % (cfg.DATASETS.TEST,), results)
        if run is not None:
            run.finish()
        return
    SpaceNet6Trainer.eval_score_floor = (0.01 if args.eval_score_floor is None
                                         else args.eval_score_floor)
    trainer.train()

    # Training peak is the max_mem field in the d2.utils.events log lines:
    # TorchMemoryStats resets the peak counter every 100 iterations.
    # The reported evaluation runs with no score floor, even though the last
    # periodic evaluation (floored) covered the same weights.
    results = None
    if cfg.DATASETS.TEST:
        SpaceNet6Trainer.eval_score_floor = 0.0
        results = SpaceNet6Trainer.test(cfg, trainer.model)
    print("eval:", results)
    if run is not None and results:
        run.summary.update({"final/%s" % k: v for k, v in results.get("segm", {}).items()})
        run.summary.update({"final/f1_%s" % k: v for k, v in results.get("spacenet", {}).items()})
    print("artifacts in:", cfg.OUTPUT_DIR)
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
