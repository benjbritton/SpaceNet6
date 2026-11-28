"""Hooks for the learning-rate schedule study (docs/x1_spec_v1.md).

StepLogHook   total loss, final-layer loss terms and LR at EVERY step, to
              <OUTPUT_DIR>/steps.jsonl. metrics.json keeps only 20-step
              medians, which is what limited the noise estimate in
              outputs/probe/x_bounds.py.

ProbeHook     loss on a fixed set of training tiles every P steps, to
              <OUTPUT_DIR>/probe.jsonl and to the event storage as
              probe/total_loss. Spec section 3.1.

The probe must measure the model and nothing else, so each pass:
  - uses the same tiles every time, mapped without augmentation once, on the
    first pass, and then held in CPU memory. Every pass hands the model
    shallow copies of the cached dicts; Mask2Former moves the image and
    instances to the GPU (new tensors) and never writes to its inputs, and
    outputs/probe/probe_check.py checks the cache against a fresh mapping;
  - runs under torch.no_grad(), with no optimizer involvement;
  - keeps the model in training mode, which is the only mode in which
    Mask2Former returns losses, but switches every DropPath and Dropout module
    to eval (Swin-T's drop-path rate is 0.3);
  - forks the CPU and CUDA RNG and seeds it identically each pass.
    Mask2Former's matcher and mask loss sample points at random, so without
    this the probe loss would carry sampling noise, and the probe would also
    advance the training RNG stream;
  - restores every module's training flag in a finally block.
Swin-T and the Mask2Former head use LayerNorm and GroupNorm, which keep no
running statistics, so a training-mode forward changes no model state.
"""

import hashlib
import json
import os
import re
import time

import numpy as np
import torch
from detectron2.data import DatasetCatalog
from detectron2.engine import HookBase

PROBE_RNG_SEED = 12345
TILE_RE = re.compile(r"(\d{14}_\d{14})_tile_(\d+)")


class StepLogHook(HookBase):
    """One JSON line per training step: iteration, LR, total and final-layer losses."""

    KEYS = ("total_loss", "loss_ce", "loss_mask", "loss_dice")

    def __init__(self, path, flush_every=200):
        self.path = path
        self.flush_every = flush_every
        self._buf = []

    def before_train(self):
        # Append-only; a resumed run continues the same file.
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

    def after_step(self):
        st = self.trainer.storage
        hist = st.histories()
        rec = {"iter": self.trainer.iter}
        for k in self.KEYS + ("lr",):
            if k in hist:
                rec[k] = float(hist[k].latest())
        self._buf.append(rec)
        if len(self._buf) >= self.flush_every:
            self._flush()

    def after_train(self):
        self._flush()

    def _flush(self):
        if not self._buf:
            return
        with open(self.path, "a") as f:
            for r in self._buf:
                f.write(json.dumps(r) + "\n")
        self._buf = []


def select_probe_tiles(dataset_name, n=64, seed=0):
    """n tiles, n/4 per building-count quartile, spread across strips.

    Deterministic: the same dataset, n and seed always give the same tiles.
    Counts are non-crowd annotations. Within a quartile, tiles are visited in
    a seeded random order and a tile is taken only if its strip is not yet
    used, until the quartile runs out of new strips.
    """
    dicts = DatasetCatalog.get(dataset_name)
    rows = []
    for d in dicts:
        m = TILE_RE.search(os.path.basename(d["file_name"]))
        strip, k = m.group(1), "%s_tile_%s" % m.groups()
        cnt = sum(1 for a in d.get("annotations", []) if not a.get("iscrowd", 0))
        rows.append((cnt, k, strip, d))
    rows.sort(key=lambda r: (r[0], r[1]))
    per = n // 4
    rng = np.random.RandomState(seed)
    chosen, strips = [], set()
    for q in range(4):
        group = rows[q * len(rows) // 4:(q + 1) * len(rows) // 4]
        order = rng.permutation(len(group))
        picked = [group[i] for i in order if group[i][2] not in strips][:per]
        for r in picked:
            strips.add(r[2])
        if len(picked) < per:                      # out of new strips
            rest = [group[i] for i in order if group[i] not in picked]
            picked += rest[:per - len(picked)]
        chosen += picked
    chosen.sort(key=lambda r: r[1])
    keys = [r[1] for r in chosen]
    digest = hashlib.sha256("\n".join(keys).encode()).hexdigest()
    return [r[3] for r in chosen], keys, [r[0] for r in chosen], digest


class ProbeHook(HookBase):
    """Fixed-tile training loss every `period` steps (spec section 3.1)."""

    def __init__(self, cfg, mapper, dataset_name, path, period=100, n_tiles=64,
                 batch=2, seed=0):
        self.cfg = cfg
        self.mapper = mapper
        self.period = period
        self.batch = batch
        self.path = path
        self.amp = cfg.SOLVER.AMP.ENABLED
        self.dicts, self.keys, self.counts, self.digest = select_probe_tiles(
            dataset_name, n_tiles, seed)
        self.dataset_name = dataset_name
        self.seed = seed
        self._cache = None
        self.cache_bytes = 0

    def _mapped(self):
        if self._cache is None:
            self._cache = [self.mapper(d) for d in self.dicts]
            nb = 0
            for r in self._cache:
                nb += r["image"].numel() * r["image"].element_size()
                inst = r.get("instances")
                if inst is not None and inst.has("gt_masks"):
                    m = inst.gt_masks
                    m = getattr(m, "tensor", m)
                    nb += m.numel() * m.element_size()
            self.cache_bytes = nb
        return self._cache

    def before_train(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps({
                "header": True, "dataset": self.dataset_name, "n_tiles": len(self.keys),
                "seed": self.seed, "period": self.period, "batch": self.batch,
                "amp_fp16": self.amp, "rng_seed": PROBE_RNG_SEED,
                "tiles_sha256": self.digest, "tiles": self.keys,
                "building_counts": self.counts}) + "\n")
        self._probe(self.trainer.iter, before=True)

    def after_step(self):
        if (self.trainer.iter + 1) % self.period == 0:
            self._probe(self.trainer.iter)

    def _probe(self, it, before=False):
        model = self.trainer.model
        was_training = {m: m.training for m in model.modules()}
        t0 = time.time()
        sums, n_batches = {}, 0
        try:
            model.train()
            for m in model.modules():
                name = type(m).__name__
                if name == "DropPath" or isinstance(m, torch.nn.Dropout):
                    m.eval()
            devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
            with torch.random.fork_rng(devices=devices), torch.no_grad():
                torch.manual_seed(PROBE_RNG_SEED)
                tm = time.time()
                cached = self._mapped()
                t_map = time.time() - tm
                for i in range(0, len(cached), self.batch):
                    batch = [dict(r) for r in cached[i:i + self.batch]]
                    with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                        losses = model(batch)
                    for k, v in losses.items():
                        sums[k] = sums.get(k, 0.0) + float(v)
                    sums["total_loss"] = sums.get("total_loss", 0.0) + float(
                        sum(losses.values()))
                    n_batches += 1
        finally:
            for m, flag in was_training.items():
                m.training = flag
        torch.cuda.synchronize()
        dt = time.time() - t0
        means = {k: v / n_batches for k, v in sums.items()}
        rec = {"iter": it, "before_train": before, "seconds": round(dt, 2),
               "seconds_mapping": round(t_map, 2),
               "cache_gb": round(self.cache_bytes / 1e9, 3),
               "total_loss": means["total_loss"],
               "loss_ce": means.get("loss_ce"), "loss_mask": means.get("loss_mask"),
               "loss_dice": means.get("loss_dice")}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if not before:
            self.trainer.storage.put_scalar("probe/total_loss", means["total_loss"],
                                            smoothing_hint=False)
            self.trainer.storage.put_scalar("probe/seconds", dt, smoothing_hint=False)
