"""Memory and speed of Mask2Former Swin-T on SN6 tiles, by number of queries.

    IMAGE=m2/detectron2-m2f:cu124-torch251 bash scripts/run.sh \
        python scripts/spacenet6_query_probe.py --queries 300 --batch 4

Mask2Former finds at most one object per query (default 100) and returns at
most TEST.DETECTIONS_PER_IMAGE (default 100). SN6 tiles reach 419 buildings in
train and 447 in val, so both must rise; this measures what that costs. One
query count per process, so each peak is clean.

Worst case on purpose: batches are drawn from the densest training tiles
(most non-crowd buildings), since matcher cost and per-target losses grow
with targets. Training step as the real run takes it: Mask2Former's own
optimizer (AdamW, backbone x0.1, full-model clipping), autocast, backward,
step. Reports peak allocated and reserved memory, and s/iter over the steps
after the first two.
"""
import argparse, os, sys, time

# Must be set before torch initialises CUDA, so before the import.
# expandable_segments:True is not usable here: on WSL2 it fails in the first
# step with "CUDA driver error: unknown error" (outputs/probe/query_probe3.log).
if "--alloc-conf" in sys.argv:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = sys.argv[sys.argv.index("--alloc-conf") + 1]

import torch

sys.path.insert(0, "src")
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import DatasetCatalog
from detectron2.modeling import build_model
from detlab.datasets import spacenet6 as S
from detlab.models import swin_nch as M
from train_net import Trainer as M2FTrainer   # /opt/Mask2Former/train_net.py

p = argparse.ArgumentParser()
p.add_argument("--queries", type=int, required=True)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--steps", type=int, default=8)
p.add_argument("--densest", type=int, default=64, help="pool of densest tiles to draw from")
p.add_argument("--draw", choices=["densest", "random"], default="densest",
               help="densest: worst case; random: what a typical batch looks like")
p.add_argument("--alloc-conf", default="",
               help="PYTORCH_CUDA_ALLOC_CONF for this process, e.g. "
                    "max_split_size_mb:512,garbage_collection_threshold:0.8")
a = p.parse_args()

W = ".cache/weights/m2f_swinT_coco_optical4.pkl"
cfg = M.m2f_cfg("optical", W)
cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES = a.queries
cfg.TEST.DETECTIONS_PER_IMAGE = a.queries
cfg.INPUT.MIN_SIZE_TRAIN = (900,); cfg.INPUT.MAX_SIZE_TRAIN = 900
cfg.INPUT.RANDOM_FLIP = "horizontal"

model = build_model(cfg).cuda().train()
# The checkpoint holds 100 learned queries (static_query, renamed to query_feat
# on load, and query_embed). Mask2Former renames after the checkpointer's shape
# check, so a mismatch raises instead of being skipped. For a memory probe the
# initial values do not matter: tile the 100 pretrained queries to the count.
ck = DetectionCheckpointer(model)
ckpt = ck._load_file(W)
for k in ("sem_seg_head.predictor.static_query.weight",
          "sem_seg_head.predictor.query_embed.weight"):
    q = torch.as_tensor(ckpt["model"][k])
    reps = -(-a.queries // q.shape[0])
    ckpt["model"][k] = q.repeat(reps, 1)[:a.queries].numpy()
ck._load_model(ckpt)
opt = M2FTrainer.build_optimizer(cfg, model)

S.register()
recs = DatasetCatalog.get("spacenet6_train")
ninst = lambda r: sum(1 for x in r["annotations"] if not x.get("iscrowd", 0))
pool = sorted(recs, key=ninst, reverse=True)[:a.densest] if a.draw == "densest" else recs
mapper = S.SpaceNet6Mapper(cfg, True, S.BandNorm.from_json(S.STATS_JSON, "optical"),
                           masks_as_tensor=True)
torch.manual_seed(0)
times, counts = [], []
torch.cuda.reset_peak_memory_stats()
try:
    for i in range(a.steps):
        idx = torch.randperm(len(pool))[:a.batch].tolist()
        batch = [mapper(dict(pool[j])) for j in idx]
        counts.append([len(d["instances"]) for d in batch])
        torch.cuda.synchronize(); t = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = model(batch)
        loss = sum(losses.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize(); times.append(time.time() - t)
    status = "ok, loss finite: %s" % bool(torch.isfinite(loss))
except torch.OutOfMemoryError:
    status = "OUT OF MEMORY at step %d" % len(times)
steady = times[2:] or times
print("RESULT queries %d batch %d %s | %s | peak allocated %.2f GB, reserved %.2f GB | "
      "%.2f s/iter over %d steps | buildings per tile in batches: min %s max %s"
      % (a.queries, a.batch, a.draw + (" alloc[%s]" % a.alloc_conf if a.alloc_conf else ""), status, torch.cuda.max_memory_allocated() / 1e9,
         torch.cuda.max_memory_reserved() / 1e9,
         sum(steady) / max(1, len(steady)), len(steady),
         min(min(c) for c in counts) if counts else "-",
         max(max(c) for c in counts) if counts else "-"))
