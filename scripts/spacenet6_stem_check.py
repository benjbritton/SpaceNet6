"""Check the 4-channel Swin-T stem before arm 1 trains on it.

    IMAGE=m2/detectron2-m2f:cu124-torch251 bash scripts/run.sh \
        python scripts/spacenet6_stem_check.py

1. Load: the converted checkpoint into D2SwinTransformerNch. List missing,
   unexpected and shape-mismatched keys; only the 80-class COCO head should
   mismatch, against the 1-class head.
2. Stem weights in the model equal expand_stem(original) exactly.
3. Mapping: on real tiles, the 4-channel conv with NIR zeroed equals the
   original 3-channel conv on the R, G, B bands (tensor channels 2, 1, 0).
   This is what shows the channel order is right.
4. NIR's effect: patch-embedding output with NIR versus without, before and
   after the patch LayerNorm (std ratio, per-token cosine similarity).
5. One bf16 training step on real tiles through SpaceNet6Mapper: losses
   finite, gradient reaches the stem's NIR filters, peak GPU memory.
"""
import json, random, sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "src")
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import DatasetCatalog
from detectron2.modeling import build_model
from detlab.datasets import spacenet6 as S
from detlab.models import swin_nch as M

WEIGHTS = ".cache/weights/m2f_swinT_coco_optical4.pkl"
N_TILES = 16
random.seed(0)

side = json.load(open(WEIGHTS[:-4] + ".json"))
assert side["source_url"] == M.SWIN_T_COCO_INSTANCE_URL
cfg = M.m2f_cfg("optical", WEIGHTS)
cfg.INPUT.MIN_SIZE_TRAIN = (896,); cfg.INPUT.MAX_SIZE_TRAIN = 896
cfg.INPUT.RANDOM_FLIP = "horizontal"
model = build_model(cfg)
ck = DetectionCheckpointer(model)
inc = ck._load_model(ck._load_file(WEIGHTS))
print("== 1. load")
print("missing   :", inc.missing_keys)
print("unexpected:", inc.unexpected_keys)
print("shape mismatch:", [(k, tuple(a), tuple(b)) for k, a, b in inc.incorrect_shapes])

print("== 2. stem weights")
import pickle
from detectron2.utils.file_io import PathManager
orig = pickle.load(open(PathManager.get_local_path(M.SWIN_T_COCO_INSTANCE_URL), "rb"),
                   encoding="latin1")["model"]
w3 = torch.as_tensor(np.asarray(orig[M.STEM_KEY]))
b = torch.as_tensor(np.asarray(orig["backbone.patch_embed.proj.bias"]))
proj = model.backbone.patch_embed.proj
w4 = proj.weight.detach().cpu()
print("model stem", tuple(w4.shape), "== expand_stem(original):",
      torch.equal(w4, torch.as_tensor(M.expand_stem(w3.numpy(), "optical"))),
      "| bias == original:", torch.equal(proj.bias.detach().cpu(), b))

S.register()
recs = DatasetCatalog.get("spacenet6_train")
norm = S.BandNorm.from_json(S.STATS_JSON, "optical")
sample = random.sample(recs, N_TILES)
x4 = torch.stack([torch.as_tensor(S.load_image(r, norm)).float() for r in sample])
x4 = x4.permute(0, 3, 1, 2) if x4.shape[-1] == 4 else x4
x4 = x4.cuda()
model.cuda().eval()
pe = model.backbone.patch_embed
with torch.no_grad():
    print("== 3. mapping (tiles: %d, input %s)" % (N_TILES, tuple(x4.shape)))
    x0 = x4.clone(); x0[:, 3] = 0
    # Ampere runs cuDNN convs in TF32 by default (~1e-3 relative); compare in
    # full fp32 so a channel-order error cannot hide inside rounding.
    torch.backends.cudnn.allow_tf32 = False
    y3 = F.conv2d(x4[:, [2, 1, 0]], w3.cuda(), b.cuda(), stride=4)
    y0 = proj(x0)
    yw = F.conv2d(x4[:, [0, 1, 2]], w3.cuda(), b.cuda(), stride=4)
    print("4-ch with NIR zeroed vs original 3-ch on R,G,B: max abs diff %.2e (|y| max %.2f)"
          % ((y0 - y3).abs().max().item(), y3.abs().max().item()))
    print("same, against the wrong order (B,G,R fed as R,G,B): max abs diff %.2e"
          % (y0 - yw).abs().max().item())
    torch.backends.cudnn.allow_tf32 = True

    print("== 4. NIR's effect on the patch embedding")
    y4 = proj(x4)
    ln = lambda y: pe.norm(y.flatten(2).transpose(1, 2))
    t0, t4 = ln(y0), ln(y4)
    cos = F.cosine_similarity(t0, t4, dim=-1)
    print("pre-norm std: without NIR %.3f, with NIR %.3f (ratio %.3f)"
          % (y0.std().item(), y4.std().item(), (y4.std() / y0.std()).item()))
    print("post-LayerNorm per-token cosine(with, without): median %.3f, p5 %.3f, p95 %.3f"
          % tuple(torch.quantile(cos.flatten().float()[::7], torch.tensor([.5, .05, .95], device=cos.device)).tolist()))
    vn = lambda t: torch.linalg.vector_norm(t, dim=(0, 2, 3))
    print("filter norm per input channel (B, G, R, NIR):",
          [round(v, 4) for v in vn(w4).tolist()])

print("== 5. one bf16 training step")
mapper = S.SpaceNet6Mapper(cfg, True, norm, masks_as_tensor=True)
batch = [mapper(dict(r)) for r in sample[:4]]
print("batch: images", [tuple(d["image"].shape) for d in batch],
      "instances", [len(d["instances"]) for d in batch])
model.train(); model.zero_grad(set_to_none=True)
torch.cuda.reset_peak_memory_stats()
with torch.autocast("cuda", dtype=torch.bfloat16):
    losses = model(batch)
total = sum(losses.values())
total.backward()
g = proj.weight.grad
print("loss terms %d, total %.3f, all finite: %s"
      % (len(losses), total.item(), all(torch.isfinite(v).item() for v in losses.values())))
print("stem grad norm per input channel (B, G, R, NIR):",
      [round(v, 5) for v in vn(g).tolist()])
print("peak GPU memory, batch 4: %.2f GB" % (torch.cuda.max_memory_allocated() / 1e9))
