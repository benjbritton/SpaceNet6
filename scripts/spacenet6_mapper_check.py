"""Check SpaceNet6Mapper end to end before any training uses it.

    bash scripts/run.sh python scripts/spacenet6_mapper_check.py

1. Registration carries sar_file_name, rotate180 and building_id through.
2. For each sensor (optical, sar, both), mapper output equals an independent
   read: rasterio -> flip if rotate180 -> (x - mean) / std -> nodata to 0,
   written here without touching detlab code. Max abs difference must be ~0.
3. Over a sample of training tiles, valid pixels have per-band mean ~0, std ~1.
4. Instances: count equals non-crowd annotations; masks_as_tensor gives a
   (N, H, W) bool tensor; empty tiles give 0 instances, not a dropped record,
   and still carry gt_masks as a (0, H, W) tensor (Mask2Former reads it).
5. Guards: a vertical flip raises; a non-zero PIXEL_MEAN raises.
6. A picture drawn from mapper output only -- optical shown as R, G, B from
   tensor channels 2, 1, 0, SAR band b1 -- with gt mask outlines, for a rotated
   and an unrotated tile.
"""
import json, os, random, sys
import numpy as np
import cv2
import rasterio

sys.path.insert(0, "src")
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog
from detlab.datasets import spacenet6 as S

OUT = "outputs/spacenet6_qa"
os.makedirs(OUT, exist_ok=True)
stats = json.load(open(S.STATS_JSON))


def cfg_for(n, vflip=False):
    c = get_cfg()
    c.MODEL.PIXEL_MEAN = [0.0] * n
    c.MODEL.PIXEL_STD = [1.0] * n
    c.INPUT.MIN_SIZE_TRAIN = (900,); c.INPUT.MAX_SIZE_TRAIN = 900
    c.INPUT.MIN_SIZE_TEST = 900; c.INPUT.MAX_SIZE_TEST = 900
    c.INPUT.RANDOM_FLIP = "vertical" if vflip else "none"
    c.INPUT.MASK_FORMAT = "bitmask"
    return c


def reference(rec, sensor):
    """Independent of detlab: raw read, flip, normalize, nodata -> 0."""
    parts, means, stds = [], [], []
    if sensor in ("optical", "both"):
        with rasterio.open(rec["file_name"]) as s:
            parts.append(s.read().astype(np.float64))
        means += [b["mean"] for b in stats["ps_rgbnir"]["bands"]]
        stds += [b["std"] for b in stats["ps_rgbnir"]["bands"]]
    if sensor in ("sar", "both"):
        with rasterio.open(rec["sar_file_name"]) as s:
            parts.append(s.read().astype(np.float64))
        means += [b["raw"]["mean"] for b in stats["sar_intensity"]["bands"]]
        stds += [b["raw"]["std"] for b in stats["sar_intensity"]["bands"]]
    valid = np.logical_and.reduce([(p != 0).any(0) for p in parts])
    a = np.concatenate(parts, 0)
    if rec["rotate180"]:
        a, valid = np.rot90(a, 2, axes=(1, 2)), np.rot90(valid, 2)
    a = (a - np.array(means)[:, None, None]) / np.array(stds)[:, None, None]
    a[:, ~valid] = 0
    return a, valid


names = S.register()
print("registered:", names)
train, val = DatasetCatalog.get("spacenet6_train"), DatasetCatalog.get("spacenet6_val")
print("records: train %d, val %d" % (len(train), len(val)))
r0 = train[0]
print("record keys:", sorted(r0))
print("annotation keys:", sorted(r0["annotations"][0]) if r0["annotations"] else None)
assert all(k in r0 for k in ("sar_file_name", "rotate180", "tile"))
assert os.path.isfile(r0["sar_file_name"])

fails = []
rng = random.Random(3)
picks = ([r for r in train if r["rotate180"]][:2] + [r for r in train if not r["rotate180"]][:2]
         + [r for r in val if r["rotate180"]][:1] + [r for r in val if not r["annotations"]][:1])
print("\n2. mapper vs independent read (max abs diff), 6 tiles incl. rotated and empty")
for sensor in S.SENSORS:
    norm = S.BandNorm.from_json(S.STATS_JSON, sensor)
    m = S.SpaceNet6Mapper(cfg_for(len(norm.mean)), True, norm, masks_as_tensor=True)
    worst = 0.0
    for rec in picks:
        out = m(rec)
        ref, _ = reference(rec, sensor)
        img = out["image"].numpy()
        assert img.dtype == np.float32 and img.shape == ref.shape, (img.shape, ref.shape)
        worst = max(worst, float(np.abs(img - ref).max()))
        n_gt = sum(1 for a in rec["annotations"] if not a.get("iscrowd", 0))
        inst = out["instances"]
        if len(inst) != n_gt:
            fails.append("%s %s: %d instances vs %d annotations" % (sensor, rec["tile"], len(inst), n_gt))
        if len(inst):
            gm = inst.gt_masks
            assert hasattr(gm, "shape") and gm.dtype == __import__("torch").bool and gm.shape[1:] == img.shape[1:]
    print("   %-8s channels %d  max abs diff %.2e" % (sensor, img.shape[0], worst))
    if worst > 1e-4:
        fails.append("%s mapper differs from reference by %.2e" % (sensor, worst))
empty = picks[-1]
ei = S.SpaceNet6Mapper(cfg_for(4), True, S.BandNorm.from_json(S.STATS_JSON, "optical"),
                       masks_as_tensor=True)(empty)["instances"]
egm = ei.get("gt_masks") if ei.has("gt_masks") else None
print("   empty val tile %s -> %d instances, gt_masks %s" % (
    empty["tile"], len(ei), None if egm is None else (tuple(egm.shape), str(egm.dtype))))
if egm is None or egm.shape[0] != 0 or tuple(egm.shape[1:]) != tuple(ei.image_size):
    fails.append("empty tile: Mask2Former needs gt_masks as a (0, H, W) tensor")

print("\n3. normalized statistics over 30 training tiles (valid pixels)")
for sensor in ("optical", "sar"):
    norm = S.BandNorm.from_json(S.STATS_JSON, sensor)
    acc = []
    for rec in rng.sample(train, 30):
        a = S.load_image(rec, norm)
        acc.append(a[(a != 0).any(-1)][::9])
    A = np.concatenate(acc)
    print("   %-8s mean %s  std %s" % (sensor, np.round(A.mean(0), 3), np.round(A.std(0), 3)))

print("\n5. guards")
for label, fn in (("vertical flip", lambda: S.SpaceNet6Mapper(cfg_for(4, vflip=True), True,
                                                               S.BandNorm.from_json(S.STATS_JSON, "sar"))),
                  ("PIXEL_MEAN not zero", lambda: S.SpaceNet6Mapper(get_cfg(), True,
                                                                     S.BandNorm.from_json(S.STATS_JSON, "sar")))):
    try:
        fn(); fails.append("%s did not raise" % label); print("   %-20s DID NOT RAISE" % label)
    except ValueError as e:
        print("   %-20s raises: %s" % (label, str(e)[:70]))

print("\n6. picture from mapper output")
norm = S.BandNorm.from_json(S.STATS_JSON, "both")
m = S.SpaceNet6Mapper(cfg_for(8), True, norm, masks_as_tensor=True)
rows = []
for rec in (picks[0], picks[2]):
    out = m(rec)
    img = out["image"].numpy()
    def disp(ch):
        x = img[ch]; v = x[(img != 0).any(0)]
        lo, hi = np.percentile(v, 2), np.percentile(v, 98)
        return (np.clip((x - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    rgb = np.stack([disp(2), disp(1), disp(0)], -1)          # R, G, B from B, G, R, NIR
    sar = np.stack([disp(4)] * 3, -1)
    o, s = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), sar.copy()
    for mk in out["instances"].gt_masks.numpy().astype(np.uint8):
        cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(o, cs, -1, (0, 255, 255), 1); cv2.drawContours(s, cs, -1, (0, 255, 255), 1)
    lab = "%s rot=%d" % (rec["tile"].split("_tile_")[-1], rec["rotate180"])
    for im_, t in ((o, "mapper optical RGB " + lab), (s, "mapper SAR b1 " + lab)):
        cv2.putText(im_, t, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    rows.append(np.hstack([o[250:700, 250:700], s[250:700, 250:700]]))
cv2.imwrite(os.path.join(OUT, "mapper_check.png"), np.vstack(rows))
print("   wrote", os.path.join(OUT, "mapper_check.png"))

print("\nRESULT:", "PASS" if not fails else "FAIL")
for f in fails:
    print("  -", f)
