"""Check the SpaceNet 6 COCO geometry against the imagery, both sensors.

    bash scripts/run.sh python scripts/spacenet6_overlay_qa.py

Same purpose as overlay_qa.py for SpaceNet 2 -- counts cannot catch a wrong
transform -- with two additions the 180-degree rotation makes necessary:

1. PICTURES. Rotated and unrotated tiles, PS-RGBNIR and SAR side by side, each
   pixel array rotated exactly as the mapper will rotate it (arr[:, ::-1, ::-1]
   when rotate180), with the COCO polygons drawn on top.

2. A NUMBER. For a sample of tiles, the source geojson is rasterized directly
   onto the raster's own grid with rasterio.features.rasterize -- a path that
   shares no code with geojson_to_coco -- rotated the same way, and compared
   with the union of the COCO masks. A shift, a flip on one axis, or a rotation
   applied twice shows up as IoU far below 1; agreement is limited only by
   polygon-versus-pixel-centre rasterization at building edges.

Display stretch only -- NOT the training preprocessing decision.
Output: outputs/spacenet6_qa/
"""
import json, os, random
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
import cv2
import pycocotools.mask as mask_util

ROOT = "data/spacenet6/train/AOI_11_Rotterdam"
OUT = "outputs/spacenet6_qa"
os.makedirs(OUT, exist_ok=True)


def load(split):
    d = json.load(open("data/spacenet6/coco/%s.json" % split))
    by = {}
    for a in d["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    return d, by


def stretch(a, valid):
    v = a[valid]
    lo, hi = (np.percentile(v, 2), np.percentile(v, 98)) if v.size else (0, 1)
    return (np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def optical_rgb(path, rot):
    with rasterio.open(path) as s:
        arr = s.read().astype(np.float32)
        desc = s.descriptions, [c.name for c in s.colorinterp]
    if rot:
        arr = arr[:, ::-1, ::-1]
    valid = arr.sum(0) > 0
    # Bands 1-3 shown as R,G,B in file order; band order is printed below.
    rgb = np.stack([stretch(arr[i], valid) for i in (0, 1, 2)], -1)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), desc


def sar_gray(path, rot):
    with rasterio.open(path) as s:
        hh = s.read(1).astype(np.float32)
    if rot:
        hh = hh[::-1, ::-1]
    valid = hh > 0
    db = np.where(valid, 10 * np.log10(np.maximum(hh, 1e-6)), 0)
    g = stretch(db, valid)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def draw(img, anns, label):
    img = img.copy()
    for a in anns:
        col = (0, 0, 255) if a["iscrowd"] else (0, 255, 255)
        for poly in a["segmentation"]:
            pts = np.round(np.array(poly).reshape(-1, 2)).astype(np.int32)
            cv2.polylines(img, [pts], True, col, 1, cv2.LINE_AA)
    cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    return img


# ---- 1. pictures --------------------------------------------------------
sheets = []
band_info = None
for split in ("val", "train"):
    d, by = load(split)
    imgs = {im["id"]: im for im in d["images"]}
    for rot in (True, False):
        cands = sorted(((len(v), k) for k, v in by.items()
                        if imgs[k]["rotate180"] == rot), reverse=True)
        image_id = cands[len(cands) // 10][1]      # busy but not the extreme
        im, anns = imgs[image_id], by[image_id]
        opt, band_info = optical_rgb(os.path.join(ROOT, im["file_name"]), rot)
        sar = sar_gray(os.path.join(ROOT, im["sar_file_name"]), rot)
        tag = "%s %s rot=%d n=%d" % (split, im["tile"].split("_tile_")[-1],
                                     rot, len(anns))
        o, s = draw(opt, anns, "PS-RGBNIR " + tag), draw(sar, anns, "SAR HH " + tag)
        base = "%s_%s_rot%d" % (split, im["tile"], rot)
        cv2.imwrite(os.path.join(OUT, base + "_optical.png"), o)
        cv2.imwrite(os.path.join(OUT, base + "_sar.png"), s)
        # Zoom: the 300x300 window holding the most buildings, upscaled 2x.
        cx = np.array([a["bbox"][0] + a["bbox"][2] / 2 for a in anns])
        cy = np.array([a["bbox"][1] + a["bbox"][3] / 2 for a in anns])
        best = max(((((cx >= x) & (cx < x + 300) & (cy >= y) & (cy < y + 300)).sum(), x, y)
                    for x in range(0, 601, 50) for y in range(0, 601, 50)))
        _, x, y = best
        zo = cv2.resize(o[y:y + 300, x:x + 300], (600, 600), interpolation=cv2.INTER_NEAREST)
        zs = cv2.resize(s[y:y + 300, x:x + 300], (600, 600), interpolation=cv2.INTER_NEAREST)
        row = np.hstack([cv2.resize(o, (600, 600)), zo, cv2.resize(s, (600, 600)), zs])
        sheets.append(row)
        print("picture:", base, "| buildings", len(anns), "| zoom window x%d y%d" % (x, y))
cv2.imwrite(os.path.join(OUT, "contact_sheet.png"), np.vstack(sheets))
print("PS-RGBNIR band descriptions / colorinterp:", band_info)

# ---- 2. number ----------------------------------------------------------
rng = random.Random(6)
rows = []
for split in ("val", "train"):
    d, by = load(split)
    sample = rng.sample(d["images"], 100)
    for im in sample:
        anns = by.get(im["id"], [])
        lab = [f for f in os.listdir(os.path.join(ROOT, "geojson_buildings"))
               if f.endswith(im["tile"] + ".geojson")][0]
        gj = json.load(open(os.path.join(ROOT, "geojson_buildings", lab)))
        src_crs = gj.get("crs", {}).get("properties", {}).get("name", "EPSG:4326")
        with rasterio.open(os.path.join(ROOT, im["file_name"])) as s:
            geoms = [transform_geom(src_crs, s.crs.to_string(), f["geometry"])
                     for f in gj["features"] if f.get("geometry")]
            ref = (rasterize([(g, 1) for g in geoms], out_shape=(s.height, s.width),
                             transform=s.transform, dtype="uint8")
                   if geoms else np.zeros((s.height, s.width), np.uint8))
        if im["rotate180"]:
            ref = ref[::-1, ::-1]
        h, w = im["height"], im["width"]
        coco = np.zeros((h, w), np.uint8)
        for a in anns:
            rle = mask_util.merge(mask_util.frPyObjects(a["segmentation"], h, w))
            coco |= mask_util.decode(rle)
        # Also the deliberately WRONG alternative: rotation not applied.
        wrong = ref[::-1, ::-1]
        def iou(a, b):
            u = (a | b).sum()
            return 1.0 if u == 0 else (a & b).sum() / u
        rows.append((split, im["rotate180"], iou(ref, coco), iou(wrong, coco),
                     int(ref.sum() > 0)))

rows = np.array(rows, dtype=object)
print("\nmask agreement, COCO vs independent rasterization (100 tiles per split)")
print("%-6s %-9s %6s %12s %14s" % ("split", "rotate180", "tiles", "IoU median/min",
                                    "unrotated ref"))
for split in ("val", "train"):
    for rot in (True, False):
        r = rows[(rows[:, 0] == split) & (rows[:, 1] == rot) & (rows[:, 4] == 1)]
        if len(r):
            print("%-6s %-9s %6d   %.3f / %.3f     %.3f" % (
                split, rot, len(r), np.median(r[:, 2].astype(float)),
                r[:, 2].astype(float).min(), np.median(r[:, 3].astype(float))))
print("(last column: same comparison WITHOUT un-rotating the reference -- "
      "should be low for rotate180=True, i.e. the check can tell the difference)")
print("wrote", OUT)
