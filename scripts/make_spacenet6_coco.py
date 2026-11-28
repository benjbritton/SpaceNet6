#!/usr/bin/env python
"""Build the SpaceNet 6 COCO files from the location split.

    bash scripts/run.sh python scripts/make_spacenet6_coco.py

ONE COCO FILE SERVES BOTH SENSORS
---------------------------------
Every tile key has a PS-RGBNIR and a SAR-Intensity raster on the same pixel
grid: same CRS, same 900x900 size, and transform coefficients that agree to
1.9e-6 m on a 0.5 m pixel across all 3401 tiles (measured when this was
written). So the footprints are converted once, and each image record names
both rasters -- `file_name` for PS-RGBNIR, `sar_file_name` for SAR. The mapper
picks which to read; the geometry cannot drift between the optical and SAR arms
because there is only one copy of it.

ORIENTATION
-----------
SAR_orientations.txt marks each strip 0 or 1. CosmiQ_SN6_Baseline rotates
orientation-1 tiles 180 degrees before training and inference. This build does
the same for BOTH sensors, so an optical tile and its SAR twin stay
pixel-aligned for the multimodal arms and the single-sensor arms see identical
geometry. Optical imagery has no layover and does not need the rotation; it gets
it for alignment only.

The rotation is split between two places, and they must agree:
  - polygons here are written in the ROTATED frame, x -> W - x, y -> H - y;
  - pixels are rotated at load time by the mapper, keyed on `rotate180`.
No rotated rasters are written. As for SpaceNet 2, pixels are only ever touched
in the mapper, where the transform is a versioned code path rather than a
derivative file. Predictions on a rotate180 tile are in the rotated frame and
must be rotated back before export to map coordinates.

SCORING EXCLUSIONS
------------------
The 12 Building_IDs in val_ignore_building_ids straddle the split boundary and
also appear in training tiles. Their val annotations are kept, marked
iscrowd=1, with `building_id` on every annotation so the link stays auditable.
SpaceNetF1Evaluator skips iscrowd ground truth; whether predictions that land on
those buildings are also excused is a property of the evaluator, not of this
file.

DETERMINISM
-----------
Images are ordered by tile key (strip, then tile number) and numbered from 1;
annotations follow in image order, then Building_ID. `info` carries a creation
time like the SpaceNet 2 files, and coco_content_hash.py ignores `info`, so two
builds can be compared by content hash.

OUTPUT (gitignored, derived)
----------------------------
data/spacenet6/coco/train.json, val.json
file names relative to data/spacenet6/train/AOI_11_Rotterdam
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from detlab.datasets.geojson_to_coco import (CATEGORY_ID, CATEGORY_NAME,
                                             _lazy_imports, geoms_to_pixel)

KEY = re.compile(r"(\d{14}_\d{14})_tile_(\d+)")


def tile_sort_key(key):
    strip, n = KEY.search(key).groups()
    return (strip, int(n))


def index(directory, ext):
    out = {}
    for name in os.listdir(directory):
        m = KEY.search(name)
        if name.endswith(ext) and m:
            out["%s_tile_%s" % m.groups()] = name
    return out


def rotate180(poly, w, h):
    from shapely.geometry import Polygon
    return Polygon([(w - x, h - y) for x, y in poly.exterior.coords])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/spacenet6/train/AOI_11_Rotterdam")
    p.add_argument("--split", default="configs/spacenet6_split.json")
    p.add_argument("--out-dir", default="data/spacenet6/coco")
    args = p.parse_args()

    deps = _lazy_imports()
    rasterio = deps[0]

    split = json.load(open(args.split))
    orient = split["strip_orientation"]
    ignore = set(split["val_ignore_building_ids"])

    opt = index(os.path.join(args.root, "PS-RGBNIR"), ".tif")
    sar = index(os.path.join(args.root, "SAR-Intensity"), ".tif")
    lab = index(os.path.join(args.root, "geojson_buildings"), ".geojson")
    if not (set(opt) == set(sar) == set(lab)):
        raise SystemExit("tile keys differ between PS-RGBNIR, SAR-Intensity "
                         "and geojson_buildings; stopping")

    os.makedirs(args.out_dir, exist_ok=True)
    for name in ("train", "val"):
        keys = sorted(split[name], key=tile_sort_key)
        missing = [k for k in keys if k not in opt]
        if missing:
            raise SystemExit("%d %s tiles missing from disk, e.g. %s"
                             % (len(missing), name, missing[:3]))

        images, annotations, stats = [], [], {}
        ann_id, empty, rotated, ignored = 1, 0, 0, set()
        for image_id, key in enumerate(keys, start=1):
            strip = KEY.search(key).group(1)
            rot = orient[strip] == 1
            path = os.path.join(args.root, "PS-RGBNIR", opt[key])
            ids = []
            with rasterio.open(path) as src:
                w, h = src.width, src.height
                instances = geoms_to_pixel(
                    os.path.join(args.root, "geojson_buildings", lab[key]),
                    src, deps, stats, ids_out=ids)
            images.append({
                "id": image_id,
                "file_name": os.path.join("PS-RGBNIR", opt[key]),
                "sar_file_name": os.path.join("SAR-Intensity", sar[key]),
                "width": w,
                "height": h,
                "tile": key,
                "strip": strip,
                "rotate180": rot,
            })
            rotated += rot
            if not instances:
                empty += 1
            for bid, pieces in sorted(zip(ids, instances),
                                      key=lambda t: (t[0] is None, t[0])):
                if rot:
                    pieces = [rotate180(q, w, h) for q in pieces]
                x0 = min(q.bounds[0] for q in pieces)
                y0 = min(q.bounds[1] for q in pieces)
                x1 = max(q.bounds[2] for q in pieces)
                y1 = max(q.bounds[3] for q in pieces)
                crowd = int(name == "val" and bid in ignore)
                if crowd:
                    ignored.add(bid)
                annotations.append({
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": CATEGORY_ID,
                    "bbox": [x0, y0, x1 - x0, y1 - y0],
                    "area": sum(q.area for q in pieces),
                    "segmentation": [[c for xy in q.exterior.coords for c in xy]
                                     for q in pieces],
                    "iscrowd": crowd,
                    "building_id": bid,
                })
                ann_id += 1

        n_crowd = sum(a["iscrowd"] for a in annotations)
        coco = {
            "info": {
                "description": "SpaceNet 6 %s, location split, both sensors" % name,
                "date_created": datetime.now().isoformat(timespec="seconds"),
                "split_file": args.split,
                "file_name_root": args.root,
                "rotation": "polygons in the rotate180 frame; mapper rotates pixels",
                "geometry_stats": stats,
                "empty_tiles_kept": empty,
                "rotate180_tiles": rotated,
                "iscrowd_annotations": n_crowd,
                "ignore_ids_found": sorted(ignored),
                "unique_building_ids": len({a["building_id"] for a in annotations}),
            },
            "images": images,
            "annotations": annotations,
            "categories": [{"id": CATEGORY_ID, "name": CATEGORY_NAME}],
        }
        out = os.path.join(args.out_dir, "%s.json" % name)
        with open(out, "w") as f:
            json.dump(coco, f)
        src_feats = stats.get("source_features", 0)
        print("%-5s %4d images  %6d annotations from %6d source features  "
              "%4d empty  %4d rotated  %3d iscrowd (%d of %d ignore IDs)  -> %s"
              % (name, len(images), len(annotations), src_feats, empty, rotated,
                 n_crowd, len(ignored), len(ignore) if name == "val" else 0, out))
        print("      geometry:", {k: v for k, v in sorted(stats.items())
                                  if k != "source_features"})
        print("      unique Building_IDs:", coco["info"]["unique_building_ids"])


if __name__ == "__main__":
    main()
