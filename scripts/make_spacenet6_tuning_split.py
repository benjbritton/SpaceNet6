#!/usr/bin/env python
"""Carve the SpaceNet 6 schedule-study tuning set out of the training pool.

WHAT IT IS FOR
--------------
The learning-rate schedule study compares schedules and lets X-1 read
checkpoint metrics. Choosing a schedule by its score on val would leave every
arm's val number tuned to that choice, so the study trains on `tunetrain` and
scores on `tune`. Val (configs/spacenet6_split.json) is not touched. The four
arms train on the full 2,349-tile `train` afterwards; this split exists only
for the study.

THE RULE
--------
Same banding as make_spacenet6_split.py: the CosmiQ baseline's five 940 m
bands, each tile assigned by the easting of its WEST edge. Band 3 (west edge
594370-595310 m E, next to val) becomes `tune`. A training tile is kept in
`tunetrain` only if its 450 m ground lies wholly outside the tuning tiles'
ground; the rest are dropped, as the val split drops tiles that cross its
boundary.

Band 3 was chosen among bands 0-3 (outputs/probe/tuning_split_probe.py) because
it costs the least training data: 1,784 of 2,349 tiles and 86% of building
instances stay, all 203 strips are still represented, and 6 buildings are
shared with tunetrain. The choice used tile and building counts only, no model
scores.

Buildings shared between tune and tunetrain are marked iscrowd=1 in tune.json,
as make_spacenet6_coco.py does for val, so SpaceNetF1Evaluator skips them.

OUTPUT
------
configs/spacenet6_tuning_split.json   membership record (the authority)
data/spacenet6/coco/tunetrain.json    subset of train.json   (gitignored)
data/spacenet6/coco/tune.json         subset of train.json   (gitignored)

The COCO files are subsets of train.json, annotation for annotation, so the
study sees exactly the labels the arms train on.
"""
import argparse
import json
import os
from collections import Counter

from make_spacenet6_split import LEDGE, NGROUPS, REDGE, TILE_M, load_tiles

TUNE_BAND = 3


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/spacenet6")
    p.add_argument("--split", default="configs/spacenet6_split.json")
    p.add_argument("--coco-dir", default="data/spacenet6/coco")
    p.add_argument("--out", default="configs/spacenet6_tuning_split.json")
    a = p.parse_args()

    split = json.load(open(a.split))
    tiles, orient = load_tiles(a.root)
    by_key = {t["key"]: t for t in tiles}
    pool = [by_key[k] for k in split["train"]]

    width = (REDGE - LEDGE) / NGROUPS
    lo_edge = LEDGE + width * TUNE_BAND
    hi_edge = LEDGE + width * (TUNE_BAND + 1)          # 595310, the val boundary
    assert hi_edge == split["boundary_easting_m"]

    tune = [t for t in pool if t["x0"] >= lo_edge]       # band 3 of the pool
    g_lo = min(t["x0"] for t in tune)
    g_hi = max(t["x0"] for t in tune) + TILE_M
    tune_keys = {t["key"] for t in tune}
    rest = [t for t in pool if t["key"] not in tune_keys]
    tunetrain = [t for t in rest if t["x0"] + TILE_M <= g_lo or t["x0"] >= g_hi]
    tt_keys = {t["key"] for t in tunetrain}
    dropped = [t for t in rest if t["key"] not in tt_keys]

    tune_ids = set().union(*(t["ids"] for t in tune))
    tt_ids = set().union(*(t["ids"] for t in tunetrain))
    shared = tune_ids & tt_ids

    assert len(tune) + len(tunetrain) + len(dropped) == len(pool)
    assert not ({t["key"] for t in pool} & set(split["val"]))

    record = {
        "_note": ("SpaceNet 6 schedule-study split, carved from the train list of "
                  "configs/spacenet6_split.json; val is not touched. tune = train "
                  "tiles with west edge >= %.0f m E (CosmiQ band %d); tunetrain = "
                  "train tiles whose ground lies wholly outside the tuning tiles' "
                  "ground (%.0f-%.0f m E). See scripts/make_spacenet6_tuning_split.py."
                  % (lo_edge, TUNE_BAND, g_lo, g_hi)),
        "source_split": a.split,
        "tune_band": TUNE_BAND,
        "tune_band_west_edge_m": [lo_edge, hi_edge],
        "tune_ground_m": [g_lo, g_hi],
        "n_pool": len(pool), "n_tune": len(tune), "n_tunetrain": len(tunetrain),
        "n_dropped": len(dropped),
        "verification": {
            "tune_unique_buildings": len(tune_ids),
            "tunetrain_unique_buildings": len(tt_ids),
            "tune_instances": sum(len(t["ids"]) for t in tune),
            "tunetrain_instances": sum(len(t["ids"]) for t in tunetrain),
            "shared_buildings": len(shared),
            "tune_strips": len({t["strip"] for t in tune}),
            "tunetrain_strips": len({t["strip"] for t in tunetrain}),
            "tune_empty_tiles": sum(1 for t in tune if not t["ids"]),
            "tunetrain_empty_tiles": sum(1 for t in tunetrain if not t["ids"]),
        },
        "tune_ignore_building_ids": sorted(int(i) for i in shared),
        "tune_orientation_tiles": dict(Counter(str(orient[t["strip"]]) for t in tune)),
        "tunetrain_orientation_tiles": dict(Counter(str(orient[t["strip"]]) for t in tunetrain)),
        "tune": sorted(tune_keys),
        "tunetrain": sorted(tt_keys),
        "dropped": sorted(t["key"] for t in dropped),
    }
    with open(a.out, "w") as f:
        json.dump(record, f, indent=1)

    # COCO subsets of train.json.
    coco = json.load(open(os.path.join(a.coco_dir, "train.json")))
    for name, keys in (("tunetrain", tt_keys), ("tune", tune_keys)):
        images = [im for im in coco["images"] if im["tile"] in keys]
        ids = {im["id"] for im in images}
        anns = []
        for ann in coco["annotations"]:
            if ann["image_id"] not in ids:
                continue
            ann = dict(ann)
            if name == "tune" and ann.get("building_id") in shared:
                ann["iscrowd"] = 1
            anns.append(ann)
        assert len(images) == len(keys), (name, len(images), len(keys))
        info = dict(coco.get("info", {}))
        info["subset_of"] = "train.json"
        info["subset"] = name
        info["split"] = a.out
        out = os.path.join(a.coco_dir, "%s.json" % name)
        with open(out, "w") as f:
            json.dump({"info": info, "images": images, "annotations": anns,
                       "categories": coco["categories"]}, f)
        print("%-9s %4d tiles  %6d annotations  %3d iscrowd  -> %s"
              % (name, len(images), len(anns), sum(x["iscrowd"] for x in anns), out))

    v = record["verification"]
    print("tune band west edge %.0f-%.0f, ground %.0f-%.0f" % (lo_edge, hi_edge, g_lo, g_hi))
    print("pool %d -> tune %d, tunetrain %d, dropped %d" %
          (len(pool), len(tune), len(tunetrain), len(dropped)))
    print("instances tune %d, tunetrain %d; shared buildings %d" %
          (v["tune_instances"], v["tunetrain_instances"], len(shared)))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
