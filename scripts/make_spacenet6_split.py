#!/usr/bin/env python
"""Build the SpaceNet 6 train/val split: the baseline's east band, buffered.

THE REFERENCE
-------------
CosmiQ_SN6_Baseline/baseline.py divides eastings 591550-596250 into five equal
bands, assigns each tile by the easting of its WEST edge, and holds out the
easternmost band (west edge >= 595310) as validation. Its own comment concedes
"these groups slightly overlap each other".

WHY IT IS BUFFERED HERE
-----------------------
SN6 tiles overlap heavily: every spot on the ground is imaged by ~17 tiles from
different SAR strips, and each tile is 450 m wide. Assigning by west edge lets a
training tile that starts just west of 595310 reach 448 m into the validation
band. Measured against the global Building_ID in the labels, 1720 of the 5066
unique validation buildings (34%) are also in training tiles.

This split keeps the baseline's validation set unchanged, so results stay
comparable with it, and drops every training tile whose ground crosses the
boundary (west edge < 595310 < east edge). Shared buildings fall to the handful
that straddle the line itself.

The east band is not a random sample of Rotterdam: it has 16% building-free
tiles against 7% overall. `val_empty_tiles` lists them so false positives on
empty ground can be scored separately from F1 on tiles with buildings.

WHY THE SPLIT IS WRITTEN TO A FILE RATHER THAN REGENERATED
----------------------------------------------------------
As for configs/spacenet2_split.json: the membership lists are the authority.
Nothing here is random, but the boundary constants and the buffer rule are
choices, and a later edit to either must not silently move the val set.

ORIENTATION
-----------
SAR_orientations.txt marks each strip 0 (imaged from the north) or 1 (from the
south). The baseline rotates orientation-1 tiles 180 degrees before training and
inference, and rotates predictions back before vectorising. `strip_orientation`
records the flag per strip so training and evaluation read it from one place.

OUTPUT
------
configs/spacenet6_split.json   membership record (the authority)

Read-only with respect to data/.
"""
import argparse
import json
import os
import re
from collections import Counter

import rasterio

RE = re.compile(r"(\d{14}_\d{14})_tile_(\d+)")
LEDGE, REDGE, NGROUPS = 591550, 596250, 5     # CosmiQ_SN6_Baseline/baseline.py
TILE_M = 450.0


def load_tiles(root):
    tr = os.path.join(root, "train", "AOI_11_Rotterdam")
    orient = {}
    with open(os.path.join(tr, "SummaryData", "SAR_orientations.txt")) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                orient[parts[0]] = int(parts[1])
    tiles = []
    for name in sorted(os.listdir(os.path.join(tr, "SAR-Intensity"))):
        if not name.endswith(".tif"):
            continue
        strip, num = RE.search(name).groups()
        key = "%s_tile_%s" % (strip, num)
        with rasterio.open(os.path.join(tr, "SAR-Intensity", name)) as src:
            x0 = src.transform.c
        g = os.path.join(tr, "geojson_buildings",
                         "SN6_Train_AOI_11_Rotterdam_Buildings_%s.geojson" % key)
        with open(g) as fh:
            ids = {ft["properties"]["Building_ID"] for ft in json.load(fh)["features"]}
        tiles.append({"key": key, "strip": strip, "x0": x0, "ids": ids})
    return tiles, orient


def shared_ids(train, val):
    tr = set().union(*(t["ids"] for t in train)) if train else set()
    va = set().union(*(t["ids"] for t in val)) if val else set()
    return tr & va, va


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="data/spacenet6")
    p.add_argument("--out", default="configs/spacenet6_split.json")
    p.add_argument("--extra-buffer-m", type=float, default=0.0,
                   help="also drop training tiles whose east edge lies within "
                        "this many metres west of the boundary")
    a = p.parse_args()

    boundary = LEDGE + (REDGE - LEDGE) * (NGROUPS - 1) / NGROUPS   # 595310
    tiles, orient = load_tiles(a.root)

    val = [t for t in tiles if t["x0"] >= boundary]
    cut = boundary - a.extra_buffer_m

    def split_at(c):
        tr = [t for t in tiles if t["x0"] < boundary and t["x0"] + TILE_M <= c]
        dr = [t for t in tiles if t["x0"] < boundary and t["x0"] + TILE_M > c]
        return tr, dr

    train, dropped = split_at(cut)
    shared, val_ids = shared_ids(train, val)
    base_shared, _ = shared_ids([t for t in tiles if t["x0"] < boundary], val)

    # Measured, not assumed: what an extra buffer would buy.
    sweep = {}
    for m in (0, 25, 50, 100, 200):
        tr_m, dr_m = split_at(boundary - m)
        sh_m, _ = shared_ids(tr_m, val)
        sweep[str(m)] = {"train_tiles": len(tr_m), "dropped_tiles": len(dr_m),
                         "shared_val_buildings": len(sh_m)}

    record = {
        "_note": ("SpaceNet 6 location split. Val = CosmiQ baseline's east band "
                  "(tile west edge >= %.0f m E, UTM 31N), unchanged. Train = "
                  "tiles lying wholly west of %.0f m E; tiles crossing it are "
                  "dropped so no training tile reaches into the val band. See "
                  "scripts/make_spacenet6_split.py." % (boundary, cut)),
        "reference": "CosmiQ_SN6_Baseline/baseline.py: ledge 591550, redge 596250, numgroups 5",
        "boundary_easting_m": boundary,
        "extra_buffer_m": a.extra_buffer_m,
        "crs": "EPSG:32631",
        "tile_key_format": "<strip>_tile_<n>, e.g. 20190804111224_20190804111453_tile_8679",
        "n_tiles": len(tiles), "n_train": len(train), "n_val": len(val),
        "n_dropped": len(dropped),
        "verification": {
            "val_unique_buildings": len(val_ids),
            "shared_buildings_this_split": len(shared),
            "shared_buildings_baseline_unbuffered": len(base_shared),
            "extra_buffer_sweep_m": sweep,
        },
        "val_ignore_building_ids": sorted(int(i) for i in shared),
        "val_empty_tiles": sorted(t["key"] for t in val if not t["ids"]),
        "val_orientation_tiles": dict(Counter(str(orient[t["strip"]]) for t in val)),
        "train_orientation_tiles": dict(Counter(str(orient[t["strip"]]) for t in train)),
        "strip_orientation": dict(sorted(orient.items())),
        "train": sorted(t["key"] for t in train),
        "val": sorted(t["key"] for t in val),
        "dropped": sorted(t["key"] for t in dropped),
    }

    assert not set(record["train"]) & set(record["val"])
    assert len(train) + len(val) + len(dropped) == len(tiles)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(record, f, indent=1)
    print("boundary %.0f  cut %.0f" % (boundary, cut))
    print("train %d  val %d  dropped %d" % (len(train), len(val), len(dropped)))
    print("val buildings %d  shared %d (baseline unbuffered %d)" %
          (len(val_ids), len(shared), len(base_shared)))
    print("val empty tiles %d" % len(record["val_empty_tiles"]))
    print("extra-buffer sweep (m: train / dropped / shared):")
    for m, s in sweep.items():
        print("  %4s: %d / %d / %d" % (m, s["train_tiles"], s["dropped_tiles"],
                                       s["shared_val_buildings"]))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
