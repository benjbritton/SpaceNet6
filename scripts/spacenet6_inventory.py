#!/usr/bin/env python
"""Inventory of the SpaceNet 6 (Rotterdam) training and public-test data.

WHAT
----
For each image type: tile count, size, band count, data type, nodata value, CRS,
pixel size, and per-band value statistics; how much of each tile is nodata;
whether the same tiles exist in every image type; how tiles group into SAR
acquisition strips and their look direction; how many buildings each tile
carries; and how much the tiles overlap one another on the ground.

METHOD
------
Follows scripts/spacenet_stats.py. Every tile is read; pixels are subsampled on
a regular grid (default every 4th row and column). A pixel is nodata when every
band is 0, the value each file declares as NoData. Integer types are accumulated
in a 65536-bin histogram per band, so their percentiles are exact over the
sample. Float32 SAR values are kept as a sample and percentiled directly.

Overlap is computed from tile bounds: for each tile, the fraction of its area
that lies inside at least one other tile, approximated on a 10 m grid.

Read-only: nothing under data/ is written.
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd
import rasterio

TILE_RE = re.compile(r"(\d{14}_\d{14})_tile_(\d+)")
NBINS = 65536
PCTS = [0.5, 1, 2, 50, 98, 99, 99.5]


def parse_id(name):
    m = TILE_RE.search(name)
    return (m.group(1), int(m.group(2))) if m else None


def read_tile(args):
    path, stride = args
    with rasterio.open(path) as src:
        arr = src.read()[:, ::stride, ::stride]
        hdr = {
            "w": src.width, "h": src.height, "count": src.count,
            "dtype": src.dtypes[0], "nodata": src.nodata,
            "crs": src.crs.to_string() if src.crs else None,
            "res": (round(src.res[0], 4), round(src.res[1], 4)),
            "bounds": tuple(src.bounds),
        }
    valid = np.any(arr != 0, axis=0)
    out = {"hdr": hdr, "nodata_frac": float(1 - valid.mean()), "n_valid": int(valid.sum())}
    if arr.dtype.kind in "ui":
        out["hist"] = [np.bincount(arr[b][valid].ravel(), minlength=NBINS)[:NBINS]
                       for b in range(arr.shape[0])]
    else:
        v = arr[:, valid]
        out["nonfinite"] = int((~np.isfinite(v)).sum())
        out["negative"] = int((v < 0).sum())
        out["sample"] = v.astype(np.float32)
    return out


def hist_pcts(h, qs):
    tot = h.sum()
    if tot == 0:
        return {}
    cdf = np.cumsum(h)
    vals = np.nonzero(h)[0]
    d = {"p%g" % q: int(np.searchsorted(cdf, q / 100 * tot)) for q in qs}
    d.update(min=int(vals[0]), max=int(vals[-1]),
             mean=float((np.arange(NBINS) * h).sum() / tot), n=int(tot))
    return d


def modality(dirpath, stride, workers):
    files = sorted(f for f in os.listdir(dirpath) if f.endswith(".tif"))
    t0 = time.time()
    with Pool(workers) as pool:
        res = pool.map(read_tile, [(os.path.join(dirpath, f), stride) for f in files],
                       chunksize=8)
    hdrs = [r["hdr"] for r in res]
    summ = {
        "tiles": len(files),
        "sizes": dict(Counter("%dx%d" % (h["w"], h["h"]) for h in hdrs)),
        "bands": dict(Counter(str(h["count"]) for h in hdrs)),
        "dtypes": dict(Counter(h["dtype"] for h in hdrs)),
        "nodata_values": dict(Counter(str(h["nodata"]) for h in hdrs)),
        "crs": dict(Counter(str(h["crs"]) for h in hdrs)),
        "pixel_size_m": dict(Counter("%.4f" % h["res"][0] for h in hdrs)),
        "read_seconds": round(time.time() - t0, 1),
    }
    nd = np.array([r["nodata_frac"] for r in res])
    summ["nodata"] = {
        "mean_fraction": round(float(nd.mean()), 4),
        "tiles_fully_nodata": int((nd >= 0.9999).sum()),
        "tiles_over_50pct_nodata": int((nd > 0.5).sum()),
        "tiles_with_any_nodata": int((nd > 0).sum()),
    }
    bands = {}
    if "hist" in res[0]:
        nb = len(res[0]["hist"])
        for b in range(nb):
            h = sum(r["hist"][b] for r in res if b < len(r["hist"]))
            bands["band%d" % (b + 1)] = hist_pcts(h, PCTS)
    else:
        nb = res[0]["sample"].shape[0]
        for b in range(nb):
            v = np.concatenate([r["sample"][b] for r in res])
            v = v[np.isfinite(v)]
            q = np.percentile(v, PCTS) if v.size else []
            d = {"p%g" % p: round(float(x), 3) for p, x in zip(PCTS, q)}
            d.update(min=round(float(v.min()), 3), max=round(float(v.max()), 3),
                     mean=round(float(v.mean()), 3), std=round(float(v.std()), 3), n=int(v.size))
            bands["band%d" % (b + 1)] = d
        summ["nonfinite_values"] = int(sum(r["nonfinite"] for r in res))
        summ["negative_values"] = int(sum(r["negative"] for r in res))
    summ["band_stats_nonzero"] = bands
    ids = [parse_id(f) for f in files]
    return summ, ids, [h["bounds"] for h in hdrs], nd


def overlap_fraction(bounds, cell=10.0):
    """Per tile, fraction of its area covered by at least one other tile."""
    b = np.array(bounds)
    x0, y0 = b[:, 0].min(), b[:, 1].min()
    nx = int(np.ceil((b[:, 2].max() - x0) / cell)) + 1
    ny = int(np.ceil((b[:, 3].max() - y0) / cell)) + 1
    cover = np.zeros((ny, nx), np.int32)
    idx = []
    for l, bt, r, t in b:
        i0, i1 = int((l - x0) / cell), int((r - x0) / cell)
        j0, j1 = int((bt - y0) / cell), int((t - y0) / cell)
        cover[j0:j1, i0:i1] += 1
        idx.append((j0, j1, i0, i1))
    fr = np.array([(cover[j0:j1, i0:i1] > 1).mean() if (j1 > j0 and i1 > i0) else 0.0
                   for j0, j1, i0, i1 in idx])
    footprint_km2 = (cover > 0).sum() * cell * cell / 1e6
    return fr, footprint_km2, cover


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="data/spacenet6")
    p.add_argument("--out", default="outputs/spacenet6_inventory/inventory.json")
    p.add_argument("--pixel-stride", type=int, default=4)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()

    tr = os.path.join(a.root, "train", "AOI_11_Rotterdam")
    te = os.path.join(a.root, "test_public", "AOI_11_Rotterdam")
    result = {"_note": __doc__.split("METHOD")[0].strip(), "pixel_stride": a.pixel_stride,
              "modalities": {}}
    ids_by, bounds_by = {}, {}
    for name, d in [("train/" + m, os.path.join(tr, m)) for m in
                    ("SAR-Intensity", "PAN", "RGBNIR", "PS-RGB", "PS-RGBNIR")] + \
                   [("test_public/SAR-Intensity", os.path.join(te, "SAR-Intensity"))]:
        if not os.path.isdir(d):
            print("skip (missing):", d)
            continue
        print("===", name, flush=True)
        s, ids, bnds, nd = modality(d, a.pixel_stride, a.workers)
        result["modalities"][name] = s
        ids_by[name], bounds_by[name] = ids, bnds
        print("   %d tiles  %s  %s bands  %s  nodata mean %.3f  (%.0fs)" % (
            s["tiles"], list(s["sizes"]), list(s["bands"]), list(s["dtypes"]),
            s["nodata"]["mean_fraction"], s["read_seconds"]), flush=True)

    # Same tiles in every training image type?
    sar_ids = set(ids_by["train/SAR-Intensity"])
    lab_dir = os.path.join(tr, "geojson_buildings")
    lab_files = sorted(f for f in os.listdir(lab_dir) if f.endswith(".geojson"))
    lab_ids = {parse_id(f) for f in lab_files}
    result["tile_id_consistency"] = {
        name: {"tiles": len(ids), "same_set_as_train_SAR": set(ids) == sar_ids}
        for name, ids in ids_by.items() if name.startswith("train/")}
    result["tile_id_consistency"]["train/geojson_buildings"] = {
        "tiles": len(lab_ids), "same_set_as_train_SAR": lab_ids == sar_ids}
    tile_nums = [t for _, t in sar_ids]
    result["tile_id_consistency"]["tile_numbers_unique_within_train"] = len(set(tile_nums)) == len(tile_nums)
    test_nums = {t for _, t in ids_by.get("test_public/SAR-Intensity", [])}
    result["tile_id_consistency"]["tile_numbers_shared_train_test"] = len(set(tile_nums) & test_nums)

    # Strips and look direction
    orient = {}
    with open(os.path.join(tr, "SummaryData", "SAR_orientations.txt")) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                orient[parts[0]] = int(parts[1])
    strips = {}
    for split in ("train/SAR-Intensity", "test_public/SAR-Intensity"):
        c = Counter(s for s, _ in ids_by.get(split, []))
        strips[split] = {
            "strips": len(c),
            "tiles_per_strip": {"min": min(c.values()), "median": float(np.median(list(c.values()))),
                                "max": max(c.values())},
            "strips_missing_orientation": sorted(s for s in c if s not in orient),
            "tiles_by_orientation": dict(Counter(str(orient.get(s)) for s, _ in ids_by[split])),
            "strips_by_orientation": dict(Counter(str(orient.get(s)) for s in c)),
        }
    tr_strips = {s for s, _ in ids_by["train/SAR-Intensity"]}
    te_strips = {s for s, _ in ids_by.get("test_public/SAR-Intensity", [])}
    result["strips"] = strips
    result["strips"]["orientation_file_entries"] = len(orient)
    result["strips"]["orientation_values"] = dict(Counter(str(v) for v in orient.values()))
    result["strips"]["shared_train_test"] = len(tr_strips & te_strips)
    dates = Counter(s[:8] for s in tr_strips | te_strips)
    result["strips"]["acquisition_dates"] = dict(sorted(dates.items()))

    # Labels
    counts, props = [], Counter()
    for f in lab_files:
        with open(os.path.join(lab_dir, f)) as fh:
            feats = json.load(fh)["features"]
        counts.append(len(feats))
        for ft in feats:
            pr = ft.get("properties") or {}
            props["truncated=%s" % pr.get("truncated")] += 1
    c = np.array(counts)
    csv = pd.read_csv(os.path.join(tr, "SummaryData", "SN6_Train_AOI_11_Rotterdam_Buildings.csv"))
    empty_rows = csv["PolygonWKT_Pix"].astype(str).str.contains("EMPTY").sum()
    h = pd.to_numeric(csv["Mean_Building_Height"], errors="coerce")
    result["labels"] = {
        "geojson_files": len(lab_files),
        "buildings_total_geojson": int(c.sum()),
        "tiles_with_zero_buildings": int((c == 0).sum()),
        "buildings_per_tile": {"mean": round(float(c.mean()), 2), "median": float(np.median(c)),
                               "p95": float(np.percentile(c, 95)), "max": int(c.max())},
        "feature_flags": dict(props),
        "csv_rows": int(len(csv)), "csv_columns": list(csv.columns),
        "csv_image_ids": int(csv["ImageId"].nunique()),
        "csv_empty_polygon_rows": int(empty_rows),
        "csv_buildings": int(len(csv) - empty_rows),
        "mean_building_height_m": {k: round(float(v), 2) for k, v in
                                   h[h > 0].describe(percentiles=[.05, .5, .95]).items()
                                   if k != "count"} | {"n_positive": int((h > 0).sum()),
                                                       "n_zero_or_missing": int((~(h > 0)).sum())},
    }

    # Ground overlap
    fr_tr, km2_tr, cov_tr = overlap_fraction(bounds_by["train/SAR-Intensity"])
    ov = {"train": {"footprint_km2": round(km2_tr, 2),
                    "tiles_overlapping_another": int((fr_tr > 0).sum()),
                    "mean_overlapped_fraction": round(float(fr_tr.mean()), 3),
                    "tiles_over_50pct_overlapped": int((fr_tr > 0.5).sum())}}
    if "test_public/SAR-Intensity" in bounds_by:
        allb = bounds_by["train/SAR-Intensity"] + bounds_by["test_public/SAR-Intensity"]
        b = np.array(allb)
        ntr = len(bounds_by["train/SAR-Intensity"])
        bt = b[:ntr]
        hits = 0
        for l, bo, r, t in b[ntr:]:
            if np.any((bt[:, 0] < r) & (bt[:, 2] > l) & (bt[:, 1] < t) & (bt[:, 3] > bo)):
                hits += 1
        ov["test_tiles_overlapping_any_train_tile"] = hits
        tb = np.array(bounds_by["test_public/SAR-Intensity"])
        ov["extent_x_m"] = {"train": [round(float(bt[:, 0].min())), round(float(bt[:, 2].max()))],
                            "test": [round(float(tb[:, 0].min())), round(float(tb[:, 2].max()))]}
        ov["extent_y_m"] = {"train": [round(float(bt[:, 1].min())), round(float(bt[:, 3].max()))],
                            "test": [round(float(tb[:, 1].min())), round(float(tb[:, 3].max()))]}
    result["ground_overlap"] = ov

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
