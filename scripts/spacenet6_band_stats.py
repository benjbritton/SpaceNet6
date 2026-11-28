#!/usr/bin/env python
"""Per-band normalization statistics for SpaceNet 6, training tiles only.

    bash scripts/run.sh python scripts/spacenet6_band_stats.py

WHAT IS COUNTED
---------------
The 2349 training tiles of configs/spacenet6_split.json, every pixel, both
sensors. Validation tiles are excluded so normalization carries no information
from them. A pixel is valid when ANY of its bands is non-zero: 0 is the declared
nodata of both products, and roughly a third of every tile is SAR strip edge.
Valid pixels whose individual band reads exactly 0 are counted and reported, not
dropped, so a band's statistics are over the same pixels as its siblings'.

Rotation is irrelevant here: a 180-degree turn permutes pixels, and these are
per-band totals.

WHAT IS RECORDED
----------------
PS-RGBNIR (uint16, 11-bit): exact mean and std from float64 sums, and
percentiles from an exact 65536-bin histogram.

SAR-Intensity (float32): mean and std of the raw values AND of 10*log10 of
them; percentiles from a 0.01 dB histogram, converted back for the raw ones.
The dB form was added on the expectation of linear, heavy-tailed intensity.
Measured, the raw values are not heavy-tailed -- means 27-37, std 7-8, nothing
at or below 0 -- which looks like a product already on a log scale, in which
case a second log is not wanted. Both are recorded; the choice is the mapper's.
Valid pixels at or below 0 have no dB value and are counted separately.

BAND ORDER IS MEASURED, NOT ASSUMED
-----------------------------------
The PS-RGBNIR files carry no band descriptions. SpaceNet 6 also ships PS-RGB
for the same tiles, so each PS-RGB band is correlated with each PS-RGBNIR band
over the valid pixels of a sample of training tiles, and the order is written
from the best match. PS-RGB's own colour interpretation is printed alongside,
since the inference rests on it.

OUTPUT
------
configs/spacenet6_band_stats.json   versioned, like spacenet2_stretch.json
"""
import json, os, random, re, sys
from multiprocessing import Pool
import numpy as np
import rasterio

ROOT = "data/spacenet6/train/AOI_11_Rotterdam"
SPLIT = "configs/spacenet6_split.json"
OUT = "configs/spacenet6_band_stats.json"
KEY = re.compile(r"(\d{14}_\d{14}_tile_\d+)")
DB_LO, DB_HI, DB_STEP = -80.0, 60.0, 0.01
NDB = int(round((DB_HI - DB_LO) / DB_STEP))
PCTS = [0.1, 0.5, 1, 2, 5, 50, 95, 98, 99, 99.5, 99.9]
# The SAR files carry no band descriptions. HH, HV, VH, VV is the order the
# SpaceNet 6 documentation gives; scripts/spacenet6_sar_bands.py found the
# channels pairing as b1/b4 and b2/b3, consistent with it, but absolute levels
# that contradict calibrated backscatter (the b2/b3 pair is brightest even on
# water). Bands are therefore named b1-b4 and the polarizations kept as nominal.
SAR_LABELS = ["b1", "b2", "b3", "b4"]
SAR_NOMINAL = ["HH", "HV", "VH", "VV"]
SAR_STATUS = ("nominal, unconfirmed: pairing b1/b4 and b2/b3 is consistent with "
              "it, absolute levels are not comparable across bands")


def index(d):
    return {KEY.search(f).group(1): os.path.join(ROOT, d, f)
            for f in os.listdir(os.path.join(ROOT, d)) if KEY.search(f)}


OPT, SAR, RGB = index("PS-RGBNIR"), index("SAR-Intensity"), index("PS-RGB")


def tile_stats(key):
    with rasterio.open(OPT[key]) as s:
        o = s.read()
    with rasterio.open(SAR[key]) as s:
        r = s.read().astype(np.float64)
    ov, rv = (o != 0).any(0), (r != 0).any(0)
    res = {"n_pix": ov.size, "opt_valid": int(ov.sum()), "sar_valid": int(rv.sum()),
           "both_valid": int((ov & rv).sum()), "mask_disagree": int((ov ^ rv).sum())}
    res["opt_hist"] = np.stack([np.bincount(o[b][ov], minlength=65536)
                                for b in range(o.shape[0])])
    res["opt_zero_in_valid"] = [int((o[b][ov] == 0).sum()) for b in range(o.shape[0])]
    sums, sq, dsum, dsq, dn, zeros, hists = [], [], [], [], [], [], []
    for b in range(r.shape[0]):
        v = r[b][rv]
        sums.append(v.sum()); sq.append((v * v).sum())
        pos = v[v > 0]
        zeros.append(int((v == 0).sum()) + int((v < 0).sum()))
        db = 10 * np.log10(pos)
        dsum.append(db.sum()); dsq.append((db * db).sum()); dn.append(db.size)
        idx = np.clip(((db - DB_LO) / DB_STEP).astype(np.int64), 0, NDB - 1)
        hists.append(np.bincount(idx, minlength=NDB))
    res.update(sar_sum=sums, sar_sq=sq, sar_dbsum=dsum, sar_dbsq=dsq, sar_dbn=dn,
               sar_nonpos_in_valid=zeros, sar_dbhist=np.stack(hists),
               sar_db_out_of_range=int(sum(((10 * np.log10(r[b][rv][r[b][rv] > 0]) < DB_LO) |
                                            (10 * np.log10(r[b][rv][r[b][rv] > 0]) >= DB_HI)).sum()
                                           for b in range(r.shape[0]))))
    return res


def pct_from_hist(h, edges_fn):
    c = np.cumsum(h); n = c[-1]
    return {str(p): float(edges_fn(int(np.searchsorted(c, p / 100.0 * n)))) for p in PCTS}


def band_order(keys):
    """Match PS-RGB bands to PS-RGBNIR bands 1-3 on CHROMATICITY.

    Raw band values are dominated by shared brightness -- every visible band
    correlates 0.85-0.92 with every other -- so a per-band best match cannot
    separate them (measured on the first run of this script). Dividing each
    band by the pixel's visible sum removes brightness and leaves colour, and
    the assignment is the one of the 3! permutations with the highest total
    chromaticity correlation. NIR is band 4 by elimination, and is reported as
    such rather than measured.
    """
    import itertools
    a_all, b_all = [], []
    for k in keys:
        with rasterio.open(RGB[k]) as s:
            a = s.read().astype(np.float64); ci = [c.name for c in s.colorinterp]
        with rasterio.open(OPT[k]) as s:
            b = s.read().astype(np.float64)[:3]
        v = (b != 0).all(0) & (a != 0).all(0)
        a_all.append(a[:, v][:, ::7]); b_all.append(b[:, v][:, ::7])
    A, B = np.concatenate(a_all, 1), np.concatenate(b_all, 1)
    A, B = A / A.sum(0), B / B.sum(0)
    corr = np.array([[np.corrcoef(A[i], B[j])[0, 1] for j in range(3)]
                     for i in range(3)])
    scored = sorted(((sum(corr[i, p[i]] for i in range(3)), p)
                     for p in itertools.permutations(range(3))), reverse=True)
    return ci, corr, scored


def main():
    split = json.load(open(SPLIT))
    keys = sorted(split["train"])
    assert len(keys) == 2349, len(keys)

    with rasterio.open(OPT[keys[0]]) as s:
        o_meta = (s.count, s.dtypes[0], s.nodata, s.descriptions)
    with rasterio.open(SAR[keys[0]]) as s:
        r_meta = (s.count, s.dtypes[0], s.nodata, s.descriptions)
    print("PS-RGBNIR:", o_meta, "\nSAR      :", r_meta)

    tot = None
    with Pool(32) as pool:
        for i, res in enumerate(pool.imap_unordered(tile_stats, keys, chunksize=4), 1):
            if tot is None:
                tot = {k: (np.array(v, dtype=np.float64) if not isinstance(v, np.ndarray)
                           else v.astype(np.float64)) for k, v in res.items()}
            else:
                for k, v in res.items():
                    tot[k] += np.asarray(v, dtype=np.float64)
            if i % 500 == 0:
                print("  %d / %d tiles" % (i, len(keys)), flush=True)

    ci, corr, scored = band_order(random.Random(6).sample(keys, 40))
    print("\nPS-RGB colorinterp:", ci)
    print("chromaticity corr  rows = PS-RGB bands 1-3, cols = PS-RGBNIR bands 1-3")
    for i, row in enumerate(corr):
        print("  PS-RGB b%d (%s): %s" % (i + 1, ci[i], "  ".join("%.3f" % x for x in row)))
    print("permutations, total chromaticity correlation:")
    for s_, p in scored:
        print("  %.3f  %s" % (s_, {ci[i]: "b%d" % (p[i] + 1) for i in range(3)}))
    best = scored[0][1]
    order = [None] * 4
    for i in range(3):
        order[best[i]] = ci[i]
    order[3] = "nir (by elimination)"
    print("PS-RGBNIR band order on disk, as measured:", order,
          "| margin over runner-up %.3f" % (scored[0][0] - scored[1][0]))

    out = {
        "_note": ("Training tiles only (configs/spacenet6_split.json, n_train), "
                  "pixels valid when any band != 0. Band order of PS-RGBNIR "
                  "measured by correlation with PS-RGB; see band_order_check."),
        "split_file": SPLIT,
        "n_tiles": len(keys),
        "pixels_total": int(tot["n_pix"]),
        "optical_valid_pixels": int(tot["opt_valid"]),
        "sar_valid_pixels": int(tot["sar_valid"]),
        "valid_mask_disagreement_pixels": int(tot["mask_disagree"]),
        "band_order_check": {"method": "chromaticity correlation with PS-RGB, "
                                       "best of 6 permutations, 40 sampled tiles",
                             "ps_rgb_colorinterp": ci,
                             "chroma_corr_ps_rgb_rows_vs_ps_rgbnir_cols": corr.round(4).tolist(),
                             "permutation_scores": [[round(s_, 4), list(p)] for s_, p in scored],
                             "ps_rgbnir_order": order},
        "ps_rgbnir": {"dtype": o_meta[1], "bands": []},
        "sar_intensity": {"dtype": r_meta[1], "descriptions": list(r_meta[3]),
                          "band_labels": SAR_LABELS,
                          "nominal_polarization": SAR_NOMINAL,
                          "polarization_status": SAR_STATUS,
                          "normalize_space": "raw",
                          "db_histogram_step": DB_STEP,
                          "db_out_of_range_pixels": int(tot["sar_db_out_of_range"]),
                          "bands": []},
    }
    print("\nPS-RGBNIR (raw DN)")
    for b in range(4):
        h = tot["opt_hist"][b]; n = h.sum(); x = np.arange(65536)
        mean = (h * x).sum() / n; std = np.sqrt((h * (x - mean) ** 2).sum() / n)
        p = pct_from_hist(h, lambda i: i)
        out["ps_rgbnir"]["bands"].append({
            "band": b + 1, "name": order[b], "count": int(n), "mean": float(mean),
            "std": float(std), "max": int(np.nonzero(h)[0].max()),
            "zero_in_valid": int(tot["opt_zero_in_valid"][b]), "percentiles": p})
        print("  b%d %-6s mean %8.2f  std %8.2f  p1 %5.0f  p99 %5.0f  max %d  zeros %d"
              % (b + 1, order[b], mean, std, p["1"], p["99"],
                 np.nonzero(h)[0].max(), tot["opt_zero_in_valid"][b]))
    print("\nSAR-Intensity")
    for b in range(4):
        n = tot["sar_valid"]; m = tot["sar_sum"][b] / n
        sd = np.sqrt(tot["sar_sq"][b] / n - m * m)
        dn = tot["sar_dbn"][b]; dm = tot["sar_dbsum"][b] / dn
        dsd = np.sqrt(tot["sar_dbsq"][b] / dn - dm * dm)
        p = pct_from_hist(tot["sar_dbhist"][b], lambda i: DB_LO + (i + 0.5) * DB_STEP)
        out["sar_intensity"]["bands"].append({
            "band": b + 1,
            "description": r_meta[3][b] if r_meta[3] else None,
            # log10 is monotonic, so raw percentiles follow exactly from the dB
            # histogram (to its 0.01 dB bin width).
            "raw": {"count": int(n), "mean": float(m), "std": float(sd),
                    "percentiles": {k: 10 ** (v / 10.0) for k, v in p.items()}},
            "db": {"count": int(dn), "mean": float(dm), "std": float(dsd),
                   "percentiles": p},
            "nonpositive_in_valid": int(tot["sar_nonpos_in_valid"][b])})
        print("  b%d raw mean %8.3f std %7.3f p1 %6.2f p99 %6.2f | dB mean %6.2f std %5.2f"
              " | nonpositive %d"
              % (b + 1, m, sd, 10 ** (p["1"] / 10), 10 ** (p["99"] / 10), dm, dsd,
                 tot["sar_nonpos_in_valid"][b]))
    print("\nvalid pixels: optical %d, SAR %d, of %d; masks disagree on %d"
          % (tot["opt_valid"], tot["sar_valid"], tot["n_pix"], tot["mask_disagree"]))

    if os.path.exists(OUT):
        sys.exit("%s exists; not overwriting" % OUT)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
