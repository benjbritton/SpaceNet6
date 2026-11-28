#!/usr/bin/env python
"""Which SAR-Intensity band is which polarization? Measured, not assumed.

    bash scripts/run.sh python scripts/spacenet6_sar_bands.py

The SAR-Intensity files carry no band descriptions. The usual quad-pol order is
HH, HV, VH, VV, but bands 2 and 3 are the BRIGHTER pair in the training-set
statistics, while cross-polarized returns are normally the weaker ones. Two
physical tests, on a fixed sample of training tiles:

1. RECIPROCITY. For a monostatic radar HV and VH are the same measurement up to
   noise, so the cross-pol pair should be far more alike than any other pair:
   highest correlation, smallest spread of the per-pixel difference.

2. SURFACE TYPE, using the optical twin (band order measured: B, G, R, NIR) and
   the building footprints:
     water       NDVI < 0 and NIR in the bottom decile -- smooth surfaces send
                 energy away; cross-pol falls to the noise floor, below co-pol
     vegetation  NDVI > 0.5 off buildings -- volume scattering, where cross-pol
                 is relatively strongest
     buildings   inside footprints -- double bounce, co-pol strongest
   Reported per band as the mean raw value, and as mean minus the four-band
   mean, so the ordering within each surface is visible.

No file is written; the output is the console.
"""
import json, os, random, re
import numpy as np
import rasterio
from rasterio.features import rasterize

ROOT = "data/spacenet6/train/AOI_11_Rotterdam"
KEY = re.compile(r"(\d{14}_\d{14}_tile_\d+)")


def index(d):
    return {KEY.search(f).group(1): os.path.join(ROOT, d, f)
            for f in os.listdir(os.path.join(ROOT, d)) if KEY.search(f)}


OPT, SAR, LAB = index("PS-RGBNIR"), index("SAR-Intensity"), index("geojson_buildings")
keys = random.Random(7).sample(sorted(json.load(open("configs/spacenet6_split.json"))["train"]), 60)

pix = {"all": [], "water": [], "vegetation": [], "buildings": []}
for k in keys:
    with rasterio.open(SAR[k]) as s:
        r = s.read().astype(np.float64)
        tr, shp = s.transform, (s.height, s.width)
    with rasterio.open(OPT[k]) as s:
        o = s.read().astype(np.float64)
    gj = json.load(open(LAB[k]))
    geoms = [f["geometry"] for f in gj["features"] if f.get("geometry")]
    bld = (rasterize([(g, 1) for g in geoms], out_shape=shp, transform=tr, dtype="uint8")
           .astype(bool) if geoms else np.zeros(shp, bool))
    valid = (r != 0).any(0) & (o != 0).any(0)
    red, nir = o[2], o[3]
    ndvi = (nir - red) / (nir + red + 1e-6)
    nir_lo = np.percentile(nir[valid], 10) if valid.any() else 0
    masks = {"all": valid,
             "water": valid & (ndvi < 0) & (nir <= nir_lo) & ~bld,
             "vegetation": valid & (ndvi > 0.5) & ~bld,
             "buildings": valid & bld}
    for name, m in masks.items():
        pix[name].append(r[:, m][:, ::5])

print("sample: 60 training tiles\n")
A = np.concatenate(pix["all"], 1)
print("1. RECIPROCITY -- pairwise over all valid pixels")
print("   pair   corr    mean diff   std of diff")
pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
rows = []
for i, j in pairs:
    c = np.corrcoef(A[i], A[j])[0, 1]
    d = A[i] - A[j]
    rows.append((c, i, j))
    print("   b%d-b%d  %.4f  %9.3f  %11.3f" % (i + 1, j + 1, c, d.mean(), d.std()))
best = max(rows)
print("   most alike: b%d-b%d (corr %.4f; next %.4f)"
      % (best[1] + 1, best[2] + 1, best[0], sorted(rows)[-2][0]))

print("\n2. SURFACE TYPE -- mean raw value per band (minus the 4-band mean)")
for name in ("water", "vegetation", "buildings", "all"):
    P = np.concatenate(pix[name], 1)
    if P.shape[1] == 0:
        print("   %-10s no pixels" % name); continue
    m = P.mean(1)
    print("   %-10s n=%9d  " % (name, P.shape[1])
          + "  ".join("b%d %6.2f (%+5.2f)" % (b + 1, m[b], m[b] - m.mean()) for b in range(4)))
