"""Write the Mask2Former Swin-T COCO-instance checkpoint with an N-channel stem.

    IMAGE=m2/detectron2-m2f:cu124-torch251 bash scripts/run.sh \
        python scripts/make_m2f_stem_weights.py --sensor optical

Downloads model_final_86143f.pkl into the iopath cache (.cache/ on the host),
checks it against the md5 prefix in its filename, replaces only
backbone.patch_embed.proj.weight via detlab.models.swin_nch.expand_stem, and
writes .cache/weights/m2f_swinT_coco_<sensor><n>[_q<queries>].pkl with a JSON
sidecar holding both hashes, the channel mapping and the query count. With
--queries above 100, the two learned-query tensors are resized by
expand_queries. Every other key is copied as is.
"""
import argparse, hashlib, json, os, pickle, sys

import numpy as np

sys.path.insert(0, "src")
from detectron2.utils.file_io import PathManager
from detlab.models import swin_nch as M

OUT_DIR = ".cache/weights"


def digest(path, algo="sha256"):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


sha256 = digest

OPTICAL_MAP = {"disk_channels": ["B", "G", "R", "NIR"],
               "from_rgb_filter": list(M.OPTICAL_FROM_RGB) + ["mean"]}
SAR_MAP = {"disk_channels": ["b1 (HH, documented)", "b2 (HV)", "b3 (VH)", "b4 (VV)"],
           "from_rgb_filter": list(M.SAR_FROM_RGB),
           "convention": "SpaceNet 6 baseline display: R = HH, G = VV, B = HV + VH"}


def mapping(sensor):
    if sensor == "optical":
        return OPTICAL_MAP
    if sensor == "sar":
        return SAR_MAP
    return {"channels_0_3": OPTICAL_MAP, "channels_4_7": SAR_MAP,
            "scale": M.BOTH_STEM_SCALE}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sensor", default="optical", choices=sorted(M.IN_CHANS))
    p.add_argument("--queries", type=int, default=100,
                   help="object queries; >100 repeats the 100 pretrained ones "
                        "(expand_queries). SN6 tiles reach 447 buildings.")
    a = p.parse_args()

    src = PathManager.get_local_path(M.SWIN_T_COCO_INSTANCE_URL)
    # The filename tag is an md5 prefix, as for detectron2's own model zoo
    # (model_final_f10217.pkl: md5 f10217d0...). sha256 is recorded as well.
    src_hash, src_md5 = sha256(src), digest(src, "md5")
    tag = M.SWIN_T_COCO_INSTANCE_URL.rsplit("_", 1)[1].split(".")[0]
    if not src_md5.startswith(tag):
        sys.exit("downloaded checkpoint md5 %s does not start with %s" % (src_md5, tag))

    with open(src, "rb") as f:
        ckpt = pickle.load(f, encoding="latin1")
    model = ckpt["model"]
    w3 = np.asarray(model[M.STEM_KEY])
    wn = M.expand_stem(w3, a.sensor)
    model[M.STEM_KEY] = wn

    qkeys = [k for k in model if k.endswith(M.QUERY_KEY_SUFFIXES)]
    if len(qkeys) != 2:
        sys.exit("expected 2 query tensors, found %s" % qkeys)
    q0 = np.asarray(model[qkeys[0]]).shape[0]
    if a.queries != q0:
        for k in qkeys:
            model[k] = M.expand_queries(model[k], a.queries)

    n = wn.shape[1]
    os.makedirs(OUT_DIR, exist_ok=True)
    qtag = "" if a.queries == q0 else "_q%d" % a.queries
    dst = os.path.join(OUT_DIR, "m2f_swinT_coco_%s%d%s.pkl" % (a.sensor, n, qtag))
    with open(dst, "wb") as f:
        pickle.dump(ckpt, f)
    side = {
        "source_url": M.SWIN_T_COCO_INSTANCE_URL,
        "source_md5": src_md5,
        "source_sha256": src_hash,
        "sensor": a.sensor,
        "in_chans": n,
        "stem_key": M.STEM_KEY,
        "mapping": mapping(a.sensor),
        "num_queries": a.queries,
        "queries_init": ("pretrained" if a.queries == q0 else
                         "the %d pretrained queries repeated in order" % q0),
        "query_keys": qkeys,
        "weights": os.path.basename(dst),
        "weights_sha256": sha256(dst),
    }
    with open(dst[:-4] + ".json", "w") as f:
        json.dump(side, f, indent=2)
    print("checkpoint keys:", sorted(k for k in ckpt if k != "model"), "| tensors:", len(model))
    print("source md5 %s (matches filename tag %s), sha256 %s" % (src_md5, tag, src_hash))
    print("stem %s -> %s, dtype %s" % (w3.shape, wn.shape, wn.dtype))
    print("queries %d -> %d (%s)" % (q0, a.queries, side["queries_init"]))
    print("wrote", os.path.abspath(dst), "and", os.path.abspath(dst[:-4] + ".json"))
    print("weights sha256", side["weights_sha256"])


if __name__ == "__main__":
    main()
