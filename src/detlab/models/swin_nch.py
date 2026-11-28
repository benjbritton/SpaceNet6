"""Mask2Former Swin backbone with an N-channel patch embedding.

Needs the Mask2Former image (m2/detectron2-m2f:cu124-torch251): it imports
mask2former, so detlab does not import this module on its own.

Mask2Former's D2SwinTransformer hard-codes in_chans = 3. D2SwinTransformerNch
builds the same network and swaps the patch-embedding conv for one with
cfg.MODEL.SWIN.IN_CHANS inputs. Nothing else in Swin depends on the input
channel count.

The pretrained 3-channel filters become N-channel filters offline, in
scripts/make_m2f_stem_weights.py, through expand_stem() below, so the weights
file a run loads is a fixed, hashed artifact rather than a conversion redone at
every load.
"""
import os

import numpy as np
import torch.nn as nn
from detectron2.modeling import BACKBONE_REGISTRY
from mask2former.modeling.backbone.swin import D2SwinTransformer

from .m2f_compat import use_eager_mask_losses

# Importing this module is how an SN6 run gets Mask2Former, so the loss
# workaround applies to every run that builds this backbone.
use_eager_mask_losses()

STEM_KEY = "backbone.patch_embed.proj.weight"

# Pretrained Mask2Former filters take R, G, B. PS-RGBNIR is B, G, R, NIR on
# disk (measured by chromaticity correlation with PS-RGB; see
# configs/spacenet6_band_stats.json), so disk channel i takes pretrained
# filter OPTICAL_FROM_RGB[i], and NIR takes the mean of the three.
OPTICAL_FROM_RGB = (2, 1, 0)

# SAR-Intensity b1-b4, documented as HH, HV, VH, VV (IQT's SpaceNet 6 expanded
# release; unconfirmed on disk: within every strip b1-b4 is the most correlated
# pair, outputs/probe/sar_bands_by_strip.log). Mapping is the SpaceNet 6
# baseline's display convention, R = HH, G = VV, B = HV and VH: b1 takes the R
# filter, b4 the G filter, and b2 and b3 each take half of the B filter, so
# their sum stands in for one blue channel. Decided 2026-11-26.
SAR_FROM_RGB = ("R", "B/2", "B/2", "G")

# Arm 4, early fusion: channels 0-3 the optical stem, 4-7 the SAR stem, both
# multiplied by BOTH_STEM_SCALE so the first layer's output starts at the size
# of a 4-channel run's. The two halves' outputs are nearly uncorrelated on real
# tiles (r 0.07), so they add in quadrature: RMS 0.176 optical, 0.220 SAR,
# 0.208 for both at 1/sqrt(2), 0.147 at 0.5 (outputs/probe/both_stem_check.log).
# Decided 2026-11-26.
BOTH_STEM_SCALE = 2 ** -0.5

M2F_ROOT = os.environ.get("MASK2FORMER_ROOT", "/opt/Mask2Former")
SWIN_T_COCO_INSTANCE_YAML = os.path.join(
    M2F_ROOT, "configs/coco/instance-segmentation/swin/maskformer2_swin_tiny_bs16_50ep.yaml")
SWIN_T_COCO_INSTANCE_URL = (
    "https://dl.fbaipublicfiles.com/maskformer/mask2former/coco/instance/"
    "maskformer2_swin_tiny_bs16_50ep/model_final_86143f.pkl")

IN_CHANS = {"optical": 4, "sar": 4, "both": 8}

# The checkpoint's learned queries: content (static_query, renamed to
# query_feat when Mask2Former loads it) and positional (query_embed), 100 each.
# The rename happens after the checkpointer's shape check, so a different query
# count raises at load instead of being skipped; the file is resized instead.
QUERY_KEY_SUFFIXES = ("predictor.static_query.weight", "predictor.query_feat.weight",
                      "predictor.query_embed.weight")


def expand_queries(w, n):
    """(q, d) learned queries -> (n, d), repeating the q pretrained ones in order.

    Copies start identical, and Hungarian matching assigns them different
    targets from the first step, which is what separates them.
    """
    w = np.asarray(w)
    if n < w.shape[0]:
        raise ValueError("fewer queries (%d) than the checkpoint has (%d)" % (n, w.shape[0]))
    reps = -(-n // w.shape[0])
    return np.concatenate([w] * reps, axis=0)[:n].copy()


def add_swin_nch_config(cfg):
    cfg.MODEL.SWIN.IN_CHANS = 3


@BACKBONE_REGISTRY.register()
class D2SwinTransformerNch(D2SwinTransformer):
    def __init__(self, cfg, input_shape):
        super().__init__(cfg, input_shape)
        n = cfg.MODEL.SWIN.IN_CHANS
        if n != 3:
            old = self.patch_embed.proj
            self.patch_embed.proj = nn.Conv2d(
                n, old.out_channels, kernel_size=old.kernel_size, stride=old.stride)
            self.patch_embed.in_chans = n


def expand_stem(w, sensor):
    """(out, 3, k, k) RGB filters -> (out, n, k, k) filters for `sensor`.

    optical: B, G, R from the RGB filters, NIR from their mean.
    sar: b1 = R, b2 = b3 = B / 2, b4 = G (SAR_FROM_RGB).
    both: BOTH_STEM_SCALE * (optical stem, then SAR stem), 8 channels.
    """
    if sensor not in IN_CHANS:
        raise NotImplementedError(
            "stem initialisation for %r is not defined; only %s"
            % (sensor, ", ".join(IN_CHANS)))
    w = np.asarray(w)
    if w.ndim != 4 or w.shape[1] != 3:
        raise ValueError("expected (out, 3, k, k) filters, got %s" % (w.shape,))
    if sensor == "both":
        cat = np.concatenate([expand_stem(w, "optical"), expand_stem(w, "sar")], axis=1)
        return (BOTH_STEM_SCALE * cat).astype(w.dtype)
    out = np.empty((w.shape[0], 4) + w.shape[2:], dtype=w.dtype)
    if sensor == "optical":
        out[:, :3] = w[:, list(OPTICAL_FROM_RGB)]
        out[:, 3] = w.mean(axis=1)
    else:
        r, g, b = w[:, 0], w[:, 1], w[:, 2]
        out[:, 0] = r
        out[:, 1] = b / 2
        out[:, 2] = b / 2
        out[:, 3] = g
    return out


def m2f_cfg(sensor, weights=""):
    """Mask2Former Swin-T COCO-instance config, adapted to one SN6 sensor.

    Only what the input requires changes here: backbone class, channel count,
    PIXEL_MEAN/STD (SpaceNet6Mapper normalizes, so 0 and 1), one class.
    Schedule, size and augmentation belong to the training script.
    """
    from detectron2.config import get_cfg
    from detectron2.projects.deeplab import add_deeplab_config
    from mask2former import add_maskformer2_config

    n = IN_CHANS[sensor]
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    add_swin_nch_config(cfg)
    cfg.merge_from_file(SWIN_T_COCO_INSTANCE_YAML)
    cfg.MODEL.BACKBONE.NAME = "D2SwinTransformerNch"
    cfg.MODEL.SWIN.IN_CHANS = n
    cfg.MODEL.PIXEL_MEAN = [0.0] * n
    cfg.MODEL.PIXEL_STD = [1.0] * n
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = 1
    cfg.MODEL.WEIGHTS = weights
    return cfg
