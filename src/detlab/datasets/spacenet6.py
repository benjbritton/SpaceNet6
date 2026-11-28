"""SpaceNet 6 dataset registration and the 4-band load path, both sensors.

WHAT ARRIVES FROM DISK
----------------------
data/spacenet6/coco/{train,val}.json, built by scripts/make_spacenet6_coco.py.
Each image record names two rasters on the same pixel grid: `file_name`
(PS-RGBNIR, uint16, 11-bit, bands on disk B, G, R, NIR -- measured by
scripts/spacenet6_band_stats.py) and `sar_file_name` (SAR-Intensity, float32,
bands b1-b4, nominally HH, HV, VH, VV, unconfirmed). Polygons are already in the
rotate180 frame; the pixels are not, and are rotated here.

NORMALIZATION LIVES HERE, NOT IN THE MODEL
------------------------------------------
Each band is mapped to (x - mean) / std with the training-set constants in
configs/spacenet6_band_stats.json, and nodata pixels (all bands 0 on disk) are
then set to exactly 0, the training mean. The model must therefore be told
PIXEL_MEAN = 0 and PIXEL_STD = 1 for every channel; SpaceNet6Mapper refuses a
config that would normalize a second time. Doing it here rather than through
PIXEL_MEAN/STD keeps one code path for every arm: the dual-stream input stacks
two sensors whose constants differ, and the nodata fill needs the mean anyway.
detectron2 pads batches with 0 after this point, which is the same value as
nodata, so padding and strip edge look alike to the network.

SAR is normalized on its raw values. The dB form is recorded in the stats file
but the raw values already look log-scaled; see the note there.

Channel order in the tensor is disk order: optical B, G, R, NIR; SAR b1-b4;
`both` is the optical four followed by the SAR four. Mapping RGB-pretrained stem
weights onto this order (R->2, G->1, B->0) is the stem's job, not this file's.

NO VERTICAL FLIPS
-----------------
After rotate180 every tile has the same SAR look direction along the vertical
axis. A horizontal flip preserves it; a vertical flip reverses it and would
teach the model layover on the wrong side of buildings. The mapper raises on a
vertical RandomFlip, for the optical arm too, so all arms see identical
augmentation.

EMPTY TILES
-----------
107 train and 110 val tiles have no buildings and are kept. Any config using
this dataset must set cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS = False.
"""

import copy
import json
import os

import numpy as np
import torch

SENSORS = ("optical", "sar", "both")
STATS_JSON = "configs/spacenet6_band_stats.json"


# --------------------------------------------------------------------------
# normalization
# --------------------------------------------------------------------------

class BandNorm:
    """Per-band (mean, std) for one sensor or both, in tensor channel order."""

    def __init__(self, mean, std, sensor):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.sensor = sensor

    @classmethod
    def from_json(cls, path, sensor):
        if sensor not in SENSORS:
            raise ValueError("sensor must be one of %s, got %r" % (SENSORS, sensor))
        with open(path) as f:
            d = json.load(f)
        opt = [(b["mean"], b["std"]) for b in d["ps_rgbnir"]["bands"]]
        if d["sar_intensity"].get("normalize_space", "raw") != "raw":
            raise ValueError("only raw SAR normalization is implemented")
        sar = [(b["raw"]["mean"], b["raw"]["std"]) for b in d["sar_intensity"]["bands"]]
        pairs = {"optical": opt, "sar": sar, "both": opt + sar}[sensor]
        return cls([m for m, _ in pairs], [s for _, s in pairs], sensor)


def _read(path, rotate):
    import rasterio
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32)          # C, H, W
    if rotate:
        arr = arr[:, ::-1, ::-1]
    return arr


def load_image(record, norm):
    """Normalized (H, W, C) float32 for one dataset record, nodata = 0."""
    rot = bool(record.get("rotate180", False))
    parts = []
    if norm.sensor in ("optical", "both"):
        parts.append(_read(record["file_name"], rot))
    if norm.sensor in ("sar", "both"):
        parts.append(_read(record["sar_file_name"], rot))
    arr = np.concatenate(parts, 0)
    # Nodata is judged per sensor: a pixel is outside the strip when all of
    # that sensor's bands are 0. The two masks agree on every training pixel
    # (spacenet6_band_stats.py), but judging each separately does not rely on it.
    valid = np.ones(arr.shape[1:], dtype=bool)
    for p in parts:
        valid &= (p != 0).any(0)
    arr = (arr - norm.mean[:, None, None]) / norm.std[:, None, None]
    arr[:, ~valid] = 0.0
    return np.ascontiguousarray(arr.transpose(1, 2, 0))


# --------------------------------------------------------------------------
# registration
# --------------------------------------------------------------------------

IMAGE_FIELDS = ("sar_file_name", "rotate180", "tile", "strip")


def _load(json_path, root, name):
    """load_coco_json, plus the image fields it does not carry through.

    detectron2's COCO loader keeps only file_name, height, width and image_id
    from each image record. sar_file_name and rotate180 are not optional
    metadata here -- without them the SAR arm reads nothing and every rotated
    tile is upside down against its polygons -- so they are attached by
    image_id, and sar_file_name is joined to the image root like file_name.
    """
    from detectron2.data.datasets import load_coco_json
    dicts = load_coco_json(json_path, root, name,
                           extra_annotation_keys=["building_id"])
    with open(json_path) as f:
        images = {im["id"]: im for im in json.load(f)["images"]}
    for d in dicts:
        im = images[d["image_id"]]
        for k in IMAGE_FIELDS:
            d[k] = im[k]
        d["sar_file_name"] = os.path.join(root, im["sar_file_name"])
    return dicts


def register(root="data/spacenet6/train/AOI_11_Rotterdam",
             coco_dir="data/spacenet6/coco", prefix="spacenet6"):
    """Register spacenet6_train and spacenet6_val, and the schedule-study
    subsets spacenet6_tunetrain and spacenet6_tune when their COCO files exist
    (scripts/make_spacenet6_tuning_split.py). Returns the names."""
    from detectron2.data import DatasetCatalog, MetadataCatalog
    registered = []
    for split in ("train", "val", "tunetrain", "tune"):
        json_path = os.path.join(coco_dir, "%s.json" % split)
        if not os.path.isfile(json_path):
            continue
        name = "%s_%s" % (prefix, split)
        DatasetCatalog.register(
            name, lambda j=json_path, n=name: _load(j, root, n))
        MetadataCatalog.get(name).set(
            thing_classes=["building"], json_file=json_path, image_root=root,
            evaluator_type="coco")
        registered.append(name)
    return registered


# --------------------------------------------------------------------------
# mapper
# --------------------------------------------------------------------------

class SpaceNet6Mapper:
    """DatasetMapper equivalent for 4- or 8-channel normalized float input.

    Written out rather than subclassing DatasetMapper, for the reason given in
    detlab.datasets.spacenet.SpaceNetMapper: the read is inline in
    DatasetMapper.__call__ with no hook.

    masks_as_tensor: Mask2Former reads instances.gt_masks as a plain
    (N, H, W) tensor, while detectron2's R-CNN heads take PolygonMasks or
    BitMasks. Set it for Mask2Former, leave it off for Mask/Cascade R-CNN.
    """

    def __init__(self, cfg, is_train, norm, masks_as_tensor=False):
        from detectron2.data import detection_utils as utils
        from detectron2.data import transforms as T

        n = len(norm.mean)
        if (list(cfg.MODEL.PIXEL_MEAN) != [0.0] * n
                or list(cfg.MODEL.PIXEL_STD) != [1.0] * n):
            raise ValueError(
                "SpaceNet6Mapper normalizes; set MODEL.PIXEL_MEAN to %d zeros and "
                "MODEL.PIXEL_STD to %d ones (got %s / %s)"
                % (n, n, list(cfg.MODEL.PIXEL_MEAN), list(cfg.MODEL.PIXEL_STD)))
        augs = utils.build_augmentation(cfg, is_train)
        for a in augs:
            if isinstance(a, T.RandomFlip) and getattr(a, "vertical", False):
                raise ValueError("vertical flip reverses the SAR look direction "
                                 "that rotate180 aligned; use horizontal only")
        self._utils, self._T = utils, T
        self.augmentations = T.AugmentationList(augs)
        self.mask_format = "bitmask" if masks_as_tensor else cfg.INPUT.MASK_FORMAT
        self.masks_as_tensor = masks_as_tensor
        self.is_train = is_train
        self.norm = norm

    def __call__(self, dataset_dict):
        utils, T = self._utils, self._T
        dataset_dict = copy.deepcopy(dataset_dict)

        image = load_image(dataset_dict, self.norm)          # H, W, C float32
        utils.check_image_size(dataset_dict, image)

        aug_input = T.AugInput(image)
        transforms = self.augmentations(aug_input)
        image = aug_input.image

        dataset_dict["image"] = torch.as_tensor(
            np.ascontiguousarray(image.transpose(2, 0, 1)))

        if not self.is_train:
            dataset_dict.pop("annotations", None)
            return dataset_dict

        annos = [
            utils.transform_instance_annotations(obj, transforms, image.shape[:2])
            for obj in dataset_dict.pop("annotations", [])
            if obj.get("iscrowd", 0) == 0
        ]
        instances = utils.annotations_to_instances(
            annos, image.shape[:2], mask_format=self.mask_format)
        instances = utils.filter_empty_instances(instances)
        if self.masks_as_tensor:
            # Mask2Former reads gt_masks unconditionally, and an empty tile
            # (107 in train) carries no masks field at all. Its own instance
            # mapper writes an empty (0, H, W) tensor there; so does this one.
            if instances.has("gt_masks"):
                instances.gt_masks = instances.gt_masks.tensor
            else:
                instances.gt_masks = torch.zeros((0,) + image.shape[:2], dtype=torch.bool)
        dataset_dict["instances"] = instances
        return dataset_dict
