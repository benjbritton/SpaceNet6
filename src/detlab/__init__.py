"""detlab: reusable detectron2 training scaffolding, here with the SpaceNet 6 modules.

The shared modules (trainer, wandb_writer, wandb_registry, spacenet_f1,
datasets/geojson_to_coco) are copied from github.com/benjbritton/geoai-detection.

Kept deliberately thin. Everything here is either (a) a piece detectron2
does not ship, or (b) a documented extension point. Nothing reimplements
functionality that already exists upstream.
"""
