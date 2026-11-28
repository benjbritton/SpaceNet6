"""Prepare model outputs once per tile before several evaluators see them.

Mask2Former returns every query's mask as float32 on the GPU, (mask_pred > 0)
cast to float (maskformer_model.py instance_inference): at 500 queries and 900 px
that is 1.6 GB per tile. COCOEvaluator and SpaceNetF1Evaluator each copy it to
the CPU and convert it mask by mask before RLE-encoding. Profiled on the smoke
model (outputs/probe/eval_profile.py), that was 3.9 s of evaluator time per tile
against 0.47 s of inference.

PreparedEvaluators does that work once: it drops predictions below a score
floor while still on the GPU, casts masks to bool (lossless, the values are
exactly 0 and 1), moves the result to the CPU, and hands the same outputs to
every evaluator. Their own .to("cpu") is then a no-op.

The score floor changes what is scored. Matching in SpaceNetF1Evaluator is
score-ordered, so a floor below the F1 threshold leaves F1 at that threshold
unchanged; COCO AP loses the low-score tail. On the smoke model, floor 0.01
dropped 53% of predictions and left segm AP and F1 identical to four places
(outputs/probe/score_floor.py). Keep the floor at 0 for a reported number.
"""

import torch
from detectron2.evaluation import DatasetEvaluators
from detectron2.structures import Instances


def prepare_output(output, score_floor=0.0):
    """One model output -> instances above the floor, bool masks, on the CPU."""
    if "instances" not in output:
        return output
    inst = output["instances"]
    keep = inst.scores >= score_floor if score_floor > 0 else None
    # A new Instances, so the model's own output object is never modified.
    # Fields are indexed one by one on their own device: Mask2Former's
    # placeholder pred_boxes live on the CPU while the scores are on the GPU.
    out_inst = Instances(inst.image_size)
    for k, v in inst.get_fields().items():
        if keep is not None:
            v = v[keep.to(v.device)]
        if k == "pred_masks" and v.dtype != torch.bool:
            v = v > 0.5
        out_inst.set(k, v)
    out = dict(output)
    out["instances"] = out_inst.to("cpu")
    return out


class PreparedEvaluators(DatasetEvaluators):
    """DatasetEvaluators that prepares each output once (see module docstring)."""

    def __init__(self, evaluators, score_floor=0.0):
        super().__init__(evaluators)
        self.score_floor = float(score_floor)

    def process(self, inputs, outputs):
        outputs = [prepare_output(o, self.score_floor) for o in outputs]
        for evaluator in self._evaluators:
            evaluator.process(inputs, outputs)
