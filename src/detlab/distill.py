"""Arm 3: optical teacher -> SAR student feature distillation for Mask2Former.

Spec: docs/arm3_spec_v1.md. Needs the Mask2Former image.

The data path is --sensor both, so every training tile arrives as one
8-channel tensor (optical B, G, R, NIR, then SAR b1-b4) that went through one
set of geometric transforms: teacher and student inputs are pixel-aligned by
construction. The student sees channels 4-7 only, in training and in
evaluation; the teacher sees channels 0-3 and runs only in training.

Distillation terms (added to Mask2Former's own weighted losses):
  loss_distill_feat = LAMBDA_FEAT * sum over res3, res4, res5 of D(A_l(S_l), T_l)
  loss_distill_mask = LAMBDA_MASK * D(A_m(S_m), T_m), on the pixel decoder's
                      mask_features (stride 4, 256 channels)
where A are 1x1 adapters on the student side, initialised to the identity
(student and teacher share the Swin-T / pixel-decoder shapes and both start
from the same COCO checkpoint), and D is the mean squared difference of the two
maps after each channel is standardised over the valid pixels of its image.
After standardisation D = 2 (1 - r) per channel, r the spatial correlation, so
each term lies in [0, 4] whatever the feature scale.

Valid pixels are those where the SAR input is not all zero (nodata and batch
padding), pooled to each feature map's size.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from detectron2.structures import ImageList

LEVELS = ("res3", "res4", "res5")
LAMBDA_FEAT = 1.0
LAMBDA_MASK = 0.5
TEACHER_CHANNELS = slice(0, 4)
STUDENT_CHANNELS = slice(4, 8)
EPS = 1e-5


def _identity_1x1(c):
    conv = nn.Conv2d(c, c, kernel_size=1)
    with torch.no_grad():
        conv.weight.copy_(torch.eye(c).view(c, c, 1, 1))
        conv.bias.zero_()
    return conv


def standardised_mse(s, t, valid):
    """Mean squared difference after per-image, per-channel standardisation.

    s, t: (B, C, h, w); valid: (B, 1, h, w) in {0, 1}. Float32 throughout.
    """
    s, t, m = s.float(), t.float(), valid.float()
    n = m.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)

    def z(x):
        mu = (x * m).sum(dim=(2, 3), keepdim=True) / n
        var = (((x - mu) ** 2) * m).sum(dim=(2, 3), keepdim=True) / n
        return (x - mu) / torch.sqrt(var + EPS)

    d = ((z(s) - z(t)) ** 2) * m
    return d.sum() / (n.sum() * s.shape[1])


class DistillM2F(nn.Module):
    def __init__(self, student, teacher, lambda_feat=LAMBDA_FEAT, lambda_mask=LAMBDA_MASK):
        super().__init__()
        self.student = student
        self.teacher = teacher
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher.eval()
        self.lambda_feat = lambda_feat
        self.lambda_mask = lambda_mask
        shapes = student.backbone.output_shape()
        mask_dim = student.sem_seg_head.pixel_decoder.mask_dim
        self.adapters = nn.ModuleDict(
            {l: _identity_1x1(shapes[l].channels) for l in LEVELS})
        self.adapters["mask_features"] = _identity_1x1(mask_dim)

        # Capture the student's backbone features and mask_features from its
        # own forward, so Mask2Former's training path runs unchanged.
        self._cap = {}
        student.backbone.register_forward_hook(lambda m, i, o: self._cap.__setitem__("feats", o))
        pd = student.sem_seg_head.pixel_decoder
        orig = pd.forward_features

        def forward_features(*a, **k):
            out = orig(*a, **k)
            self._cap["mask_features"] = out[0]
            return out

        pd.forward_features = forward_features

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()          # frozen: no DropPath / dropout, ever
        return self

    @property
    def device(self):
        return self.student.device

    def forward(self, batched_inputs):
        s_in = [dict(x, image=x["image"][STUDENT_CHANNELS]) for x in batched_inputs]
        if not self.training:
            return self.student(s_in)

        self._cap.clear()
        losses = self.student(s_in)
        s_feats, s_mask = self._cap["feats"], self._cap["mask_features"]

        t = self.teacher
        div = t.size_divisibility
        with torch.no_grad():
            imgs = [(x["image"][TEACHER_CHANNELS].to(t.device) - t.pixel_mean) / t.pixel_std
                    for x in batched_inputs]
            t_feats = t.backbone(ImageList.from_tensors(imgs, div).tensor)
            t_mask = t.sem_seg_head.pixel_decoder.forward_features(t_feats)[0]
            valid = ImageList.from_tensors(
                [(x["image"][STUDENT_CHANNELS] != 0).any(0, keepdim=True).float().to(t.device)
                 for x in batched_inputs], self.student.size_divisibility).tensor

        def vmask(h, w):
            return (F.interpolate(valid, size=(h, w), mode="area") > 0.5).float()

        feat = 0.0
        for l in LEVELS:
            s = self.adapters[l](s_feats[l])
            feat = feat + standardised_mse(s, t_feats[l], vmask(*s.shape[-2:]))
        sm = self.adapters["mask_features"](s_mask)
        mask = standardised_mse(sm, t_mask, vmask(*sm.shape[-2:]))
        losses["loss_distill_feat"] = self.lambda_feat * feat
        losses["loss_distill_mask"] = self.lambda_mask * mask
        self._cap.clear()
        return losses
