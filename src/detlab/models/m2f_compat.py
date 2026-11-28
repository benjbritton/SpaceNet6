"""Workarounds for running Mask2Former (final commit, May 2022) on torch 2.5.

use_eager_mask_losses()
    Mask2Former compiles its mask losses with torch.jit.script. Measured on
    torch 2.5.1: if batch_dice_loss_jit's first call gets zero targets, every
    later call raises "Global alloc not supported yet", empty or not; a first
    call with targets leaves later empty calls working. The matcher's first
    call has zero targets whenever the first image of the first batch is an
    empty tile (107 of 2,349 SN6 training tiles), so a run crashes at
    iteration 1 depending on the seed. The scripted functions wrap plain Python
    ones defined beside them; this points the four module-level names the
    matcher and criterion call at those, which is the same math without the
    fused kernel.
"""


def use_eager_mask_losses():
    from mask2former.modeling import criterion, matcher

    matcher.batch_dice_loss_jit = matcher.batch_dice_loss
    matcher.batch_sigmoid_ce_loss_jit = matcher.batch_sigmoid_ce_loss
    criterion.dice_loss_jit = criterion.dice_loss
    criterion.sigmoid_ce_loss_jit = criterion.sigmoid_ce_loss
