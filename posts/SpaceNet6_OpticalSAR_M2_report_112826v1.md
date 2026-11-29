# Building footprints from optical and radar imagery on SpaceNet 6: Exercise design, four model arms, and lessons learned

*Training one instance-segmentation model four ways on Rotterdam — from a satellite photograph, from airborne radar, from radar taught by the photograph, and from both at once — to find out what a second sensor adds, and what it takes to measure that fairly.*

Benjamin Jay Britton · FA26 Independent Study · draft v1, 2026-11-28 · Code: [github.com/benjbritton/SpaceNet6](https://github.com/benjbritton/SpaceNet6)

---

This part of the independent study asked what a model gains from a second, very different sensor. The dataset was SpaceNet 6: building footprints over Rotterdam, each 450 m tile imaged both by a commercial satellite camera and by an airborne synthetic aperture radar (SAR). Radar sees through cloud and at night, which is why it matters for mapping; it also records the world in a way that looks almost nothing like a photograph, which is why it is hard.

The same model, Mask2Former with a Swin-T backbone, was trained four ways under one protocol and scored once on held-out ground:

| Arm | What the model sees when it is used | Val F1 | Val AP |
|---|---|---|---|
| 1 · optical | the satellite photograph (4 bands) | **0.405** | **12.18** |
| 4 · fusion | photograph and radar together (8 bands) | 0.389 | 11.30 |
| 3 · distilled radar | radar only, trained to imitate arm 1's internal features | 0.246 | 4.02 |
| 2 · radar | radar only (4 polarization bands) | 0.248 | 3.64 |

Three results stand out. **Radar alone reaches about 60% of the photograph's F1** and 30% of its AP. **Adding radar to the photograph lowered both scores** slightly. **Teaching the radar model with the photograph model left F1 unchanged** while raising AP by 0.38, mostly in how tightly the outlines fit.

Two pieces of method work were needed before those numbers meant anything. The standard way of holding out ground in this dataset leaked: **34% of the buildings in the validation set also appeared in training tiles**, because every spot in Rotterdam is covered by about seventeen overlapping tiles. And the training schedule was settled first in a pre-registered six-run study, which compared Mask2Former's own schedule, a smooth cosine decay and a controller written for this study (X-1); the cosine schedule was selected and used for every arm.

The rest of this report explains what SAR records, how the dataset is built, how each arm works, and what the comparison can and cannot say.

---

## What a radar image records

A camera records sunlight reflected from the ground. **SAR** is an active sensor: it sends microwave pulses sideways from the aircraft or satellite and records the echoes. Because it brings its own illumination and microwaves pass through cloud, it works at night and in weather that blinds a camera. That is the practical argument for it in disaster mapping, where the first clear-sky photograph may come days after the event.

The price is that the image follows different rules from a photograph.

- **Brightness is about geometry and material, not color.** Flat smooth surfaces — water, roads, car parks — reflect the pulse away like a mirror and appear dark. Rough surfaces scatter some of it back. A wall meeting the ground forms a corner that returns the pulse straight to the sensor, so building edges facing the sensor appear as very bright lines ("double bounce").
- **The sensor looks sideways, so tall objects lean.** Range is measured by echo time, so the top of a building, being closer to the sensor, is recorded before its base and appears displaced toward the sensor ("layover"); the far side falls into a radar shadow. The same building therefore looks different depending on which side it was imaged from.
- **The image is grainy by nature.** Echoes from many small scatterers within a pixel add up with random phase, producing "speckle", a salt-and-pepper texture that is a property of coherent imaging rather than noise in the electronics.
- **Polarization gives four views of one scene.** The pulse can be sent and received with its electric field horizontal (H) or vertical (V). HH and VV ("co-polarized") respond strongly to surfaces and corners; HV and VH ("cross-polarized") respond to scattering that rotates the polarization, typical of vegetation and complex structures. SpaceNet 6 provides all four.

![One validation tile: the satellite photograph, the radar composite, and the labeled building footprints.](figures/fig_sn6_tile.png)

*Figure 1. One validation tile. The radar composite maps HH to red, VV to green and the mean of HV and VH to blue. Building edges facing the sensor appear as bright lines; open grass and the roads are darker. 205 footprints are labeled on this tile. Imagery and footprints: SpaceNet 6, CC BY-SA 4.0.*

![The four radar bands of the same tile.](figures/fig_sn6_pols.png)

*Figure 2. The four polarization bands of the same tile, labeled with the polarizations the dataset documents. The cross-polarized bands (middle two) appear noisier and show less building structure.*

---

## The dataset, and three properties that shape any experiment on it

SpaceNet 6 ([Shermeyer et al. 2020](https://arxiv.org/abs/2004.06500), CC BY-SA 4.0) covers part of Rotterdam. The radar was collected from an aircraft in August 2019 at 0.5 m pixels; the optical imagery is a Maxar satellite product (blue, green, red and near-infrared) resampled to the same grid. The labeled release used here has 3,401 tiles of 900 × 900 pixels with building footprints. The public test set has no labels, so all scoring here is on a held-out part of the labeled release.

**Every spot is imaged many times.** The radar was flown in 204 strips, and the tiles are cut along each strip, so the same ground appears in about seventeen overlapping tiles from different strips. The photograph does not change between them; the radar does, because each strip is a separate flight pass. In the validation set, 705 tiles carry 53,391 footprint instances but only 5,061 distinct buildings: **each building is scored about ten times**, once per strip that covers it.

**Half the strips look from the north, half from the south.** 102 strips were imaged with the sensor to the north and 102 to the south. Because buildings lean toward the sensor, the two directions produce visibly different images of the same street (Figure 3). The dataset's baseline handles this by rotating every south-looking tile 180° so that all tiles share one look direction, and the same convention is used here.

![The same ground in a north-looking strip and a south-looking strip.](figures/fig_sn6_looks.png)

*Figure 3. The same ground seen in the photograph and in two radar strips flown from opposite sides. The bright double-bounce lines sit on the side of each building row that faced the sensor, so they move between the two radar images. Black areas lie outside the overlap or the strip.*

**Most footprints are very small.** The labels include sheds, garages and the individual units of terraced rows. In the validation set **81% of footprints are under 256 m²**, the COCO threshold for a "small" object at this resolution, and the median is 32 m² — about 11 × 11 pixels. As the results show, this is where most of the missed buildings are.

### The standard held-out band leaked, and was rebuilt

The dataset's baseline code holds out the easternmost of five north–south bands as validation, assigning each tile by the position of its west edge. Because tiles are 450 m wide and overlap heavily, a training tile whose west edge lies just outside the band can reach 448 m into it. Measured with the building identifiers in the labels, **1,720 of the 5,066 distinct validation buildings (34%) also appeared in training tiles.**

The validation band was kept exactly as the baseline defines it, so results stay comparable, and every training tile whose ground crosses into it was dropped (347 tiles). That leaves 2,349 training tiles and 705 validation tiles. The same construction was used once more inside the training area to make a **tune** set — the 298 tiles of the band next to validation — and a **tunetrain** set of 1,784 tiles whose ground lies wholly outside the tune tiles. Every model trains on tunetrain; tune is used for every choice; validation is opened once per arm.

The validation band is not a random sample of the city: 16% of its tiles contain no buildings, against 7% across the release.

---

## The experiment

### One model, four ways of feeding it

All four arms use the same network, initialized from Mask2Former weights trained on COCO photographs. The only part that has to change between arms is the first layer, which takes the input bands. A COCO model expects three color channels; here it receives four (optical or radar) or eight (both). Each arm's first layer was built from the pretrained color filters by a fixed rule written down before training:

- **Optical:** blue, green and red reuse the pretrained filters directly; near-infrared gets their average.
- **Radar:** the SpaceNet 6 baseline displays radar as red = HH, green = VV, blue = HV and VH, and the pretrained filters were assigned the same way.
- **Both:** the two four-band layers side by side, each scaled by 1/√2 so the combined signal entering the network has about the same strength as either sensor alone (measured: 0.208 against 0.176 and 0.220).

**Arm 1 (optical)** and **arm 2 (radar)** are the two single-sensor references.

**Arm 4 (fusion)** gives the network both sensors from the first layer onward ("early fusion") and lets training work out how to combine them. It needs both sensors at prediction time.

**Arm 3 (distilled radar)** asks a different question: can the photograph help during training only? A radar model is trained as in arm 2, but alongside its usual task it is also asked to make its internal feature maps resemble those of the finished arm 1 model, which looks at the photograph of the same tile and is held fixed. The comparison is made at four depths of the network, after standardizing each feature map so that the radar model is asked to match the *pattern* of the optical model's response rather than its scale. The optical model is used only during training; at prediction time arm 3 sees radar alone, exactly like arm 2. The design and its weights (1.0 for the backbone features, 0.5 for the final pixel features) were locked in a written specification before the run. At the start of training these terms were about 12% the size of the task loss.

### Protocol

Every arm used the same recipe: 17,840 training steps (20 passes over tunetrain), batch of 2, AdamW optimiser at a learning rate of 1e-4 decaying along a cosine curve to 1e-6, one random seed (0). Each run took five to seven hours on one 24 GB GPU.

The model outputs a confidence score with each building it finds, so a cut-off has to be chosen. **The cut-off was chosen on tune** — the one maximizing the SpaceNet F1 score there — and **applied unchanged to validation**. F1 counts a predicted footprint as correct when it overlaps a labeled one by at least 50% (intersection over union ≥ 0.5) and balances how many predictions were right (precision) against how many buildings were found (recall). AP, the COCO measure, averages over all cut-offs and several overlap thresholds and is reported alongside.

### Settling the training schedule first

How the learning rate changes over training can move results by as much as the comparisons of interest, so the schedule was settled before any arm ran, on the optical arm, in a six-run study with its own pre-registered specification. Three schedules were compared at two seeds each, scored on tune: Mask2Former's own step schedule, a smooth cosine decay, and X-1, a controller that watches a fixed set of training tiles and raises or cuts the learning rate according to whether their loss is still improving.

| Schedule | Tune F1, seed 0 / seed 1 | Mean | Mean AP |
|---|---|---|---|
| Mask2Former steps | 0.542 / 0.557 | 0.550 | 21.32 |
| **cosine** | **0.564 / 0.565** | **0.564** | **22.58** |
| X-1 | 0.536 / 0.517 | 0.526 | 20.16 |

Cosine was selected under the rule written beforehand: its margin over the default (0.015) exceeded the default's own seed-to-seed spread (0.014). X-1 behaved as specified but held the learning rate near its ceiling for most of the run; its later attempts to cut it were blocked by its own safety envelope. The cosine seed 0 run became arm 1.

---

## Results across the four arms

| Arm | Tune cut-off | Tune F1 / AP | **Val F1** | Val precision / recall | Val AP / AP50 / AP75 |
|---|---|---|---|---|---|
| 1 · optical | 0.898 | 0.564 / 22.58 | **0.405** | 0.668 / 0.291 | **12.18** / 27.57 / 8.81 |
| 2 · radar | 0.871 | 0.344 / 6.97 | **0.248** | 0.426 / 0.175 | **3.64** / 12.59 / 0.86 |
| 3 · distilled radar | 0.875 | 0.346 / 7.55 | **0.246** | 0.435 / 0.172 | **4.02** / 12.67 / 1.29 |
| 4 · fusion | 0.892 | 0.541 / 21.57 | **0.389** | 0.644 / 0.278 | **11.30** / 26.21 / 7.57 |

![Each arm's predictions on the validation tile of Figure 1.](figures/fig_sn6_arms.png)

*Figure 4. Each arm's predictions on the tile of Figure 1 at its tune cut-off, drawn on the photograph. Green: matched a labeled footprint; red: matched nothing; yellow: a labeled footprint that was missed. Matching here uses pixel masks; the official score matches polygons.*

**The photograph carries most of the information.** Radar alone reaches 0.248 F1 against 0.405. On the tile in Figure 4, the two optical-input arms each find 54 of 205 footprints; the radar arms find 37–42, with more predictions that match nothing.

**Every arm finds what it predicts but misses many buildings.** Precision is 0.43–0.67 while recall is 0.17–0.29. The misses concentrate in small footprints: for the optical arm, AP is 7.5 on small footprints against 33.0 on medium ones; for radar, 1.8 against 11.5. Figure 4 shows two forms of this on one tile. Garden sheds and garages (small yellow outlines) go undetected by every arm, and terraced rows labeled house by house are often predicted as one long block, which then matches none of the individual houses.

**The cut-off chosen on tune transfers.** In every arm, the cut-off that would have been best on validation itself improves validation F1 by at most 0.003.

**Validation scores are well below tune scores in every arm** — 0.564 to 0.405 for optical, 0.344 to 0.248 for radar. The validation band has more than twice the share of empty tiles that the release as a whole has; what else differs between the two bands has not been measured.

### What the two comparisons can and cannot say

**Fusion against optical.** Arm 4 is below arm 1 on both splits: F1 −0.023 on tune and −0.016 on validation, AP −1.01 and −0.88. For scale, the two cosine seeds of the schedule study differed by 0.002 in tune F1, and the two seeds of the default schedule by 0.014. The difference is consistent across both splits and larger than either spread, but it rests on one fusion run.

**Distillation against radar.** Arm 3 and arm 2 differ by +0.002 F1 on tune and −0.002 on validation, inside both seed spreads. AP rises on both splits (+0.58 on tune, +0.38 on validation), and almost all of it is at the strict overlap threshold: AP75 rises from 0.86 to 1.29 while AP50 barely moves (12.59 to 12.67). Read together, the radar student finds the same buildings and outlines some of them more tightly; it does not find more of them.

**Limits.** One seed per arm. The only noise estimates come from the optical arm. Fusion was tried in one form (early, at one scaling); distillation in one form (feature matching at one pair of weights). The radar band order is the one the dataset documents and has not been confirmed from the data (below).

### Why fusion and distillation did not help: competing explanations

None of these was tested; each predicts something that could be.

- **The radar signal sits in a different place from the building.** Layover displaces each building's radar return toward the sensor, and the footprint labels are drawn as the building is seen from above. Early fusion asks the first layer to combine two images that disagree about where the building is; a fusion point deeper in the network, after each sensor has been processed separately, would test this.
- **The network starts as a photograph model.** All pretrained weights come from color photographs. The fusion network may lean on the optical channels it was built for and treat radar as noise, which would show up as arm 4 behaving like arm 1 with a small penalty, as it does here.
- **Radar at this resolution does not resolve the small structures.** If 81% of footprints are below what speckle and layover allow radar to delineate, no teacher can supply that information to a radar-only student. Distillation could then only sharpen the buildings radar already sees, which is what the AP75 gain suggests.
- **The distillation was too weak or aimed at the wrong features.** Its terms were about 12% the size of the task loss at the start; heavier weights, or matching the final mask predictions rather than intermediate features, are untested.

---

## The radar band order is documented, not confirmed

The four radar bands arrive unlabeled. The dataset documents them as HH, HV, VH, VV, and that order was used. Two properties of the data sit uneasily with it. In a calibrated radar product HV and VH should be almost identical, since reciprocity makes the two cross-polarized measurements equal for most surfaces; here bands 2 and 3 are among the *least* correlated pairs (r 0.30–0.44 across all 204 strips), while bands 1 and 4 are the most correlated (0.58–0.70). And bands 2 and 3 are usually the brightest, where cross-polarized returns are normally the weakest. The product is log-scaled and contrast-stretched rather than calibrated, so brightness is weak evidence, but the correlation pattern is not explained either way. Whether the order or the processing accounts for it is open, and it matters for any analysis that interprets individual polarizations.

---

## Future work — outside the scope of this exercise

Nothing here was built or tested.

- **Use the ten looks.** Each building is seen in about ten radar strips from two directions. A model that combines the strips covering a building, rather than scoring each tile alone, uses information the per-tile setup throws away; the dataset's structure invites it.
- **Fuse later.** Process each sensor in its own branch and combine deeper in the network, which tests the layover explanation directly.
- **Settle the polarizations.** Check the band order against the dataset's processing documentation and the other radar products in the release, then test polarimetric features (band ratios, decompositions) that the current setup ignores.
- **Measure the small-building ceiling.** Score each arm by footprint size and building type to establish how much of the radar gap is resolution, and how much is the terraced-row labeling convention.
- **More seeds**, to turn the fusion and distillation comparisons into estimates with intervals.
- **X-1, revised.** The controller's envelope, not its signal, is what kept it from cutting the learning rate; a version 2 can widen that envelope and be re-tested on the same protocol.

---

## What carries forward

- **Check what the held-out ground shares with training.** With overlapping tiles, a spatial split that looks clean on a map can share a third of its buildings with training. The fix was cheap once measured.
- **Settle the schedule before comparing arms.** The schedule study moved tune F1 by 0.04 between schedules, more than either of the arm comparisons it preceded.
- **Write the design down before the run.** The X-1 study and arm 3 were each specified and locked before training; the results above are read against those specifications rather than against what the runs turned out to show.
- **A second sensor is not automatically extra information.** Fusing radar with the photograph cost a little; teaching radar with the photograph sharpened outlines without finding more buildings.
- **Look at what is being missed.** The aggregate scores say recall is low; Figure 4 says the misses are sheds, garages and the units of terraced rows. That points future work at resolution and labeling convention rather than at the sensor alone.
- **Know the instrument.** Radar's geometry — side-looking, layover, look direction — shapes every step, from how the tiles must be rotated to why the two sensors disagree about where a building is.

---

## Reproducing this

Code, configurations and the two locked specifications are in the **SpaceNet6** repository ([github.com/benjbritton/SpaceNet6](https://github.com/benjbritton/SpaceNet6)). `docs/x1_spec_v1.md` holds the schedule study and the addendum recording all four arms; `docs/arm3_spec_v1.md` holds the distillation design and its result. `scripts/train_spacenet6.py` trains any arm, and `scripts/score_at_threshold.py` runs the single validation pass at the tune cut-off. The README lists the exact commands. Every run's code, starting weights and final weights are recorded by SHA-256.

The dataset is SpaceNet 6 ([Shermeyer et al. 2020](https://arxiv.org/abs/2004.06500)), by SpaceNet Partners, CC BY-SA 4.0. The figures are derived from its imagery and labels and carry the same license. No trained weights are released, since they would carry the ShareAlike obligation.
