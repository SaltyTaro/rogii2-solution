# Solution description

Competition: ROGII Wellbore curves recognition. Team Salty Taro (solo). Private 0.9208, public 0.9181.

## 1. Summary

The metric treats the task as instance tracing: one curve in two pieces, or two curves merged, costs score even when every
pixel is right. The solution therefore spends most of its effort after segmentation:

1. **Networks** predict, for every pixel, P(curve), the number of curves on that pixel, and an 8-dimensional identity
   embedding that is similar along one curve and different between curves.
2. **Decoders** link the pixels into curves, by position or by identity. Different models and decoders give several
   candidate tracings of the same curve.
3. **Selection and stacking** choose, for every 1,600-row window of the metric, which candidates to keep.
4. A **re-tracer** network looks at the scan again along each curve and proposes corrections.
5. **Page-layout networks** find section boundaries, annotated tracks and curves that wrap around their scale.
6. **Small refinement models** move single stretches of a curve by a few pixels, and add or remove single traces.

Every learned step after the networks is fitted on batch 12, which no network was trained on.

## 2. Data

* Training images are cropped to the annotated zone plus 64 px, because labels are complete only there. The loss counts
  only pixels inside the zone rectangles.
* The masks hold the index of the curve that was drawn last. Where curves overlap, we redraw every curve from the CSV to
  count how many cover a pixel (`prep/count_masks.py`).
* Networks train on batches 1-11. Batch 12 validates and fits the later stages, split into 313 development wells and
  102 reserve wells. The reserve was used to check a stage, not to fit it.
* Test has far more 1-bit (19 %) and palette scans (18 %) than batch 12 (7.5 % and 6 %). We always looked at a score
  weighted to the test's scan modes next to the plain one.
* No external data. No hand labelling.

## 3. Networks

**Segmentation and identity** (`kernels/unet/unet.py`). U-Nets with ResNet-34 and ConvNeXt-T / S / B encoders, 512 px
wide tiles of 1,024 or 2,048 rows, AdamW, learning rates 1e-3 to 1e-4. Loss: BCE + Dice for curve pixels, cross-entropy
for the count (1, 2, 3+), and a discriminative loss for the embedding, computed on the instance masks. Augmentation
includes thresholding to a 1-bit look and dithered palettes. Later runs continue from earlier checkpoints with taller
tiles, so that one embedding has to hold over a longer stretch.

**Re-tracer** (`kernels/retrace/retrace.py`). Input: a 256 x 512 crop and one curve's path in its top and bottom rows.
Output: that curve's own pixels in between. Trained on crops of the annotation, 60 % of them centred on contacts with
another curve. Two models (ConvNeXt-T and ConvNeXt-B), four passes with shifted crops.

**Page layout.** `secnet`: rows where one log section ends and the next begins. `zonenet`: annotated tracks and their
borders. `wrapnet`: rows where a curve leaves its scale at one side and continues at the other.

## 4. From pixels to curves

* **Decoders** (`pipeline/link.py`). A row-by-row tracker, the same tracker on separated ink colours, and a decoder
  that groups runs of pixels by embedding distance and position.
* **Selector** (`pipeline/selector.py`). For each candidate piece in a window, a gradient-boosted model estimates its best
  F-score against any annotated curve. A second model estimates whether two pieces trace the same curve. Pieces are kept
  greedily by the first score, and suppressed when the second says "duplicate". Ordinary overlap suppression removes
  real curves in bundles; this does not.
* **Horizontal strokes** (`experiments/refine.py`). Flat strokes make up 33-44 % of the arc length the metric samples. A
  tracker with one point per row loses them, so wide runs are routed end to end.
* **Set-aware steps** add or withdraw pieces by their marginal gain in the one-to-one matching, given what is already
  kept.
* **Stack.** Several chains built from different pools and settings are combined: first the best chain per window, then
  single curves from the other chains.
* **Re-tracer gate** (`experiments/retrace_edit.py`). Every interval where the re-tracer disagrees with the current
  curve is accepted only if a model predicts a gain. Accepting all of them loses score.
* **Layout edits.** Curves are cut at section boundaries, trimmed at the border of tracks nobody annotated, joined across
  the page where they wrap, and connected over gaps of up to 40 rows, which the annotation never leaves open.
* **Refinement** (`experiments/dec17` to `dec20`). Small sequence and patch networks estimate how the two-way coverage
  changes when a stretch of a curve moves. Others follow pens by colour and stroke width through sector logs, extend or
  shorten the tips of turns, and compare the number of curves with the number visible in the track.

The submitted file takes colour scans from the last stage (`d20-guard`) and all other scans from the stage before
(`d20-track`): the model that counts visible curves needs colour, and is unreliable on 1-bit and palette scans.

## 5. What mattered

| Step | Public before | Public after |
|---|---:|---:|
| Selector with a duplicate model, instead of labels from the matching | 0.7482 | 0.7690 |
| Embedding decoder as an additional candidate source | 0.8084 | 0.8246 |
| Fitting the donor chains on uncut scans, as test is predicted | 0.9000 | 0.9017 |
| Two test scans shorter than the decoder's minimum length | 0.8884 | 0.8949 |
| Cutting at section boundaries (two versions) | 0.9046 | 0.9069 |
| Coverage, bundle and ink models (dec17) | 0.9099 | 0.9137 |

* **Identity was the bottleneck, not pixels.** Our own maps with the true curve identities would have scored 0.904 on
  batch 12 at a time when the pipeline scored 0.831.
* **Fit on what you predict.** Batch 12 zone crops and full test scans differ enough to change which stage helps.
* **What did not help:** self-training on test scans, more encoder families, more wells for the selector, and more
  re-tracer passes after the fourth.

## 6. A simpler version

The single best network (`embed9bt`, chain E, about 14 GPU hours) with the identity decoder scores 0.8349 on batch 12 and
0.8325 on the public board. The stack before the re-tracer scores 0.9017 on the public board.

## 7. A property of the metric worth knowing

Precision counts every sampled point of all parts of a predicted curve. Repeating the confident stretches of a curve as
extra parts of the same curve therefore raises its precision without tracing anything better. On batch 12 this would
have added about 0.0009 to our file. **We did not use it in any submission**, because it goes against the intent of the
evaluation. For a future edition, counting each location of a curve once would close it.
