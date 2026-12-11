# Frozen Level I H4 results

**The frozen shared-core update improved its source context, with no evidence of useful transfer to the target.** The selected update reduced source query NMSE by 0.003713 on average (95% bootstrap interval −0.005545 to −0.002110). Its target effect was slightly unfavorable and uncertain. The validation signal did not reproduce on the held-out programs and placements.

The run covered 16 held-out programs in manifest order, three new placements, and five paired confirmation seeds. Each variant supplied 240 target contexts. The support budget was 32, boundary adaptation took five steps, and the source-only core update targeted bank 1 with norm 0.1. Negative ΔNMSE means lower error. Intervals bootstrap seeds and programs, with placements fixed.

| Target update | Mean ΔNMSE | 95% interval | Worsened | 90th percentile | Worst ΔNMSE | Mean calibration RMS shift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coherent, closest pair | +0.000765 | [−0.000245, +0.002356] | 52.1% | +0.003268 | +0.034882 | 0.01623 |
| Coherent, random pair | −0.000038 | [−0.000695, +0.000577] | 51.7% | +0.003002 | +0.024951 | 0.01746 |
| Coherent, equal-norm random direction | +0.000011 | [−0.000025, +0.000058] | 49.6% | +0.000157 | +0.001840 | 0.00090 |
| Untied, closest pair | +0.000132 | [−0.000025, +0.000397] | 55.8% | +0.000613 | +0.007779 | 0.00271 |

In paired target contrasts, the coherent closest-pair update's ΔNMSE minus the control was +0.000802 [−0.000285, +0.002643] for random pairing, +0.000753 [−0.000254, +0.002317] for the equal-norm random direction, and +0.000632 [−0.000265, +0.002106] for the untied control. The untied edit changed one occurrence while the coherent edit reached two, so equal parameter norms do not equalize their network-wide influence.

| Coherent intervention | Frozen-boundary ΔNMSE [95% interval] | ΔNMSE after recovery [95% interval] | Worsened after recovery |
| --- | ---: | ---: | ---: |
| Permuted export channels | +0.00594 [+0.00063, +0.01199] | +0.00558 [+0.00050, +0.01138] | 64.6% |
| Random core | +0.00237 [−0.00097, +0.00539] | +0.00231 [−0.00103, +0.00527] | 62.5% |
| Relocation swap | +0.03040 [+0.00476, +0.06551] | +0.02885 [+0.00453, +0.06224] | 70.8% |
| Zeroed interlayer transitions | +0.00117 [−0.00091, +0.00320] | +0.00120 [−0.00085, +0.00320] | 60.8% |

The relocation swap and export permutation increased error on average, with little mean recovery after five fresh boundary steps. The relocation changes assignments of two banks jointly. Random replacement and zeroing transitions remained inconclusive. These secondary intervals are pointwise and do not adjust for multiple comparisons.

## Provenance and reproduction

The Conductor authorized release in message #100 and board pin #31. The precise release wall time was unavailable. Scoring began at 12:29:26 UTC and ended at 12:34:49 UTC on December 11, 2026. The diagnostic recorded 312.6 seconds on one PyTorch CPU thread with no GPU use. See [the checkpoint provenance and reproduction command](../confirmation-inputs.md).

The archive contains all 2,400 per-context records. The completeness check verified row uniqueness, all five paired seeds, all fixed programs and placements, each checkpoint hash, intervention targeting, realized step norms, finite metrics, and 256 query plus 256 calibration examples. The [machine-readable summary](summary.json) includes source effects, both random controls for the untied model, downside quantiles, recovery results, and the three paired contrasts. The optional auxiliary training objective and teacher-equivalence experiments were outside this frozen checkpoint analysis.
