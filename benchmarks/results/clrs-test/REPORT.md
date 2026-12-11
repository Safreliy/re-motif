# CLRS held-out results

Coherent open sharing underperformed compact on the official length-64 minimum test, with 35.08% versus 57.57% accuracy. On the separate author-defined binary-search adaptation test, coherent had lower mean error AUC, 0.94063 versus 0.95739, with a paired 95% interval of [−0.04958, +0.00013] for the difference. This comparison is inconclusive, and all binary-search error AUCs were high.

## Official source-task length extrapolation

| Variant | Minimum accuracy ↑ | Coherent minus variant, 95% CI | Quickselect accuracy ↑ |
|---|---:|---|---:|
| Coherent | 0.35078 | reference | 0.00020 |
| Independent | 0.41152 | [−0.23857, +0.04385] | 0.00029 |
| Closed | 0.00000 | [+0.14540, +0.58711] | 0.00000 |
| Untied | 0.56094 | [−0.47188, +0.03624] | 0.00000 |
| Compact | 0.57568 | [−0.32784, −0.13789] | 0.00000 |

The official columns use the pinned test trajectories and official MASK_ONE accuracy, with 2,048 length-64 trajectories per source algorithm and zero boundary updates. Evaluation uses the same fixed placement as length-16 source validation. This is an official split and metric evaluation of the limited two-source four-iteration model. Quickselect was already near zero on source validation, and the test preserves that failure.

## Author-defined held-out algorithm and placement adaptation

| Variant | Binary-search error AUC ↓ | Coherent minus variant, 95% CI |
|---|---:|---|
| Coherent | 0.94063 | reference |
| Independent | 0.94089 | [−0.00117, 0.00000] |
| Closed | 0.91490 | [−0.02762, +0.07639] |
| Untied | 0.95963 | [−0.05227, −0.00079] |
| Compact | 0.95739 | [−0.04958, +0.00013] |

The custom endpoint draws 12 paired episodes from the binary-search official validation file at length 16, which was reserved as the held-out algorithm pool. Each episode uses 32 support and 128 disjoint query trajectories on held-out placements. Test-time updates adapt the active boundary only. AUC integrates error at steps 0, 1, 5, 10 and 20 over log(1+steps). Binary search introduces a graph-level target feature absent from both source algorithms, so this endpoint includes an input-field shift. Uniform node guesses would have error 0.9375. Interval estimates resample the five training seeds and the paired examples or episodes and are conditional on the evaluated algorithms.

The [source validation report](../clrs-validation/REPORT.md) and [checkpoint freeze](../../clrs_test_freeze.json) document compact selection before test access. Both endpoints reuse all 25 validated checkpoints and report every variant. Each structural model adapts 5,632 parameters. The test incurred 1.158 trillion forward affine MACs, excluding derivative and nonlinear work, with 1,700 seconds summed run elapsed time across up to four CPU workers and peak RSS of 273 MiB. GPU use was zero. Exact per-seed scores, official correctness arrays, custom trajectories and resource logs are preserved.
