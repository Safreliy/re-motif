# CLRS CPU source validation

The coherent variant was behind compact on source-task minimum. Official length-16 validation accuracy was 52.9% versus 75.7%, a paired difference of −22.9 percentage points with a 95% interval of −33.0 to −11.6 points. Custom minimum adaptation also favored compact. Quickselect remained near zero accuracy across the entire cohort. These failures apply to the limited four-iteration, two-source processor trained with nodewise MSE.

| Method | Official minimum accuracy ↑ | Official quickselect accuracy ↑ | Custom minimum error AUC ↓ | Custom quickselect error AUC ↓ |
|---|---:|---:|---:|---:|
| Coherent | 0.5288 | 0.0106 | 0.4770 | 0.9894 |
| Independent | 0.5806 | 0.0117 | 0.4046 | 0.9901 |
| Closed | 0.0001 | 0.0028 | 0.9222 | 0.9928 |
| Untied | 0.7725 | 0.0000 | 0.2825 | 1.0000 |
| Compact | 0.7574 | 0.0007 | 0.2435 | 0.9979 |

The official columns use the original validation splits and official MASK_ONE accuracy, with 2,048 trajectories per source algorithm and no boundary updates. The custom columns use six paired episodes per source algorithm on prescribed held-out placements, with 32 support and 128 query trajectories per episode. The custom AUC integrates error over log(1+steps), at 0, 1, 5, 10 and 20. The two protocols use the same source validation cache and differ in evaluation procedure. They answer different questions and are reported separately. The machine-readable summary contains all five seed means and paired intervals for each contrast. On minimum, the custom coherent-minus-compact interval was +0.1088 to +0.3449.

An exploratory check on the first 128 official quickselect validation trajectories found that the target key rank was 8 in every trajectory. Across the five seeds, coherent selected rank 0 on 325 of 640 predictions, compact on 481, and untied on 501. Closed selected rank 15 on 390. This documents an extreme-rank preference under the two-source configuration.

Compact was selected before held-out evaluation by averaging custom source-validation AUC across the two algorithms solely for comparator selection. Its score was 0.6207, followed by independent at 0.6973 and closed at 0.9575. All five arms remain in the held-out comparison. [The freeze](../../clrs_test_freeze.json) lists all 25 exact validation checkpoint digests.

The runs used 160 full-meta updates each, one support update per outer update and five paired seeds. The coherent, closed and independent models stored 9,469 unique parameters, compact stored 9,390 and untied stored 22,333. All five adapted exactly 5,632 active boundary parameters. Including the common four-iteration processor and decoder, forward affine costs per length-16 trajectory were 1,678,400 MACs for each library variant and 584,768 for compact. Across the 25 runs, training forward affine MACs totaled 373.68 billion. Summed training elapsed time was 1,357 seconds and summed run elapsed time was 2,045 seconds, with four concurrent CPU workers and zero GPU use. Peak RSS was at most 425 MiB per worker. Affine MACs exclude derivative work and nonlinear operations.
