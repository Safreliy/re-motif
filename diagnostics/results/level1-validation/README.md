# Level I H4 validation selection

The CPU diagnostic evaluated the three selected coherent-open validation checkpoints at seed 1103, 1129, and 1151, each from step 160 of deployment `e6f8f75` using inner learning rate 0.1. These are the checkpoints listed under coherent-open candidate 1 in the main validation selection. The repaired split SHA-256 is recorded in [the diagnostic freeze](../level1-validation-freeze.json), along with the checkpoint hashes and all 24 candidate scores. The runner and diagnostics completed with one CPU thread in 74.3 seconds, producing 1,728 candidate rows and 504 selected-control rows. Use the selection command in [the diagnostics README](../../README.md) with those three run directories to reproduce. The complete rows are stored as gzip-compressed JSONL in this directory.

The winning setting was bank 1, closest training placement by port-role distance, and one support-gradient step of norm 0.1 after five boundary steps. Mean absolute target NMSE after the step was 1.26647. All estimates below reuse the validation programs used to select the setting and are descriptive.

| Update | Mean target ΔNMSE | 95% bootstrap interval | Target contexts worsened | Worst ΔNMSE | Mean raw calibration RMS shift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Closest pairing, support gradient | −0.00919 | [−0.02697, 0.00046] | 27.8% | 0.14272 | 0.02623 |
| Random pairing, support gradient | −0.00619 | [−0.02183, 0.00350] | 38.9% | 0.14503 | 0.02672 |
| Closest pairing, random direction | −0.00014 | [−0.00093, 0.00026] | 48.6% | 0.00633 | 0.00135 |

The closest-pairing gradient also lowered source query NMSE by 0.00989 on average. The paired target contrast against random pairing was −0.00300 [−0.00722, −0.00041] and the contrast against random direction was −0.00905 [−0.02653, 0.00036]. The selected setting's absolute target improvement remains uncertain and more than a quarter of target contexts worsened.

| Intervention | Mean ΔNMSE with original boundary | Mean ΔNMSE after five boundary steps |
| --- | ---: | ---: |
| Permuted export ports | 0.03263 | 0.03072 |
| Random core | 0.04175 | 0.04112 |
| Relocation swap | 0.11151 | 0.10637 |
| Zeroed interlayer transitions | 0.01994 | 0.02000 |

All eight intervention intervals included zero, and mean recovery was small. The largest mean loss increase was for swapping bank assignments within a validation placement. The validation stage supplies the frozen settings and leaves H4 and shared-core dependence unresolved pending held-out coherent and untied confirmation.
