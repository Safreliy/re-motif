# Frozen Omniglot comparison on validation

The coherent library had lower mean error AUC than the validation-selected compact comparator, 0.7692 versus 0.7982, a 3.6% relative reduction. The paired 95% interval was −0.0561 to +0.0014, leaving the primary contrast inconclusive. The adaptable linear head and prototypes achieved substantially lower AUC. The held-out Omniglot test archive was unopened, and these results provide no independent-family test confirmation.

| Method | Error AUC ↓ | AUC in seed order 201–205 | Coherent minus method, 95% interval | Accuracy at 20 ↑ | Unique / adapted parameters | Forward affine MACs per image |
|---|---:|---|---|---:|---:|---:|
| Coherent open | 0.7692 | 0.7951 / 0.7432 / 0.7675 / 0.7904 / 0.7501 | reference | 27.3% | 10,217 / 5,632 | 26,976 |
| Compact | 0.7982 | 0.7886 / 0.8028 / 0.7941 / 0.7983 / 0.8070 | [−0.0561, +0.0014] | 20.2% | 10,138 / 5,632 | 9,888 |
| Independent stages | 0.7756 | 0.7785 / 0.7695 / 0.7704 / 0.7858 / 0.7739 | [−0.0250, +0.0111] | 26.1% | 10,217 / 5,632 | 26,976 |
| Closed | 0.7990 | 0.8000 / 0.7997 / 0.7933 / 0.7999 / 0.8022 | [−0.0526, −0.0095] | 20.0% | 10,217 / 5,632 | 26,976 |
| Untied DAG | 0.7669 | 0.7695 / 0.7775 / 0.7906 / 0.7579 / 0.7389 | [−0.0236, +0.0277] | 27.8% | 23,081 / 5,632 | 26,976 |
| Adaptable head | 0.4440 | 0.4502 / 0.4395 / 0.4449 / 0.4386 / 0.4465 | [+0.2813, +0.3699] | 71.2% | 985 / 985 | 980 |
| Prototypes | 0.2867 | 0.2867 / 0.2867 / 0.2867 / 0.2867 / 0.2867 | [+0.4359, +0.5347] | 71.3% | 0 / 0 | distance scoring |

The coherent-versus-closed estimate is favorable on validation. The coherent-versus-independent and coherent-versus-untied intervals include zero. These secondary comparisons are exploratory. The coherent library used about 2.73 times the compact model's forward affine MACs per evaluated image, while both adapted 5,632 active parameters. The head and prototype classifiers operate directly in the 196-dimensional feature space.

Each learned variant used five seeds with 300 outer updates, three support adaptation steps per update, and one query forward per update. Evaluation paired the same 120 episodes across all variants and seeds using log-step AUC at 0, 1, 5, 10 and 20 steps and retained accuracy and cross-entropy. The bootstrap resampled seeds and alphabet/episode clusters while maintaining pairing. The prototype is deterministic across seeds. All repaired open and closed graph families are structurally disjoint across train, validation and test. This cohort differs from the original pilot in architecture size, placement family, seed count and evaluation episode count.

There were 26.72 billion training forward affine MACs across all 35 runs. Summed per-run training elapsed time was 679 seconds and summed total elapsed time was 1,723 seconds, with up to two concurrent CPU workers. Peak RSS was at most 352 MiB per worker. The MAC estimate excludes backpropagation, image preprocessing, and nonlinear operations. GPU use was zero.

The [frozen manifest](../../omniglot_main.json) selected compact and fixed settings before this cohort. All 35 configuration files, raw paired curves, training logs for learned models, resource files, loadable checkpoints and the machine-readable summary accompany this report. The [original pilot](../omniglot-validation/REPORT.md) remains available with its full provenance.
