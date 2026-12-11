# Omniglot held-out 5-way 5-shot subprotocol

On held-out alphabets and placements, coherent open sharing reduced error AUC by **4.0% relative to the frozen compact control**. Mean AUC was 0.76611 versus 0.79804. The paired difference was −0.03194, with a 95% interval of [−0.04715, −0.01689]. This supports the direction of the predeclared external contrast for this feature-space configuration. The linear head and prototype classifier achieved substantially lower error AUC.

| Variant | Mean error AUC ↓ | AUC by seed 201–205 | Coherent minus variant, 95% CI | Accuracy at 20 ↑ | Cross-entropy at 20 ↓ |
|---|---:|---|---|---:|---:|
| Coherent | 0.76611 | 0.78762 / 0.74272 / 0.75845 / 0.78394 / 0.75782 | reference | 27.28% | 1.58755 |
| Compact | 0.79804 | 0.80665 / 0.78103 / 0.79855 / 0.80623 / 0.79774 | [−0.04715, −0.01689] | 20.23% | 1.60939 |
| Independent stages | 0.77522 | 0.78072 / 0.76847 / 0.77462 / 0.78594 / 0.76635 | [−0.02210, +0.00217] | 26.03% | 1.58965 |
| Closed | 0.80031 | 0.80000 / 0.80000 / 0.80151 / 0.80000 / 0.80003 | [−0.05267, −0.01805] | 19.78% | 1.60965 |
| Untied DAG | 0.76480 | 0.78179 / 0.75539 / 0.78226 / 0.78183 / 0.72272 | [−0.01935, +0.02277] | 27.92% | 1.58526 |
| Adaptable head | 0.53570 | 0.54155 / 0.53121 / 0.53512 / 0.53720 / 0.53341 | [+0.20341, +0.26004] | 60.33% | 1.42204 |
| Prototypes | 0.40256 | 0.40256 / 0.40256 / 0.40256 / 0.40256 / 0.40256 | [+0.32622, +0.40241] | 59.74% | 1.08651 |

The secondary contrast with closed was favorable. The independent-stage interval includes zero, so the test provides insufficient evidence that coherent joint assignments improve on stage-wise sharing. The untied comparison also remains inconclusive. Both the head and prototype operate directly on all 196 fixed features. The five structural controls process them through the shared four-channel input projection.

The [frozen manifest](../../omniglot_main.json) fixed the selected contrast, settings, split-specific placements and five training seeds before test. The 35 runs reused every checkpoint from [main validation](../omniglot-main-validation/REPORT.md) and paired the exact same 120 episodes from 20 held-out alphabets across methods and seeds. Every episode has five classes, 25 support drawings and 75 disjoint queries. AUC integrates classification error over log(1+steps) at 0, 1, 5, 10 and 20 steps. The paired bootstrap resamples seeds, alphabets and episodes within alphabets. The original [pilot matrix](../omniglot-validation/REPORT.md) and all test curves remain available. This fixed-shot single-alphabet setting is a selected Meta-Dataset subprotocol.

The structural variants adapted 5,632 active parameters each. Coherent, independent and closed stored 10,217 parameters, compact stored 10,138, and untied stored 23,081. The adaptable head stored and adapted 985. Coherent used 26,976 forward affine MACs per image, 2.73 times compact's 9,888. Held-out runs used 62.36 billion forward affine MACs in total, excluding distance scoring, preprocessing and derivative work. Summed per-run wall time was 1,452 seconds with two concurrent CPU workers, peak RSS was 277 MiB, and GPU use was zero.
