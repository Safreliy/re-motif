# Q12 · Learning local weight compositions and adapting Qwen3

GPU training and the single held scoring pass finished on 2 January 2027. This record uses the sealed numerical receipts checked by the GPU operator. The independent CPU audit reproduced five intervals for A, all 30 paired intervals for C, seven contrasts for D and both pilot summaries. It used the sealed records. [Download the Russian HTML report](report.ru.html) for the detailed tables and limitations.

## Address adaptation on Qwen3-0.6B

The experiment froze Qwen3-0.6B and overlaid quantized blocks on six gate and up slices in layers 16, 22 and 27. The address arm held the bank vectors and scales fixed and exported new addresses. LoRA updated low-rank factors on the same VQ base and projections. Evaluation used one training seed and separately held PostgreSQL SQL, PostgreSQL Ops and Brown. After filtering overlaps, 252 SQL windows from four chapters, 290 Ops windows from four chapters and 111 Brown windows from 14 documents remained.

| Model | Adaptation budget | SQL NLL ↓ | Ops NLL ↓ | Brown NLL ↓ | Pooled PPL ↓ |
|---|---|---:|---:|---:|---:|
| Frozen BF16 | — | 3.10588 | 3.44061 | 4.32973 | 31.89887 |
| Frozen VQ | — | 3.58290 | 3.92459 | 5.08923 | 54.09279 |
| VQ + addresses | 32,768 targets | 3.02004 | 3.40139 | 4.67581 | 32.16427 |
| VQ + LoRA | 32,768 targets | 3.05056 | 3.42822 | 4.66074 | 32.85111 |
| BF16 + LoRA | 32,768 targets | 2.90703 | 3.28378 | 4.33609 | 27.58480 |
| VQ + addresses | 60 s of training | 2.93066 | 3.32889 | 4.67364 | 30.07801 |
| VQ + LoRA | 60 s of training | 2.99919 | 3.38815 | 4.72182 | 31.96854 |
| BF16 + LoRA | 60 s of training | 2.89284 | 3.27778 | 4.46209 | 27.95351 |

NLL is in nats per target token. Pooled PPL weights the three evaluated domains by their 83,584 target tokens. PostgreSQL accounts for 83% of that mixture. Brown provides a separate check of general-text retention.

| LoRA minus addresses on the VQ base | SQL | Ops | Brown |
|---|---:|---:|---:|
| Same target count | +0.03051 [0.02234, 0.04090] | +0.02683 [0.01537, 0.04428] | −0.01507 [−0.03956, 0.00959] |
| Same training time | +0.06853 [0.06083, 0.07682] | +0.05927 [0.05303, 0.06991] | +0.04818 [0.02843, 0.06795] |

At matched training time, address tuning reduced PPL relative to VQ + LoRA by 6.62% on SQL, 5.75% on Ops and 4.70% on Brown. Pooled PPL fell by 5.91%. On Brown its PPL was 107.09 versus 75.92 for frozen BF16, a 41.0% increase. BF16 + LoRA also had lower absolute loss on all three panels. The intervals use paired groups and are conditional on a single training seed. The separate [S20](../S20/README.md) Qwen3 test found that LoRA led on short PostgreSQL held contexts.

| Adapter | Export size | Optimizer state | Active training | Total arm time |
|---|---:|---:|---:|---:|
| VQ + addresses | 147,554 B | 37,748,760 B | 60.031 s | 63.92 s |
| VQ + LoRA | 147,042 B | 587,824 B | 60.058 s | 63.63 s |
| BF16 + LoRA | 147,042 B | 587,824 B | 60.007 s | 63.59 s |

Each adapter passed the export, reload and disabled-forward checks. The address artifact was 512 B larger than LoRA and its full arm took 0.29 s longer. Deployment used the 1,503,300,328-byte parent and a 740,450-byte VQ overlay. These are adapter costs for partial model coverage. The three panels took 168.04 s to score on the RTX 5070 Ti.

### Functional SQL evaluation

The isolated scorer used eight tasks and two synthetic database fixtures per task. Both fixtures had to agree for a task to count. Frozen BF16 executed 6/8 tasks and returned equivalent results on 1/8. Frozen VQ executed 4/8 with equivalent results on 0/8. The third temporary PostgreSQL instance failed its required isolation probe and the scorer stopped. Every adapted arm therefore has a missing functional SQL result. Text prediction loss gives no measurement of SQL execution accuracy.

## Train the weights as compositions

Each group of four FFN rows uses two tables of 16 two-dimensional vectors. The decoder sums the two addressed vectors and applies a learned 2 × 2 map. Early composition uses that representation from the first step. Late VQ switches from floating-point FFN weights at 75% of the budget. Early composition, late VQ and scalar QAT export at 5,479,167 bytes per model.

All 36 terminal models from the 544 s comparison scored on 144 held WikiText-103 documents with 580,152 original targets. Every paired early model lost to both controls.

| 544 s held result | NLL, nats per original token | PPL |
|---|---:|---:|
| Early composition | 4.97611 | 144.91 |
| Late VQ | 4.92416 | 137.57 |
| Scalar QAT | 4.88961 | 132.90 |
| Early minus late | +0.05195 [0.03343, 0.08197] | — |
| Early minus scalar QAT | +0.08650 [0.03223, 0.18963] | — |

The first triplet encountered a change in GPU load and completed 4,881/5,466/34,508 updates across the three arms. The registered interval retains all pairs. In the other 11 pairs, mean early and late losses were 4.92584 and 4.88716. The earlier favorable equal-time result in [Q11](../Q11/README.md) did not replicate here.

Development records remain available for the other 160 models. At 32,768 updates the early and late means were 5.10306 and 5.08570, with late VQ winning all 12 pairs. The 196 training jobs including controls used 43,332.49 s of active time and 44,210.016 s of executor time. This accounting includes the late VQ conversion and excludes adaptation, recovery and the optimizer pilots.

## Optimizer and shared-bank controls

The geometry optimizer was tested on four paired development seeds. At 2,048 updates H2 and H123 increased NLL relative to ordinary early training by 0.09631 and 0.25474. At 8,192 updates the increases were 0.04123 [0.01073, 0.07174] and 0.23043 [0.20691, 0.25693]. H2 selects neighboring addresses. H123 also adapts the coordinate scale and transports optimizer state as the bank changes. The 26 completed jobs including smoke tests used 2,419.328 executor seconds. The equal-time optimizer comparison remained unrun.

Across two development seeds, physically sharing the bank reduced the file from 5,479,217 to 5,282,993 bytes and reduced NLL by 0.01269 relative to independently trained dictionary copies initialized with the same forward pass. Freezing the addresses while training other parameters increased NLL by 0.52209. Holding the bank fixed while training addresses and other parameters had mixed effects. The sharing comparison materialized dense weights during forward passes and measured no native inference speedup.

## Primary PG Ops comparison B

All 40 adaptation jobs finished fitting. A worker retry removed the temporary copy of 235 distinct base exports and 212 patch objects after the original copies were pruned. Recovery on one seed reconstructed both base files and both terminal address patches to their original SHA-256. The two low-rank terminal files diverged on re-execution. The two recovery procedures consumed 87.687 executor seconds. The original test had 12 planned pairs, and zero complete pairs were available for held evaluation. The primary effect remains missing. The Qwen3 result measures a different intervention on a different base.

## Code and verification

Run `python -B experiments/Q12/verify.py` from the repository root to recompute the figures using [the held aggregates](held_metrics.json) and [the development aggregates](metrics.json). Confidence intervals that depend on individual documents or chapters come from the sealed scoring summaries. The public verifier independently checks means, paired point estimates, coverage and missingness. Run `python -B experiments/Q12/code/qwen/check_cpu.py` with PyTorch for synthetic forward parity, gradient and patch round-trip checks.

The [training loop](code/scratch/q12a.py), [address and low-rank codec](code/adapt/patch.py) and [Qwen3 overlay](code/qwen/mount.py) provide the implementation. The [Qwen3 training entry point](code/qwen/experiment.py) takes the corresponding pinned model and prepared inputs. The repository contains aggregate metrics and no held text, generated queries or weights.
