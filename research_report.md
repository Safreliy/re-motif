# Learning a library of open neural subgraphs

Coherent sharing improved held-out adaptation over independent sharing of the same stages. It failed the primary comparison against a compact meta-learned network and showed no advantage over closed modules or the untied DAG. The tested family uses small fixed graphs with shared two-transition subgraphs, hidden synthetic programs, and support-only boundary adaptation.

## Planned Level I results

The primary endpoint was independently calibrated query MSE integrated over log(1 + adaptation steps), with checkpoints 0, 1, 5, 10 and 20 and support size 32. The final design crosses 128 previously unseen sampled programs, three unseen executable wiring patterns and five independently trained seeds. Every method scored the same 1,920 episode trajectories. Coherent open mean AUC was **1.14390**.

| Control | Mean AUC | Control minus open AUC | Relative AUC improvement of open, 95% interval | Seeds favoring open |
| --- | ---: | ---: | ---: | ---: |
| Compact, validation-selected | 1.12285 | −0.02105 | −1.87% [−3.02%, −0.79%] | 0/5 |
| Closed modules | 1.13959 | −0.00432 | −0.38% [−0.94%, −0.0064%] | 0/5 |
| Independent stages | 1.19049 | +0.04659 | +3.91% [+0.73%, +8.29%] | 5/5 |
| Untied same DAG | 1.14121 | −0.00269 | −0.24% [−0.64%, +0.11%] | 0/5 |

The locked analysis used 10,000 crossed bootstrap draws over seeds and programs, conditioning on the fixed placements. Omitting any one seed left all four point-estimate directions unchanged. Secondary contrast intervals are pointwise. Exact per-seed and leave-one-out effects are in the [paired analysis](artifacts/runs/level1_definitive/analysis).

- **H1 was not supported.** The observed effect was in the adverse direction at every seed and missed the predeclared 10% improvement threshold. The untied-DAG contrast is inconclusive at the observed small effect size.
- **H2 was not supported.** The tested closed implementation was slightly better. Both interfaces had the same counts of active matrix scalars and fast logits. Closed had 12 identifiable routing directions versus 8 for open, with encoder shortcuts and different path lengths, so this comparison measures the tested interface bundles.
- **H3 was supported within Level I.** Coherent sharing improved over randomized independent stage assignments at identical bank sizes and stage multiplicities. The per-seed advantage ranged from 0.50% to 8.26%. This supports coherent assignment relative to this particular control on the tested synthetic family.
- **H5 missed its compression threshold.** Tying lowered adapted model size by 35.2% versus the untied DAG, with a paired relative AUC difference small enough to fit the 5% quality margin. The proposal required a twofold reduction in full parameter count.

The 15-cell secondary grid crossed support sizes 8, 32 and 128 with the four known/new program and placement combinations and a longer-depth held-out program condition. Independent replay verified all 129,600 trajectories, the frozen checkpoint provenance and byte-identical primary CSVs. Coherent mean AUC was lower than independent stages in all 15 cells and higher than compact, closed and untied in all 15. These correlated cell means are descriptive. The grid used 1,890.85 summed GPU worker-seconds over a 915.72-second elapsed scoring span, with 3,240,000 episode-forward calls in 202,500 grouped dispatches. [Secondary archive](artifacts/runs/level1_secondary/summary.json)

## H4 and intervention diagnostics

A frozen, equal-parameter-norm support-gradient edit to bank 1 reduced source query NMSE by 0.003713 [0.002110, 0.005545] across 240 contexts, with 21.3% of source contexts worsening. Its paired target effect was +0.000765 ΔNMSE [−0.000245, +0.002356]. A positive change indicates worsening. The target worsened in 52.1% of contexts, with a 90th percentile increase of 0.003268 and a worst increase of 0.034882. The target contrast intervals against random pairings, an equal-norm random direction, and untied weights all span zero. The coherent edit reached two occurrences while the untied edit reached one. H4 therefore has a demonstrated source benefit and no demonstrated target benefit.

Separate interventions showed sensitivity to relocation and exported-channel permutation. After five fresh boundary adaptation steps, mean increases were +0.02885 [0.00453, 0.06224] for relocation and +0.00558 [0.00050, 0.01138] for export permutation. Random replacement and zeroed transitions were inconclusive. These secondary pointwise results measure sensitivity to interventions. The auxiliary transfer-training objective and teacher-equivalence experiments are outside the completed checkpoint diagnostics. See the [H4 provenance and raw data](diagnostics/results/level1-test/README.md).

## Independent-family confirmation

The two external studies used separate frozen protocols and metrics. Positive differences below mean higher coherent-open error for the AUC rows and higher coherent-open accuracy for the official row.

| Endpoint | Coherent | Compact | Coherent minus compact, 95% interval |
| --- | ---: | ---: | ---: |
| Omniglot 5-way 5-shot error AUC | 0.76611 | 0.79804 | −0.03194 [−0.04715, −0.01689] |
| CLRS custom held-out binary-search error AUC | 0.94063 | 0.95739 | −0.01676 [−0.04958, +0.00013] |
| CLRS official minimum length-64 accuracy | 35.08% | 57.57% | −22.49 points [−32.78, −13.79] |

**Omniglot.** Coherent improved on the preselected compact model by 4.0% relative across 120 paired episodes from 20 held-out alphabets and five training seeds. Head-only adaptation (0.53570 AUC) and prototypes (0.40256) had substantially lower error, with coherent-minus-control intervals [+0.20341, +0.26004] and [+0.32622, +0.40241], respectively. Both use all 196 fixed input features. The structural models compress those features to four channels. Coherent used 26,976 affine MACs per image versus 9,888 for compact. The structural models adapted 5,632 parameters each. The coherent–independent and coherent–untied intervals span zero. This result supports the external compact contrast for one fixed-feature Omniglot subset of Meta-Dataset. The second real-data domain remains untested. [Omniglot report and raw runs](benchmarks/results/omniglot-main-test/REPORT.md)

**CLRS.** The custom contrast spans zero and evaluates one held-out algorithm on 12 paired episodes over five training seeds. Uniform node guesses at length 16 have error 0.9375. Binary search adds a graph-level target feature absent from both source tasks, so the episode shift combines new algorithm, placement and input fields. The official zero-update task accuracies use length-64 test trajectories, a fixed placement and the official MASK_ONE metric. They assess source-task length extrapolation.

| Method | Official minimum accuracy | Official quickselect accuracy | Custom binary-search error AUC |
| --- | ---: | ---: | ---: |
| Coherent open | 35.08% | 0.020% | 0.94063 |
| Independent stages | 41.15% | 0.029% | 0.94089 |
| Closed modules | 0.00% | 0.000% | 0.91490 |
| Untied DAG | 56.09% | 0.000% | 0.95963 |
| Compact | 57.57% | 0.000% | 0.95739 |

Quickselect essentially failed in all methods. The official scores apply to the two-source, four-iteration subset. The near-chance custom result and unfavorable official minimum comparison do not support a general algorithmic transfer advantage. The favorable Omniglot contrast cannot recover the missed synthetic H1 threshold. [CLRS report and raw runs](benchmarks/results/clrs-test/REPORT.md)

Held-out Omniglot used about 62.36 billion forward affine MACs and 1,452 summed CPU-run seconds. CLRS used about 1.158 trillion forward affine MACs and 1,700 summed CPU-run seconds. These figures exclude derivative work and use summed run times across concurrent workers.

Independent replay of `58f970d` reproduced both external summary files, all raw AUC calculations, and resource totals. Omniglot’s 35 logged evaluations used the same authorized manifest and unchanged evaluation source across the recorded launch revisions. Trained arms reference checkpoints already present in the staged validation archive. CLRS’s 25 logged evaluations match the frozen checkpoint digests and validation-selected control. The official placement was finalized at `841e5e1` before held-out extraction. The external authorization records refer to permission to evaluate. The synthetic H1 criterion remained unmet. [External reproduction commands](benchmarks/README.md)

## Budget, deviations and reproducibility

| Method | Stored parameters | Parameters after adaptation | Fast scalars | Affine MACs per example |
| --- | ---: | ---: | ---: | ---: |
| Coherent open | 2,706 | 4,118 | 1,808 | 5,952 |
| Independent stages | 2,706 | 4,118 | 1,808 | 5,952 |
| Closed modules | 2,634 | 4,118 | 1,808 | 5,952 |
| Untied same DAG | 4,946 | 6,358 | 1,808 | 5,952 |
| Compact | 2,701 | 4,129 | 1,806 | 4,042 |

Affine MACs exclude routing, nonlinearities and backward. The RTX 5070 Ti logged 609.32 GPU wall-seconds for 30 validation runs, 518.41 for 25 confirmation runs, and 143.98 for primary scoring. Peak allocated memory was 89.06 MiB in training and 72.74 MiB in primary scoring. H4 used 312.62 seconds on one CPU thread. These totals exclude orchestration and separately logged preliminary and secondary runs. [Resource ledger](artifacts/runs/level1_definitive/cost.json)

The final Level I benchmark used four banks, eight occurrences and hidden width 16. The placement split was repaired before selection after an independent audit found duplicated executable graphs. The repaired benchmark tests rewiring at fixed occurrence coordinates. The ordinary program split samples new programs in the same depth range. It has a separately audited probe-distance check and a held-out longer-depth set. It provides limited evidence about novelty of compositions because it does not enforce an explicitly held-out composition design. The unstabilized pilot failed numerically. All five definitive methods then used support-derived target scaling and the same outer gradient clipping and validation grid. Scoring restored raw query-MSE units before computing the calibrated AUC.

Independent replay verified the frozen selection, checkpoint, run and analysis hashes, all 48,000 primary metric rows, identical episode scales and calibration across methods, and all locked intervals. Held-out Level I scoring started at 12:29:38 UTC after the 12:23:38 freeze and recorded release. The H4 replay verified unique raw rows, linked checkpoint hashes, realized norms, normalized deltas and every published summary and interval. [Independent protocol audit](protocol_audit.md) · [Source and provenance audit](level1_source_review.md)

The Conductor verified a clean merge of member tips in join order, with runner tip `46d7723`. The merged checkout passed 33 tests with five CUDA-only skips, and the Level I data check validated five models on eight placements. The earlier CUDA deployment passed 26 tests.

Use the [experiment commands](experiments/README.md), [frozen Level I manifest](artifacts/runs/level1_definitive/freeze.json), and [primary episode CSV](artifacts/runs/level1_definitive/primary.csv) to replay the analysis and locate the registered checkpoints and logs. The locked command for the primary interval is:

```sh
python analyze_paired.py artifacts/runs/level1_definitive/primary.csv \
  --open-method coherent_open --control compact --variance-floor 1e-6
```
