# Q12 · Learning local weight compositions and adapting Qwen3

This is an interim record from 2 January 2027. Stage A training and the Stage D structural study finished. The Qwen3 development fit finished. Qwen3 held evaluation and SQL execution results were pending when this snapshot was captured.

## Train the weights as compositions

Each group of four FFN rows has two tables of 16 two-dimensional vectors. To reconstruct a pair of weights, the model reads one vector from each table, sums the vectors and applies a learned map of size 2 × 2. Early composition uses this representation from the first step. Late VQ trains the FFN in floating point for 75% of the budget, then switches to the same representation. The scalar QAT control uses the same exported model size.

Across 12 paired starts on the expanded WikiText-103 corpus, late VQ had lower average development NLL at every reported budget. Each model occupied 5,479,167 bytes on disk. NLL below is in nats per original target token.

| Training budget | Early composition | Late VQ | Scalar QAT | Early wins over late |
|---|---:|---:|---:|---:|
| 2,048 updates | 6.17346 | 6.15732 | 6.17209 | 2/12 |
| 8,192 updates | 5.40990 | 5.36625 | — | 0/12 |
| 32,768 updates | 5.10306 | 5.08570 | — | 0/12 |
| 34 s | 6.26370 | 6.12360 | 6.15227 | 0/12 |
| 136 s | 5.43179 | 5.34555 | 5.40230 | 0/12 |
| 544 s | 5.16099 | 5.10841 | 5.07474 | 0/12 |

The development panel contains 49 articles and 242,593 targets. The 196 training jobs, including control jobs, used 44,210 s of executor time before adaptation, recovery and optimizer pilots. Active time includes conversion for late VQ and excludes queue waits. The first 544 s triplet encountered a change in GPU load between arms. Across the remaining 11 seeds the early and late averages are 5.11094 and 5.07238. These are descriptive development results. The favorable equal-time result in [Q11](../Q11/README.md) did not replicate here.

An additional 2,048-update GPU pilot compared H123, an optimizer that combines scaled address steps, neighborhood selection and state correction after a bank change, against ordinary early composition on four development seeds. H123 averaged 6.42829 nats per token versus 6.1736 for early composition and took about 48.73 s versus 35.84 s. The longer optimizer pilot was still in progress.

## Adapt Qwen3 by changing addresses

The GPU experiment froze Qwen3-0.6B and overlaid quantized blocks on selected gate and up rows of layers 16, 22 and 27. In the address arm the base vectors and scales stayed frozen, and the export stores new addresses. The comparable LoRA arm updates low-rank factors on the same VQ base and projections.

| Run at about 60 s of optimizer work | PostgreSQL SQL dev NLL | PostgreSQL Ops dev NLL | Patched bytes | Total arm time |
|---|---:|---:|---:|---:|
| Frozen BF16 | 3.30967 | 3.31181 | — | — |
| Frozen VQ | 3.82568 | 3.75199 | — | — |
| VQ + addresses | 3.15860 | 3.16675 | 147,554 | 63.92 s |
| VQ + LoRA | 3.20735 | 3.21841 | 147,042 | 63.63 s |
| BF16 + LoRA | 3.07318 | 3.14310 | 147,042 | 63.59 s |

Address tuning reduced perplexity versus VQ + LoRA by 4.76% on SQL and 5.03% on Ops. These are language-model losses on a development split with one seed. The baseline differs by 512 patch bytes and 0.29 s of arm time. The test retained the 1,503,300,328-byte parent model and added a 740,450-byte VQ overlay. The assembled deployment needs the full parent. Address tuning used 37.75 MB of optimizer state versus 0.59 MB for LoRA. [S20](../S20/README.md) observed a LoRA advantage in its separate Qwen3 held evaluation. Neither comparison establishes functional SQL accuracy.

## Share the bank physically

Across two development seeds, two groups sharing a single physical dictionary reduced the file size from 5,479,217 to 5,282,993 bytes. Mean NLL was lower by 0.01269 nats per token than separately learned dictionary copies from the same initial forward pass. Freezing the addresses while the other trainable parameters still learned increased NLL by 0.52209. Holding the bank and map fixed while learning addresses and other parameters produced mixed effects. These controls isolate useful mechanisms on small models and a development panel.

## Availability of the primary PG Ops evaluation

All 40 adaptation jobs finished fitting. A worker retry removed the temporary copy of 235 distinct Stage A exports and 212 Stage B patch objects after the original copies had been pruned. The primary comparison required 12 complete seed pairs. Recovery of seed 12001 yielded four verified files out of six. Early and late bases and both address patches matched the original SHA-256. Both terminal low-rank patches produced different bytes even with the original fit command. The recovery cost 87.687 s of executor time across both procedures. The remaining eleven pairs were not replayed, leaving zero complete primary pairs. The primary held effect is recorded as missing.

## Reproduce the reported comparisons

Run `python -B experiments/Q12/verify.py` from the repository root to recompute the published headline figures from [Q12](metrics.json) and [S20](../S20/metrics.json) numeric aggregates. Run `python -B experiments/Q12/code/qwen/check_cpu.py` with PyTorch for synthetic forward parity, gradient, export and reload checks. Start with [the trainer](code/scratch/q12a.py), [the address and low-rank codec](code/adapt/patch.py) or [the Qwen3 overlays](code/qwen/mount.py). The CLI argument lists are available with `--help`. Training requires the corresponding pinned model and prepared train and development inputs. No checkpoints or input texts are included.
