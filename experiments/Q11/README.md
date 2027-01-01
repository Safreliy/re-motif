# Q11 · Training with local weight compositions

The same Transformer was trained under three policies. The `private` arm composes MLP weight pairs throughout training. Two local tables of 16 two-dimensional vectors serve each group of four rows. The two entries selected by discrete addresses are summed and transformed by a learned (2 × 2) matrix. The `scalar` arm uses scalar quantization-aware training. The `postvq` arm trains dense weights for the first 75% of the budget and then switches to the same local composition format as `private`. The switch reinitializes AdamW. All exported models in the main comparison occupy 5,479,167 bytes, including unmodified parts of the model and tokenizer metadata.

## Test protocol and outcomes

| GPU time | Terminal PPL, compositions | Scalar QAT | Dense → VQ | Paired seeds |
|---:|---:|---:|---:|---:|
| 300 s | 335.31 | 345.32 | 345.63 | 3 |
| 600 s | 367.32 | 387.31 | 380.76 | 3 |
| 1,200 s | 405.28 | 426.48 | 419.88 | 5 |
| 2,400 s | 439.08 | 475.46 | 445.60 | 3 |

PPL is computed from summed loss per original token on 128 disjoint articles from the training release of WikiText-103. The panel was held out of Q11 training and checkpoint selection. Similarity filtering is heuristic, and the panel is internal to this study. The five 1,200-second runs beat both controls in every pair. Terminal PPL was 3.48% lower than dense → VQ. The one-sided paired sign-randomization test with Holm correction gives (p=0.0625) for each contrast. At 2,400 s the 1.46% gain over late VQ has a crossed interval of [−0.81%, +3.43%]. Selection from the 80%, 90% and 100% checkpoints by a separate development panel gives a descriptive gain of 2.43% over late VQ.

The equal-token arm is a separate development diagnostic covering two seeds and 8,192 updates. Each triplet has one common batch-order hash and about 63 million starts of source tokens. Geometric-mean PPL is 225.10, 222.19 and 222.05 for compositions, scalar and late VQ, respectively. Individual winner varies by seed. The long wall-clock runs repeatedly process the same pool of 445 documents. Composition PPL grows from 335 to 439 as the duration increases from 300 to 2,400 s. The wall-clock result alone cannot identify a data-efficiency gain.

In one development-only run, freezing only the codebook changed PPL from 229.24 to 222.58. Freezing only the addresses increased PPL to 324.87. The local transformation learns in every case. The shared-bank extension reused live vectors across groups and reduced total file size by 24,704–26,880 bytes. It did not pass the preset 0.5% non-inferiority margin. A Qwen3-0.6B quantization repair improved mean PPL by 0.32% at an incremental 84,216 bytes on an internal panel used in previous work. The registered target was 1%.

## Files and verification

- [metrics.json](metrics.json) contains all 42 aggregate results in the main A matrix, the six equal-token results, paired intervals, reports for B and C, and total queue utilization. Many rows can be recomputed entirely from this file. The original per-article records and sealed payloads are outside this compact archive.
- [code/pilot/causal.py](code/pilot/causal.py) implements the training representation, dense attention backbone and bit-level export and reload. [code/scratch/run.py](code/scratch/run.py) covers paired wall-clock training, control conversion and checkpoint selection. It reads the [job specification](code/scratch/jobs.json) and [configuration](code/pilot/a-32001.json). [code/bank/run.py](code/bank/run.py) contains the shared route controls.
- [code/scratch/analyze.py](code/scratch/analyze.py) and [code/bank/analyze.py](code/bank/analyze.py) document the original aggregation and test procedures. Historical reruns require the pinned token arrays, partition manifest and one-time evaluation artifacts. This archive contains aggregate results and runnable synthetic checks.

Install PyTorch and NumPy in a clean Python 3.11+ environment. From this directory, run:

```sh
python code/scratch/check_analysis.py
python code/bank/check_routes.py
python code/smoke.py
```

The Q11 main code trains from the directory containing its fit files `fit.i32` and `fit.offsets.json` and evaluates reserved articles using a panel manifest. The panel preparation script shows the vocabulary restriction, article filters and partitioning. For an independent recreation, regenerate and register inputs and their hashes before running. Use fresh training and evaluation documents for a confirming study. Training uses a CUDA GPU. The synthetic tests run on CPU.
