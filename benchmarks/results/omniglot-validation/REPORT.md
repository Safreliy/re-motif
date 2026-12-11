# Omniglot CPU validation pilot

The coherent open library showed no validation advantage over the budget-matched compact MLP. On unseen validation alphabets and reserved placement IDs, the coherent library's mean error AUC was 0.8075. The compact MLP scored 0.7924, a 1.9% relative increase in error for the coherent library. The paired 95% bootstrap interval for coherent minus compact was −0.0176 to +0.0523. Compact had the lowest validation AUC among the comparators with similar total and active adaptation parameter counts.

| Method | Error AUC ↓ | Seed 101 / 102 / 103 | Coherent − method, 95% interval | Accuracy at 20 ↑ | Unique / adapted parameters | Forward affine MACs per image | Median train seconds |
|---|---:|---|---|---:|---:|---:|---:|
| Coherent open | 0.8075 | 0.7952 / 0.7956 / 0.8317 | reference | 21.2% | 5,869 / 2,560 | 11,556 | 28.4 |
| Independent stages | 0.8129 | 0.8216 / 0.7984 / 0.8189 | [−0.0267, +0.0163] | 19.5% | 5,869 / 2,560 | 11,556 | 34.5 |
| Closed | 0.8040 | 0.8056 / 0.8065 / 0.8000 | [−0.0202, +0.0323] | 20.1% | 5,869 / 2,560 | 11,556 | 19.4 |
| Untied DAG | 0.7981 | 0.8016 / 0.8024 / 0.7903 | [−0.0171, +0.0481] | 21.2% | 10,157 / 2,560 | 11,556 | 27.5 |
| Compact MLP | 0.7924 | 0.7871 / 0.8032 / 0.7868 | [−0.0176, +0.0523] | 21.7% | 5,827 / 2,560 | 5,676 | 7.7 |
| Adaptable head | 0.4451 | 0.4525 / 0.4328 / 0.4500 | [+0.3266, +0.4110] | 71.4% | 985 / 985 | 980 | 2.0 |
| Prototypes | 0.2927 | 0.2927 / 0.2927 / 0.2927 | [+0.4735, +0.5751] | 70.7% | 0 / 0 | distance scoring | 0.0 |

AUC integrates classification error at 0, 1, 5, 10 and 20 steps. The bootstrap resamples training seeds, alphabets and episodes within alphabets while preserving paired observations. There were three trained seeds per learned method and 60 shared validation episodes, so the intervals describe pilot uncertainty. Prototype runs repeat the same deterministic reference across seeds. The chance error for five classes is 0.8.

The four library variants used about 1.56 billion training forward affine MACs each across their three runs. Compact used 0.766 billion and the head used 0.132 billion. All learned methods ran 300 outer updates per seed with one 25-image support set and one 75-image query set per update, three support forwards per update, and one query forward. Runs were queued with up to five concurrent one-thread CPU processes. Peak RSS ranged from 249 MiB for prototypes to 349 MiB for learned methods. These runtimes include contention. GPU use was zero. The head and prototype advantages show that the fixed image features contain discriminative information. Within this configuration, the architectural comparisons remain close to chance and do not establish an advantage for either coherent stage sharing or intermediate ports.

The validation pilot held learning rates and update count fixed without an architecture search. The four-channel input projection of the library and compact controls may limit adaptation on image features. The head and prototype references operate on all 196 features. The learned models use MSE on one-hot targets through the shared meta-training API. This comparison measures the fixed feature-space subprotocol. Omniglot test evaluation and five-seed confirmation remain gated. CLRS uses a separate task metric and produced no empirical performance result in this pilot.

Each run directory includes the actual configuration, full per-episode adaptation curves, timing and resource accounting, and a checkpoint. The prototype checkpoints contain the deterministic baseline configuration. Two manifest hashes appear in the logs because the CLRS checksum and iteration count were filled in during the pilot. The Omniglot protocol and runner were identical across these runs. Checkpoint packaging converted the serialized PyTorch version type to a plain string for restricted loading. No model tensors changed.

Post-pilot placement audit found that all closed pilot layouts canonicalize to a single four-occurrence chain. The closed pilot comparison measures held-out alphabet transfer within that graph family. The staged main manifest repairs placement identity independently for open and closed layouts and preserves this pilot in full.
