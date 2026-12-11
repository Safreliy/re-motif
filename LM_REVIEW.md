# Independent review of the byte LM comparison

## WikiText-2 raw

I checked the nine result JSON files against their JSONL histories and the three manifests (seeds 42–44). SHA-256 of the reviewed `train_lm.py` and `lm_models.py` matched the manifests. I recomputed BPB from reported cross-entropy in nats divided by ln 2. This checks the logs and implementation, without independently training the models.

| Model | Parameters | Mean validation BPB | Mean test BPB | Mean training seconds |
|---|---:|---:|---:|---:|
| Dense | 6,693,376 | 2.29108 | 2.32144 | 14.38 |
| 32 types | 6,699,520 | 2.20183 | 2.23451 | 23.52 |
| 8 types | 6,498,304 | 2.20063 | 2.23237 | 23.43 |

At 10,911,744 training targets each, the 32-type model beat dense on test for all three seeds. The mean paired difference was −0.08692 BPB (sample SD 0.01678). Against 8 types the differences were +0.03108, −0.01011 and −0.01454 BPB. Their mean of +0.00215 (SD 0.02516) gives little evidence for a benefit from enlarging the basis. These seeds vary initialization and example order on one corpus. The layout seed stays fixed.

**Time sensitivity.** At each dense run's final training time, linear interpolation of the other validation curves between steps 500 and 1,000 gives mean BPB of 2.5334 (32 types) and 2.5328 (8 types), versus 2.2911 measured for dense. Even at step 1,000, each 32-type run still had higher validation BPB than its completed dense counterpart. The interpolation spans nearly nine seconds and is approximate. The slower runs were still partway through their learning-rate schedules. Timing includes startup within the training loop, synchronizes CUDA at log points and excludes validation and test. Dense always ran first.

## Scope of the comparison

- The trainer verifies stream hashes and sizes, permutes nonoverlapping 256-target blocks once per epoch and passes the same order to every variant. Training indexes only the train stream. Adjacent blocks share a boundary byte as target then input. Causal attention and token-local FFNs prevent access to future targets. Validation and final test count all but the first byte in each split (1,144,247 and 1,287,655 targets), ignoring padded labels. Only final weights are tested. The manifests report some identical rows across splits, up to 57 characters. Row checks cannot exclude shared passages inside longer rows.
- Logged steps, target counts and learning rates matched within each seed. AdamW, clipping, precision and the warmup/cosine schedule were common. Equal seeds do not guarantee identical common weights after a differently sized layer consumes random draws. Shared tensors accumulate gradients from multiple uses before global clipping and AdamW. Effective updates may differ even under identical optimizer settings.
- The 32-type basis has 268,288 parameters (4.0% of the model). Each type occurs in four slots across four layers. The 8-type basis uses each type 16 times. Both variants retain private input and output projections per layer. The 128 slots are fixed by construction, so counts demonstrate structural reuse but cannot establish functional specialization.
- Dense uses one SiLU at width 1,088. Both basis variants use width 1,024 and add two residual SiLU transformations inside each slot. The comparison therefore measures the entire architecture at similar parameter counts. Isolating sharing would require a control with the same slot computations and independent weights per slot, reporting the additional parameters separately. Neither test BPB nor training time here establishes a causal advantage of sharing alone.
