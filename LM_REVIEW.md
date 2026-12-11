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

## Independent split checks

I reconstructed the byte streams from the checksum-pinned raw Parquet files for both runs. The original WikiText-103 prefix included the test article *The Hustler (film)*, with 24 shared rows at least 128 characters long. The reported large experiment starts over after removing train rows [239010, 239066) and taking the first 100,663,297 remaining bytes. The reconstructed SHA-256 matches the clean manifest (`15d17cf86059f28c31d6fcd044a68450be642a24c0d82f2839c3ede93e8c2e45`). The prefix is a subset of WikiText-103. The two series use **byte-identical validation and test streams**, so results across budgets do not represent independent replications on new held-out texts.

For both final training streams I found zero shared article titles with either held-out split using the blank-row heading heuristic. Both whole-row audits use a threshold of 128 Unicode code points (Python string length, including any newline). Substring thresholds below count raw UTF-8 bytes. Longer exact substrings remain, including recurring descriptions of similar events.

| Training stream | Held-out split | Longest whole row shared (characters) | Longest shared substring (bytes) | Held-out bytes in spans ≥128 bytes | Held-out bytes in spans ≥256 bytes |
|---|---|---:|---:|---:|---:|
| WikiText-2 | Validation | 44 | 616 | 2,958 / 1,144,248 (0.259%) | 1,741 / 1,144,248 (0.152%) |
| WikiText-2 | Test | 57 | 308 | 623 / 1,287,656 (0.048%) | 308 / 1,287,656 (0.024%) |
| WikiText-103 cleaned prefix | Validation | 44 | 1,159 | 11,893 / 1,144,248 (1.039%) | 7,464 / 1,144,248 (0.652%) |
| WikiText-103 cleaned prefix | Test | 125 | 502 | 7,496 / 1,287,656 (0.582%) | 3,105 / 1,287,656 (0.241%) |

To reproduce the substring audit, partition the held-out stream into aligned 64-byte blocks. Scan every training offset with a rolling hash, verify candidate matches byte for byte, then extend in both directions to the first mismatch or stream boundary. Every span of 128 bytes contains a full aligned block. Count the union of held-out intervals separately for each minimum match length (128 and 256 bytes), including matches that cross rows. Coverage measures repeated text only. The effect on BPB is unknown because the evaluation includes those positions for all models.

Reproduce the table's byte counts from the prepared streams with a C++17 compiler. Set the directory names to the two data directories used for training.

```sh
g++ -std=c++17 -O3 overlap.cpp -o /tmp/lm-overlap
for root in data data_large_clean; do
  for split in val test; do
    /tmp/lm-overlap "$root/train.bin" "$root/$split.bin" "$root/$split.mask128"
  done
done
```

The optional third path receives one binary byte per held-out byte (1 for covered, 0 otherwise). For a sensitivity analysis, omit covered target positions using the same one-byte shift as the labels while preserving the input context. The original trainer retained only aggregate losses. For the longer runs with seeds 43 and 44, the capture script adds one checkpoint write after test evaluation and JSON output, outside the timing interval. The separate evaluator checks the mask hash, preserves input contexts and excludes padding from both subsets. It checks that their weighted mean recovers the original full test BPB within 0.00001.

## WikiText-103 cleaned prefix

I checked all nine final JSON files against their histories and the three manifests. Each run covered 12,288 steps of 8,192 targets (100,663,296 distinct training positions). The corpus hashes, model code and training settings matched across seeds, with warmup increased to 922 steps for this series. Model execution order rotated across seeds. The trainer hashes matched the original for seed 42 and the independently generated checkpoint-saving version for seeds 43 and 44. I recomputed BPB, paired differences and time interpolation from the logs and reproduced the supplied summary exactly.

| Model | Mean test BPB | Mean paired test difference vs dense ± sample SD | Mean training seconds | Mean final validation BPB | Mean validation BPB at dense time |
|---|---:|---:|---:|---:|---:|
| Dense | 1.60535 | reference | 130.73 | 1.58937 | 1.58937 |
| 32 types | 1.60306 | −0.00229 ± 0.00318 | 218.57 | 1.58887 | 1.68766 |
| 8 types | 1.60118 | −0.00417 ± 0.00332 | 218.30 | 1.58535 | 1.68445 |

The 32-type model's paired test differences from dense were −0.00423, −0.00402 and +0.00138 BPB. Its mean improvement shrank to 0.14% at this training budget and reversed for seed 44. The 8-type model beat dense for all three seeds. The 32-type model beat the 8-type model only on seed 43. Their mean paired difference (32 minus 8) was +0.00188 BPB with sample SD 0.00421. These three seeds provide limited evidence about small effects. The two series also differ in training text and optimization horizon, so the change in effect cannot be attributed solely to corpus size.

**Training time.** Dense finished first for each seed. At that time both basis variants were between steps 7,000 and 7,500, still early in the cosine decay compared with dense at step 12,288. Both actual validation measurements bounding every interpolation were worse than the corresponding final dense score. This supports the timing result for the measured implementation and schedules. A separately optimized schedule for a fixed wall-clock budget remains untested.

**Sensitivity to repeated passages.** I verified the distributed mask against the independently generated bytes and recombined the subgroup BPB values from all six evaluations. Each full score agrees with its original within 0.00000001 BPB. Excluding 7,496 targets left 1,280,159 targets and raised BPB by at most 0.00036. The model ordering within each seed was unchanged. The seed 42 run lacks checkpoints for this analysis.

| Seed | Dense kept BPB | 32 types kept BPB | 8 types kept BPB |
|---|---:|---:|---:|
| 43 | 1.60268 | 1.59874 | 1.60159 |
| 44 | 1.60570 | 1.60706 | 1.60204 |
