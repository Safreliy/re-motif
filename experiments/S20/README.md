# S20 · Address adaptation on a frozen composition bank

S20 completed on 1 January 2027 UTC. The main test fits small paired byte Transformers and measures held PostgreSQL text prediction. A separate CPU experiment adapts parts of Qwen3-0.6B and checks whether the improvement transfers to a pretrained model. The evaluator scored each held panel once. The audit found that the input loader had already materialized held rows in memory before the protocol was locked. Clearing that data-isolation gap requires a fresh independent run.

## A small-model result on held PostgreSQL

The same decoder rebuilds each pair of FFN weights by adding two vectors selected by addresses and applying a small linear map. Each donor stays frozen. The address method optimizes a residual in the decoded coordinate space and projects it onto the nearest usable address pair. The low-rank control works on the same FFN projections and allocates the same serialized patch size to FP16-aware factors. The donor occupies 545,023 bytes and both adapters occupy 131,112 bytes. Each main fit uses 512 updates over the same 196,608 target bytes. Each reported result averages eight paired seeds in bits per target byte.

| Held text split | Donor | Address patch | Low-rank patch | Low-rank minus address, 95% CI |
|---|---|---:|---:|---:|
| PostgreSQL Ops | Early composition | 2.50853 | 2.53091 | +0.02238 [0.01668, 0.03144] |
| PostgreSQL Ops | Late VQ | 2.47904 | 2.49065 | +0.01161 [0.00462, 0.02362] |
| PostgreSQL SQL | Early composition | 2.73917 | 2.75782 | +0.01865 [0.00608, 0.03165] |
| PostgreSQL SQL | Late VQ | 2.69927 | 2.72101 | +0.02174 [0.00711, 0.03193] |

The PostgreSQL Ops effect held in all eight pairs on both bases, across six documentation chapters. The early base increased the address advantage over low-rank by 0.01077 bits per byte [0.00439, 0.01620]. The late base plus address adaptation had the lowest absolute loss. The model was trained for 8,192 steps, with the late arm switching from floating point to the same composition format after 6,144 updates. Before adaptation, late VQ already led early composition on held WikiText by 0.05261 bits per byte [0.04978, 0.05543].

The address optimizer averaged 39.85 s per CPU fit versus 6.18 s for low-rank. At a 12 s limit on one paired seed, the late model scored 2.67284 with addresses and 2.44147 with low-rank on PostgreSQL Ops. After Ops adaptation of the late donor, address tuning increased WikiText loss by 0.16203 bits per byte [0.15226, 0.17161] relative to low-rank.

## Held Qwen3-0.6B

The fixed comparison updates slices of the gate and up projections on one or two layers and evaluates the full forward pass. The two-layer address and LoRA adapters occupy 131,114 bytes each, and deployment still needs the approximately 1.515 GB parent. On the short PostgreSQL Ops panel of 1,152 tokens in 24 windows, the frozen VQ arm scored 4.23331 nats per token. Addresses and LoRA scored 4.13335 and 4.09333, respectively. LoRA minus address was −0.04003 [−0.06627, −0.00945] across three paired seeds and six chapters. The longer panel did not resolve a difference. The two-layer address fit stored 8,388,612 bytes of AdamW state versus 524,304 for LoRA. These experiments measure prediction loss. They did not check whether generated SQL returns the correct records.

## Optimizer pilot

The combined geometry optimizer improved the early model from 2.41875 to 2.39576 on WikiText dev across three paired starts. Late VQ reached 2.36588. This closed 43.5% of the gap under the original AdamW settings. Applying the historical Q12 AdamW settings to both arms reduced the gap from 0.05287 to 0.01734 bits per byte.

## Code and verification

[Numeric aggregates](metrics.json) retain seed-level results and evaluated contrasts without including documents, per-document logs or weights. Running `python -B experiments/Q12/verify.py` from the repository root recomputes the main effect, both same-size patch gains, both models’ losses under the equal-time constraint, the change in WikiText loss and the two-layer Qwen3 comparison. The code snapshot contains [the frozen-bank address adapter and low-rank codec](code/b_patch.py), [the optimizer](code/c_geo_opt.py) and [the Qwen3 overlay](code/d_core.py). The implementation snapshots retain source-level protocol checks. Set `S20_INPUT`, `S20_PANEL_REFERENCE` and `S20_QWEN` to local locations for the pinned inputs. The original launcher's time and resource controls are included for inspection. Repeating held metrics requires the original input fixtures or a new sealed equivalent.
