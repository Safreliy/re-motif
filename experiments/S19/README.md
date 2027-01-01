# S19 · Plasticity, address patches and domain transfer

S19 studies a two-block byte Transformer of width 48 and feed-forward width 96. Its base package is 234,635 bytes. A domain patch specifies only the bank addresses. It takes 9,293 bytes, including 77 bytes of header, which is 3.96% of the base. The control adds low-rank factors to the same base and uses the same number of physical patch bytes on this model. All three address patches and one copy of the base occupy 262,514 bytes.

## Results

| Domain | Loss reduction vs base, bits/byte | Share of full fine-tuning gain | Gain over equally sized low-rank, bits/byte |
|---|---:|---:|---:|
| PostgreSQL SQL | 0.93205 | 66.71% | 0.04935 |
| PostgreSQL administration | 0.86729 | 68.36% | 0.10271 |
| Brown prose | 0.30733 | 61.47% | −0.01881 |

Each model sees the same 1,179,648 target bytes in this comparison. At an equal 24-second budget, the gain against low-rank in PostgreSQL administration remains 0.07521 bits/byte. The intervals over seeds and chapters are positive for that domain at both budgets. SQL does not show an improvement over low-rank that is robust to chapter resampling. These two domains use two held-out chapters each. The experiments score next-byte prediction only. Removing the address patch restores the frozen base exactly.

- **A. Plasticity.** Updating the addresses, shared bank and routing edges at different rates offered no consistent benefit over one common rate. At 12,288 steps the difference is −0.00044 bits/byte in favor of multi-rate, and relative to freezing the address parameters the gain is 0.04271 bits/byte. Static topology was stronger in point estimates at all three wall-clock anchors.
- **B. Transfer.** PostgreSQL patches retain most of their gains when applied to the other PostgreSQL profile, an effect also seen in the controls. Improvements do not reach the 80% recovery target against full fine-tuning.
- **C. Route selection.** A causal router sees only the available byte prefix. The logistic router gains 0.13230 bits/byte on an equally weighted domain mixture and loses 0.01145 on WikiText. Weighting by observed targets gives a gain of 0.02070. A same-size bigram route selector has similar results with smaller WikiText degradation.
- **D. Qwen3-0.6B.** Applying the method to parts of gate and up in the final block lowered PostgreSQL PPL by 25.26% over frozen VQ. VQ with LoRA on the same base lowered it by 25.34%. The 95% seed interval for the signed difference is [−0.05450, +0.05669] NLL/token. This does not establish equivalence. The address patch is 6.64% larger and its optimizer state is substantially larger.

[A–D metrics](metrics.json) contains per-seed and per-domain NLL aggregates, the original contrasts and audit statistics. It excludes original documents, model weights and large document-level arrays. Results use a single locked evaluation. The independent audit recomputed 1,844 cells and 628 contrasts before the results were packaged.

## Code and verification

- [Model](code/support/model_s17.py) and [A’s training loop](code/a_train.py) contain the local and shared codebooks, trainable addresses and routing schedules.
- [B’s adapter operators](code/b_models.py) and [physical patch codec](code/b_codec.py) implement address-only projection, its matched low-rank control and reversible decoding. [B’s training loop](code/b_train.py) is included.
- [Router](code/c_router.py) and [fitting](code/c_fit.py) cover the context-dependent patch selection. [Qwen3 mounting and codec](code/d_qwen.py) and [D’s training loop](code/d_train.py) implement the partial-layer comparison.
- The source snapshot includes portable relative paths, together with the original methods and protocol constants. Full training and held-out evaluation require rebuilding the input bundle and pinning the new manifest, the local CPU-slot wrapper, exact weights and trained donor checkpoints. The original runtime and manifest checks are preserved. The original datasets and infrastructure are outside the archive. Synthetic verification demonstrates the published representation and physical byte accounting independently.

Install PyTorch and NumPy in a clean Linux Python 3.11+ environment. From this directory, run:

```sh
python code/smoke.py
```
