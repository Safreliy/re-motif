# Subgraph model contract

`nsgraph/model.py` provides the reference implementation for the Level I comparisons. Instantiate `SubgraphLibrary(ModelConfig(...))` and call `model(x, placement, boundary)`. A placement contains ordered occurrences, incoming port sources, and ordered head readouts. Routes refer to occurrence indices and zero-based phases. `ENCODER` identifies the shared input source. Each occurrence occupies a contiguous depth interval in a single width slot. Internal edges advance one phase. Explicit routes must advance global depth and may skip levels when the placement supplies such edges.

`model.initial_boundary(placement)` returns independent per-port tensors linked to the learned phase prior by autograd. To initialize from a functional parameter mapping, call `torch.func.functional_call(model, params, (None, placement), {"initialize_boundary": True})`. Pass the updated mapping as the third positional argument for subsequent forwards. Fast-weight keys are `U.<occurrence>.<phase>`, `V.<occurrence>.<phase>`, and `A.<occurrence>.<phase>`. Routing logits exist for fan-in greater than one. The encoder and head are external parameters and have the same shapes in coherent, independent, untied, and closed models with the same external configuration.

Coherent sharing takes every phase from one bank type. Independent sharing takes the bias and incoming internal matrix for phase `t` from `phase_types[t]`, and validation enforces the coherent per-type multiplicity independently at each phase. Stage assignment generation must break the association between stages of an occurrence, including when a global permutation would merely relabel the bank. Untied sharing allocates one bank entry per occurrence index. `core_parameter_names(bank_id)` supplies exact intervention keys for functional overrides, and `core_occurrences(placement, bank_id)` supplies the affected stages.

Before the pilot, the closed control was parameterized with explicit first-phase imports and last-phase exports. The default width of closed inter-occurrence ports is `q*p`. Encoder-only and head-only ports retain width `p` to preserve external affine shapes and avoid charging for redundant fast weights. An encoder joining internal sources is zero-padded into the closed message space. A readout that also exports internally gives its first `p` channels to the head. Set `closed_port_width` to tune the actual closed adaptation budget. Port counts vary across placements, so matching must be verified on the experiment placements.

`parameter_counts` distinguishes stored unique core parameters, the phase prior, the external modules, expanded fast weights, and the hypothetical occurrence-expanded core. The prior total comes from registered storage, while the adapted total contains the fast weights in place of the phase prior. `serialized_with_prior` includes both. `affine_macs_per_example` sums one multiply-accumulate per matrix weight applied, including external affine layers, excluding biases, activations, aggregation, and softmax. Routing edge and matrix call counts are reported separately. The reference executor applies a core transition once per occurrence even when several occurrences share that transition.

Run the architecture invariants from the repository root with:

```sh
python -m unittest discover -s tests -p test_subgraph_library.py -v
```
