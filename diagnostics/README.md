# Level I mechanistic diagnostics

These secondary CPU diagnostics use validation-selected Level I checkpoints and the same deterministic episode streams as the main runner. The optional section 7 auxiliary training objective lives in `transfer_objective.py`. It is available for a separate training ablation and the checkpoint diagnostics do not use it.

## Validation selection

Pass the main runner's selected coherent-open validation run directories for each available seed. Each directory must contain its original `config.json`, `run.json`, and `best.pt`.

```sh
python -m diagnostics.mechanisms select \
  --splits artifacts/splits/level1/split_manifest.json \
  --run-dir RUNS/validation/COHERENT_SELECTED_SEED1 \
  --run-dir RUNS/validation/COHERENT_SELECTED_SEED2 \
  --run-dir RUNS/validation/COHERENT_SELECTED_SEED3 \
  --protocol diagnostics-freeze.json --output diagnostics-validation
```

The selection uses the first 12 validation programs in manifest order and all validation placements. For each candidate bank, a reproducible hash of the target identifiers chooses a training program. Two candidate rules rank training placements by the distance between their role profiles and the target's profile. A role records the phase, input fan-in, number of downstream consumers, and use by the readout. A deterministic hash also supplies the random training placement from the same eligible pool. Some random pairs can coincide with the selected pair.

Select one bank, role matching rule, and parameter-step norm from `0.001, 0.01, 0.1` by mean absolute post-update normalized target query MSE. The frozen forward-only diagnostic adapts each context's boundary for five steps at the checkpoint learning rate with 32 support examples, detaches those boundaries, and takes one targeted core step using source support only. A target query gradient is logged for the local linear approximation. It does not enter the step. Neither target query data nor its calibration data are used for pairing, adaptation, or step sizing on test.

## Frozen test

After the main freeze releases the test, use its matched coherent-open and untied confirmation runs and the protocol selected above. Checkpoint paths must resolve to the original paths recorded in the main freeze. Run from the integrated checkpoint revision or supply its revision if working with a source export.

```sh
python -m diagnostics.mechanisms test \
  --splits artifacts/splits/level1/split_manifest.json \
  --main-freeze MAIN_FREEZE.json --protocol diagnostics-freeze.json \
  --run-dir RUNS/confirmation/COHERENT_SEED1 \
  --run-dir RUNS/confirmation/UNTIED_SEED1 \
  --output diagnostics-test
```

Pass all available paired seeds as repeated run arguments. Test uses the first 16 test programs and all new placements, a fixed subset for CPU cost. Every run writes absolute source and target MSE before and after the update, calibrated deltas, calibration output RMS shift, and active target sites. An isotropic random direction and a gradient from a random compatible source placement are matched to the selected step's realized parameter norm. The untied control updates one homologous source occurrence and logs the actual slot and target sites. An equal norm across models does not equalize the number of sites affected by that change. Treat the tied-versus-untied comparison as descriptive.

Each inference intervention covers every use of one selected type. It replaces the type with a seeded initialization, zeros interlayer matrices, cyclically permutes the channel order of exposed output ports, or exchanges the type assignments of two banks in a held-out placement. The relocation comparison measures the joint effect of the exchange. It retains the routing and port geometry. Effects compare against the original adapted model with its boundary held fixed and again after five fresh boundary-only steps from the same prior on the same support. Per-context calibration shifts are measured against the original predictions on independent calibration inputs. The summaries give the mean loss delta, fraction harmed, 90th percentile and worst delta. A dependence on these interventions does not identify a functionally equivalent teacher mechanism.

The scope is the single-bank update and intervention diagnostics on existing frozen models. Separate whole-bank updates, auxiliary-objective training, and teacher-equivalence tests require experimental runs beyond this CPU checkpoint analysis.

Validation outputs include all candidate rows in `contexts.jsonl` and selected-configuration interventions and controls in `selected_controls.jsonl`. Selection and these descriptive checks reuse validation programs. Holdout summaries report matched contrasts by seed, program and placement, with separate crossed seed/program percentile bootstrap intervals that average the fixed placements within each sampled pair. Intervals require at least two seeds and two programs on a complete grid. The processor reports CPU elapsed time and uses one PyTorch thread.

For checkpoints trained with support-target scaling, the diagnostics use the runner's scale `max(1, RMS(support_y))` independently in each context. Boundary adaptation and the source core gradient use the resulting scaled labels. Query MSE and the linearized query-loss change are restored to raw target units by multiplying by the scale squared. Calibration prediction shifts are restored by multiplying by the scale. Calibration labels supply only the independent target variance.
