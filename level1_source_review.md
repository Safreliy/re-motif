# Independent source review of Level I

Reviewed the split/data integration at `6b1928f`, the model at `4e54462`, and training at `6facb74` before receiving outcome data.

## Blocking placement overlap

The manifest declares known IDs 0–2, validation 3–4, and new 5–7. Both the open and closed executable placements duplicate in pairs (0,4), (1,5), (2,6), and (3,7). Start times change the execution schedule but are never provided to the model. Each node's value is a function of its predecessor, its port sources, and its selected weights. The matching ordered readouts, routing orders and bank/slot assignments therefore define the same computation for identical input and parameters. Independent-stage assignments can vary with graph name, which gives that control a different transfer exposure and does not fix the coherent comparison.

Reproduce using the embedded manifest read by the provider:

```sh
python - <<'PY'
import collections
import json
import subprocess

manifest = json.loads(subprocess.check_output([
    "git", "show", "6b1928f:artifacts/splits/level1/split_manifest.json",
]))
print(manifest["placement_splits"])
for branch in ("placements", "closed_placements"):
    groups = collections.defaultdict(list)
    for graph in manifest["placement_manifest"][branch]:
        edges = [
            (e["src_occ"], e["src_phase"], e["dst_occ"], e["dst_phase"], e["kind"])
            for e in graph["edges"]
        ]
        layout = [(o["slot"], o["type_id"]) for o in graph["occurrences"]]
        signature = repr((edges, layout, graph["readouts"]))
        groups[signature].append(graph["name"])
    print(branch, list(groups.values()))
PY
```

Generate distinct executable routing on all split axes before the main study. Check the converted graphs for cross-split duplicates and topology isomorphism under occurrence relabeling, and recheck capacity and H2/H3 invariants. Repeat validation selection with the repaired held-out placements. Runs on the old graph manifest can inform resource estimates or an explicitly labeled program-transfer comparison.

## Control audit

| Variant | Prior total | Adapted total | Adapted scalars | Affine MACs/example |
| --- | ---: | ---: | ---: | ---: |
| Coherent open | 2,706 | 4,118 | 1,808 | 5,952 |
| Independent stages | 2,706 | 4,118 | 1,808 | 5,952 |
| Closed | 2,634 | 4,118 | 1,808 | 5,952 |
| Untied | 4,946 | 6,358 | 1,808 | 5,952 |
| Compact | 2,701 | 4,129 | 1,806 | 4,042 |

Counts are reconstructed from constructor dimensions and all eight serialized layouts. Affine MACs exclude routing, nonlinearities and backward. The tied configuration has 1.83× fewer prior parameters and 1.54× fewer adapted total parameters than the untied DAG, below H5’s 2× criterion in this configuration.

- **H2.** Converted open layouts have 16 imports and 12 exports, all width 4. Closed has eight of each, with four width-4 external ports and four width-10 internal ports on each side. All layouts have 1,792 active matrix scalars and 16 fast routing logits. Open uses eight 2-way softmaxes and closed uses four 4-way softmaxes, so routing has 8 versus 12 identifiable logit directions. Both have four input-facing and four readout-facing occurrences with the same width-4 shared encoder and concatenated head dimensions. Closed collapses both phase-pair edge sets into endpoint-only edges, preserving the occurrence-level predecessor incidences in the reviewed layout. Trainable prior sizes and routing costs differ and should be reported.
- **H3.** Extracting `_stage_assignments` from the integrated provider and applying it to all eight embedded open layouts gives exactly two copies of each of four bank IDs at every phase. The number of distinct pairs of transition-bank IDs across eight occurrences is 8 for layouts 0–6 and 6 for layout 7, versus 4 under coherent sharing. This verifies disruption in the actual two learned transition stages rather than only in the initial bias stage. The older standalone H3 helper in `nsgraph/data/h2h3.py` does not maintain multiplicities and is outside the integrated provider route.
- **Objective.** All five variants enter the same joint warm-up and boundary-only query-MSE meta-objective, with outer parameter freezing of each model’s own encoder/head after warm-up. Compact uses a fully adapted 43×42 matrix initialized by a tiled learned prior, ignores placement, and has wider architecture-specific encoder/head layers. Budget matching holds on total and fast scalars within 0.4%, with different compute and allocation. Equal runtime, encoder dimensions, or learned outer parameter subsets should not be claimed.

## Pilot-to-test provenance

- Queue selection uses validation AUC only and the confirmation queue enforces five distinct seeds disjoint from pilot seeds. Evaluation shares the same episode generator seed across methods and training seeds. Support, query, and calibration are independently named streams. The runner computes mean per-output calibration variance and uses the registered floor and log-step AUC. It emits primary episode rows suitable for paired analysis.
- The inspected profile queue uses one seed and one validation program. It is a timing probe. Provide the separate three-seed validation queue and its completed candidate logs to establish the selection gate. Verify the same split hash and source revision for every validation candidate, since `queue.select` checks configurations and completion but does not explicitly enforce those hashes.
- Confirm every selected confirmation checkpoint was saved after the joint warm-up. The checkpoint loop selects by validation score at any scheduled checkpoint, including warm-up if the queue permits that cadence.
- The test loader checks split and checkpoint/config/run hashes and claimed source revision. The freeze stores an analysis revision, validation selection digest, and endpoint values, but the loader does not validate those against the actual analysis, selection output, or constants. Review the frozen files, deployed source provenance and time ordering independently before interpreting any scores.
- Program splits remove exact matches after rounding probe outputs to four decimals. The source does not enforce an explicit functional distance for near-duplicates or reserve particular combinations from the ordinary train/validation/test pool. Export the cross-split nearest-neighbor distances using a frozen metric, and report random program holdout and separately held-out depth rather than guaranteed combinatorial holdout unless a corresponding split check passes.

## Interpretation limits

The ordinary split supports transfer to previously unseen sampled programs of the same nominal depth range and primitive vocabulary. The generator removes duplicate canonical signatures inside each generated pool and filters equality of rounded response vectors on fixed probes. Those checks do not establish a minimum functional separation, exact inequality over the input domain, or distributed novelty in the test set. The separate depth 7–10 split supports testing extrapolation in sampled program length relative to 3–6, without guaranteeing greater effective complexity after redundant operations. The generators may incidentally yield unseen operation combinations. A compositional generalization claim requires a specified unit of composition, verified absence of the held-out combinations from training, and demonstrated coverage of their constituents in training. A claim about transfer beyond near-equivalent programs requires a predeclared probe distribution, distance, threshold and cross-split check.

For H2, the 16 raw routing logits in each model represent 8 identifiable logit directions with eight 2-way softmaxes in the open model and 12 with four 4-way softmaxes in the closed model. Per-group additive shifts leave routing unchanged. The comparison estimates the effect of the implemented distributed and endpoint-only interfaces at matched active tensor counts, with different mixing geometry and routing degrees of freedom. It cannot isolate port position while holding routing expressivity fixed.

## Repair verification

The embedded manifest at `09afa7efc84825c40ed00b441584e51a67f6f4b5` has SHA-256 `d5b78cb759e66738370a51d92028cdf7c7ee82e9128b6498d26d22dfbd57a71e`. Only the placement object changed from the original split manifest. It equals the standalone placement manifest. Run `git show 09afa7e:artifacts/splits/level1/split_manifest.json > /tmp/level1-repair-manifest.json` followed by `python audit_placement_manifest.py /tmp/level1-repair-manifest.json`. Independent canonicalization returns eight phase-labeled topologies and zero cross-split collisions for each branch, even when ignoring occurrence banks, slots, absolute starts, and readout order. The repair tests rewiring at fixed occurrence coordinates and bank assignments. It supports a held-out wiring claim while depth-position relocation remains untested.

The causal reachability check, processing the manifest by increasing start plus phase and reverse-traversing from readouts, found all 24 hidden nodes on encoder-to-readout paths in every layout. Within the open branch, each layout has the same phase-wise degrees, 8 encoder edges and 16 internal edges. Every readout has paths of lengths 4 and 5, counting hidden stages. The closed layouts preserve four initial encoder edges and replace 2–4 of 16 inter-occurrence edges with direct encoder shortcuts. Every closed readout has length-6 routes, and shortcut readouts also have length-3 routes. The closed source degree distribution therefore varies across layouts even though destination fan-in stays four. The repaired H2 comparison changes direct input access, path lengths and mixing geometry along with port positioning. Both branches retain 1,792 active port matrix scalars and 16 fast routing logits, with 8 versus 12 identifiable directions.

The repaired H3 stage assignments preserve exactly two uses per bank ID and phase, and the actual pair of learned transition IDs takes 7 or 8 distinct values per placement versus 4 for coherent sharing. Tied/untied and compact accounting is unchanged.

**Gate assessment.** The repaired placement design passes the independent separation and comparability checks for validation. Final test awaits exact deployment provenance, the validation queue and selection history, confirmation checkpoint metadata, freeze file, correctness-check output, and raw paired results for interpretation.

## Stabilization audit

At `e6f8f75583fc93b0c4a5915652980cb519ae2823`, the shared Level I adapter computes a single scalar per episode as the support-target RMS floored at 1, pooling support samples and output dimensions in double precision. It divides both support and query labels by this scalar. The inner update uses only scaled support labels and the outer objective averages scaled query MSE after adaptation. Joint warm-up uses the same scaled target convention at zero steps. This changes the training objective and learned target units. In raw target units it weights episode prediction MSE by inverse squared support scale. The optimizer applies a global outer gradient norm cap of 1 after backpropagation and before AdamW, with no clipping in the support SGD trajectory.

The evaluation paths for grouped and singleton episodes use exactly the support-derived scale and invert the units with `raw_mse = scaled_mse * scale**2` at every checkpoint. Query targets enter scoring only during evaluation. Calibration stays in its own sampling stream and reaches the adapter only in the evaluation reporting path, where mean per-output population variance is computed in raw units. The endpoint remains raw query MSE divided by floored calibration variance, integrated over log steps. In particular, support scaling changes the model and adaptation protocol that produce the trajectory while the endpoint and normalization rule stay fixed.

Expanding the reviewed queue gives 30 validation configs (five arms, two candidates, three seeds). All enable scaling, grouped training with eight episodes, full meta-gradients, outer clipping at 1, and an outer learning rate of 0.001. Every model receives the same two inner learning-rate choices, 0.02 and 0.1. The revised stabilization responds to the logged nonfinite outer loss at step 48 in the previous coherent-open attempt. Audit deployed run metadata against the new queue and keep that failed attempt outside candidate selection. Runtime evidence for the added raw-unit test and candidate completion remains a separate provenance check.

## Completed validation selection

Independently replayed `4a92b18:artifacts/runs/level1_definitive`. All 30 candidates completed with the exact planned config, expected deployment revision `e6f8f75`, and repaired split hash. Every validation checkpoint contains the same 16-program × 2-placement design, with support 32, query 256, calibration 256, and matching scale and variance across runs. Recomputed 1,920 episode AUCs from raw MSE, all 60 checkpoint means, and each group’s mean of per-seed best checkpoints. Verified all 210 per-run manifest entries by hashing Git blob bytes, including each `best.pt`. Inspected checkpoint step metadata without executing the pickle. The named top-level `SHA256SUMS` is absent at this commit, so evidence comes from the checked-in per-run manifests.

| Method | Selected inner LR | Best steps for seeds 1103, 1129, 1151 | Mean validation AUC |
| --- | ---: | --- | ---: |
| Coherent open | 0.1 | 160, 160, 160 | 1.253569 |
| Independent stages | 0.1 | 160, 160, 160 | 1.335374 |
| Closed | 0.1 | 160, 160, 160 | 1.256365 |
| Untied | 0.1 | 160, 160, 160 | 1.250865 |
| Compact | 0.1 | 160, 160, 160 | 1.137254 |

Compact has the lowest validation AUC among the prelisted budget-matched controls. The confirmation seeds 3301, 3307, 3313, 3319 and 3323 are distinct and disjoint from the pilot seeds. Run logs reproduce the aggregate cost of 553.18 training seconds, 25.27 evaluation seconds, 609.32 GPU wall-seconds and 93,386,752 bytes peak allocated GPU memory. This is validation evidence for selection only. Confirmation and freeze artifacts are pending.

## Confirmation and final-test release

At `db7618c81813cc2e12979c9aacfee79a32f26436`, verified the freeze SHA-256 `422adab81fef7f457798d8216bab664d64b4a2cffc02d7c308972bcaaf47f970`, the byte-identical audited selection and its hash, the repaired split hash, compact comparator and primary endpoint constants. The analysis commit is `5097c38b7746498544c4a3343991a502fe0cada7`, with `analyze_paired.py` SHA-256 `960eaba630ecc99df588b17cecb6780104609a25c032de46c3921c5bca2c5e60`.

All 25 confirmation runs used their selected settings and the disjoint seeds. Verified all frozen checkpoint, config and run hashes and all 175 per-run manifest entries. Recomputed 1,600 raw-curve validation episode AUCs on the same common 32-episode design and replayed 50 checkpoint means. Each saved checkpoint’s embedded step agrees with the better validation AUC of step 80 or 160, both after warm-up. Total confirmation cost was 518.41 GPU wall-seconds.

| Method | Frozen checkpoint steps for seeds 3301, 3307, 3313, 3319, 3323 |
| --- | --- |
| Coherent open | 160, 80, 80, 160, 160 |
| Independent stages | 160, 80, 160, 160, 160 |
| Closed | 160, 80, 80, 160, 80 |
| Untied | 160, 80, 160, 160, 160 |
| Compact | 160, 160, 160, 160, 160 |

The last recorded validation run ended at 12:11:45 UTC. Confirmation began at 12:12:08 UTC and ended at 12:23:07 UTC. The freeze was created at 12:23:38 UTC. The Git archive of validation was committed after confirmation began, so run timestamps and the verified byte-identical selection establish the available ordering evidence. The freeze snapshot contains no held-out run files under the definitive registry. Independent review recommends releasing held-out evaluation under the exact verified freeze. Post-test review should verify the test run timestamps and recompute paired results against the frozen design.
