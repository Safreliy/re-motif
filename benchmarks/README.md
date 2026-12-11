# External benchmark protocols

The immutable upstream references, split rules, and validation pilot configuration are in [protocol.json](protocol.json). The external test procedures are gated by the Level I decision. The CPU Omniglot validation pilot uses 300 full-meta outer updates per learned variant, three pilot seeds, and 60 paired episodes. Episode IDs, classes, drawing indices, and graphs are logged for every evaluation. The main study requires five independent training seeds and a frozen validation-selected control before accessing test outcomes.

## Omniglot fixed 5-way 5-shot subprotocol

The class splits match the pinned [Meta-Dataset Omniglot converter](https://github.com/google-research/meta-dataset/blob/167609505780a3dc604f50206253d65839093be9/meta_dataset/dataset_conversion/dataset_to_records.py). Background data contribute 25 training and five validation alphabets, with 883 and 81 classes respectively. Evaluation data contribute 20 test alphabets and 659 classes. Every episode draws a single alphabet and five classes, then partitions the 20 images per class into five support images and 15 queries. Images are inverted and area-resized to 14×14 grayscale features without augmentation. The feature encoder has zero learned parameters. Preprocessing time is included in total wall time. The fixed task distribution is a selected Meta-Dataset subprotocol.

Each architectural variant receives full differentiation through the same MSE-based boundary SGD routine in `nsgraph.training`, using one-hot labels. The query metric is classification error AUC on the normalized log-step axis. Accuracy and cross-entropy are retained at the five checkpoints. The trainable task-independent input projection and readout are optimized in the outer loop only. The independent bank preserves per-phase multiplicities. Open models have 12 active import routes and eight export ports. Closed models have four routes and four export ports. Their internal ports are 12 channels and their external-only ports are four. The compact MLP uses one dense adaptable matrix and ignores the placement identifier. The head uses the same MSE adaptation and a learned prior. The prototype classifier uses negative squared Euclidean distances, with no tuned temperature or gradient steps. Its empirical prototypes are computed from support data.

The Omniglot archives downloaded anonymously from the pinned source. Python 3.12, PyTorch 2.15.0+cpu, Pillow 13.0.0, and NumPy 2.5.5 were used. Run in the integrated worktree with the model and training commits in the manifest.

```sh
mkdir -p data/omniglot results/omniglot-valid
source=https://raw.githubusercontent.com/brendenlake/omniglot/057f034baf2ecb8530bc5710e5a23584d2a519cc/python
for name in images_background images_evaluation; do
    curl -fsSL "$source/$name.zip" -o "data/omniglot/$name.zip"
done
python -m unittest benchmarks.test_adapters -v
for seed in 101 102 103; do
    for variant in coherent independent closed untied compact head prototype; do
        python -m benchmarks.run_omniglot --data data/omniglot \
            --output "results/omniglot-valid/$variant-$seed" --seed "$seed" --variant "$variant"
    done
done
python -m benchmarks.summarize results/omniglot-valid
```

The trainer records configuration, train logs, CPU peak RSS, time, forward calls, affine MACs, and model checkpoints. Affine MACs count matrix products on train support and query examples and omit nonlinearities, backward work and fixed image preprocessing. For main test execution, train a new checkpoint with each main seed and the frozen configuration, then pass that checkpoint with `--split test` and the corresponding seed and hyperparameters.

## CLRS Level II

The pinned [CLRS implementation](https://github.com/google-deepmind/clrs/tree/876167ac9db53b8c353965d75015269b2d837e3e) supplies a public 85.6 MB dataset archive. Download completed without authentication, the SHA-256 is recorded, and archive metadata matched the expected trajectory counts for all nine algorithm/split combinations. Install the pinned upstream package with TensorFlow and TFDS in a dedicated environment, extract the original archive into the CLRS dataset directory, then use `benchmarks.clrs.official_batches`. It uses the upstream official dataset loader and truncates the repeating batch stream to the official trajectory count.

Minimum, quickselect, and binary search share scalar node inputs and one node-classification output. Binary search additionally takes a graph-level target, broadcast over nodes. The adapter includes a presence indicator and supplies a zero target channel for the other tasks. All use upstream MASK_ONE accuracy after argmax decoding. The official splits for all three are 1,000 trajectories of length 16 for training, 2,048 of length 16 for validation, and 2,048 of length 64 for test. Report official length-transfer accuracy separately for each algorithm. For the custom new-task experiment, reserve binary search trajectories from the official validation file as the final length-16 adaptation task. Do not tune on them. Its support and query trajectories must be disjoint. Both source algorithms remain available for training and validation in the custom experiment. With two source algorithms and one held-out algorithm, any custom result is conditional on that held-out task.

The prepared processor uses four finite iterations, shared parameter and boundary objects across iterations, width four, and the same mean-pooled global context and scalar decoder for every variant. There is no supervision from hints or algorithm-specific trace lengths. Each iteration includes the same modeled affine MAC cost. The tests cover the MASK_ONE adapter, disjoint support/query indexes and adaptation at lengths 16 and 64 with synthetic tensors. A CPU preflight also decoded 16 real training trajectories per algorithm and ran one finite full-meta update for each of the five architectural variants. These transient checks retain no learned weights or performance scores, and do not inform model selection. The [preflight result](results/clrs-train-preflight.json) records input shape, sampled IDs, and adaptation counts. It used the direct TFRecord reader and did not open validation or test records. The [upstream-loader preflight](results/clrs-official-train-preflight.json) read all 1,000 training trajectories per algorithm, verified the matching direct-record prefix and nonrepeating final batch, and matched the upstream MASK_ONE metric on controlled half-correct predictions. TFDS needed protobuf 6.33.6 because its field-descriptor introspection fails with protobuf 7.37.0. Substantive CLRS training remains pending.

```sh
python -m pip install tfrecord==1.14.7
python -m benchmarks.verify_clrs_archive /path/to/CLRS30_v1.0.0.tar.gz
```

To reproduce the official-loader check, install the pinned CLRS code and runtime in a dedicated CPU environment, then extract just the three training directories.

```sh
python -m pip install \
    'dm-clrs @ https://codeload.github.com/google-deepmind/clrs/tar.gz/876167ac9db53b8c353965d75015269b2d837e3e' \
    tensorflow==2.22.0 tfds-nightly==4.9.9.dev202510250044 numpy==2.5.5 protobuf==6.33.6 tfrecord==1.14.7
mkdir -p data/clrs-train
tar -xzf /path/to/CLRS30_v1.0.0.tar.gz -C data/clrs-train --wildcards \
    'clrs_dataset/minimum_train/*' 'clrs_dataset/quickselect_train/*' 'clrs_dataset/binary_search_train/*'
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 \
    python -m benchmarks.verify_clrs_archive /path/to/CLRS30_v1.0.0.tar.gz --official-data-dir data/clrs-train
```

## FGVC-Aircraft second domain

The [pinned Meta-Dataset class split](https://github.com/google-research/meta-dataset/blob/167609505780a3dc604f50206253d65839093be9/meta_dataset/dataset_conversion/splits/aircraft_splits.json) contains 70/15/15 variant classes. The prepared loader reads the original bounding boxes, combines the original image partitions, and applies the published variant split before episode sampling. The original archive returned HTTP 200 without authentication on a metadata request, with a 2.75 GB content length. Full download and image decoding were deferred. Allow room for the archive and extract, and profile the frozen feature baseline before allocating accelerator time. The provisional fixed 5-way 5-shot subprotocol uses 15 queries per class and samples across the variant classes within a split.

## Frozen Omniglot main comparison

[The main manifest](omniglot_main.json) fixes seeds 201–205 and the coherent versus compact contrast. The compact model had the lowest AUC among the pilot validation controls with matched total and adaptation budgets. All pilot results remain in the repository, including the much stronger adaptable head and prototype and the near-chance architecture curves. Both references are retained in the main comparison. All learned variants retain the pilot rates and update count. No train or validation result from the staged cohort is used to revise the chosen comparator.

Review after the pilot found that the pilot's closed placement IDs all represent relabelings of one chain. This limits the pilot to a held-out class comparison for that control. The main cohort replaces the four-occurrence placement with ten occurrences and four readouts. The canonical directed path-length multisets are `(1,1,4,4)` for training, `(1,2,3,4)` for validation, and `(2,2,2,4)` for test. The phase-zero endpoint routes expose these identities in both open and closed variants. Each graph reaches all ten occurrences, has four readouts, and has longest endpoint depth 12. Within a port policy, edge and port counts are fixed across splits. The two open and closed layouts remain different by design. All five architectural controls adapt 5,632 active parameters. Coherent, independent and closed each store 10,217 unique weights, compact stores 10,138, and untied stores 23,081. The compact and head do not use the placement input. This change precedes both main-cohort training and any external test access.

The staging command emits all 35 paired CPU validation run commands. Pass `--execute` to run the plan, with at most two workers. Runs that completed successfully can be reused on restart. Its default plan selects validation.

```sh
python -m benchmarks.stage_omniglot --data data/omniglot --output results/omniglot-main-valid
python -m benchmarks.stage_omniglot --data data/omniglot --output results/omniglot-main-valid --execute
python -m benchmarks.summarize results/omniglot-main-valid
```

Held-out evaluation requires the passed Level I gate, a corresponding checkpoint for each main seed and variant, and a separate authorization artifact with the SHA-256 of the frozen manifest. The runner verifies those fields before loading the external test archive.

Once the external test gate opens and all checkpoint files are available, use the same planner with both `--checkpoint-root results/omniglot-main-valid` and `--gate-file /path/to/authorization.json`. Use a separate test output directory. Each test invocation verifies the authorization before accessing the archive.

## CLRS CPU source-task validation runs

[The run manifest](clrs_validation.json) fixes five seeds, five architecture variants and 160 outer updates per run. Training pairs minimum and quickselect trajectories from their official training splits. Each update samples 32 support and 32 disjoint query trajectories of one algorithm and runs one fully differentiated boundary step on an assigned training placement. Across every eight updates each source algorithm sees the same four graph IDs. All variants share the unroll length, feature encoding, scalar readout format, objective, and adaptation step size. The staged placement construction is reused, with disjoint endpoint path identities for both port policies. The four-iteration processor shares its learned weights and fast boundary tensors over iterations.

The official-source validation summary uses MASK_ONE accuracy with zero adaptation on all 2,048 length-16 official validation trajectories per source algorithm. This is a two-source processor comparison using the official per-algorithm metric and validation split. The custom summary reports only source-task boundary adaptation on held-out placements, with paired episodes and disjoint support/query trajectories within each episode. It uses an author-defined error AUC and shares the underlying validation cache with official-source validation. Binary-search adaptation and official length-64 test are separately gated and absent from the CPU runner. Binary search also activates the target-presence feature, which is zero for both source algorithms, so any held-out algorithm result combines a rule change with an input-field shift.

From the pinned CLRS environment above, prepare a directory with only the two source train and validation configurations. The resulting compact cache can be consumed by a CPU PyTorch environment without TensorFlow.

```sh
mkdir -p data/clrs-sources results/clrs-validation
tar -xzf /path/to/CLRS30_v1.0.0.tar.gz -C data/clrs-sources --wildcards \\
    'clrs_dataset/minimum_train/*' 'clrs_dataset/quickselect_train/*' \\
    'clrs_dataset/minimum_val/*' 'clrs_dataset/quickselect_val/*'
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 \\
    python -m benchmarks.run_clrs_validation cache --folder data/clrs-sources --cache data/clrs-sources.pt
for seed in 401 402 403 404 405; do
    for variant in coherent independent closed untied compact; do
        OMP_NUM_THREADS=1 python -m benchmarks.run_clrs_validation run \\
            --cache data/clrs-sources.pt --output "results/clrs-validation/$variant-$seed" \\
            --seed "$seed" --variant "$variant"
    done
done
python -m benchmarks.summarize_clrs results/clrs-validation
```

## Frozen CLRS held-out evaluation

The [CLRS freeze](clrs_test_freeze.json) records the source-validation selection, both evaluation designs, and all 25 checkpoint digests. Compact had the lowest source-validation custom AUC among budget-matched controls. The complete five-method matrix is retained. The official source endpoint scores zero-step MASK_ONE accuracy on the length-64 minimum and quickselect official test trajectories, keeping the same evaluation placement as length-16 validation. The author-defined endpoint uses binary search's official length-16 validation file as the held-out algorithm pool. It uses 12 paired episodes on novel placements with disjoint support and query trajectories, and logs boundary adaptation at 0, 1, 5, 10 and 20 steps. The separate outputs keep length extrapolation, new rules, and adaptation distinguishable. Binary search also introduces the target feature, which is absent from both training algorithms.

Only run the following with the committed authorization and exact validation checkpoints. The cache command verifies the freeze and all checkpoint hashes before loading held-out data.

```sh
mkdir -p data/clrs-heldout results/clrs-test
tar -xzf /path/to/CLRS30_v1.0.0.tar.gz -C data/clrs-heldout --wildcards \\
    'clrs_dataset/minimum_test/*' 'clrs_dataset/quickselect_test/*' 'clrs_dataset/binary_search_val/*'
root=benchmarks/results/clrs-validation
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 \\
    python -m benchmarks.run_clrs_test cache --folder data/clrs-heldout \\
    --cache data/clrs-heldout.pt --checkpoint-root "$root"
for seed in 401 402 403 404 405; do
    for variant in coherent independent closed untied compact; do
        OMP_NUM_THREADS=1 python -m benchmarks.run_clrs_test run --cache data/clrs-heldout.pt \\
            --checkpoint-root "$root" --output "results/clrs-test/$variant-$seed" \\
            --seed "$seed" --variant "$variant"
    done
done
python -m benchmarks.summarize_clrs results/clrs-test --freeze benchmarks/clrs_test_freeze.json
```

## Held-out reports

The [Omniglot report](results/omniglot-main-test/REPORT.md) records a 4.0% relative error-AUC reduction against compact, with substantially stronger head and prototype references. The [CLRS report](results/clrs-test/REPORT.md) records a loss on official minimum accuracy, a quickselect failure shared by all methods, and an inconclusive custom binary-search contrast. Each report links the validation evidence and preserves the paired run artifacts.
