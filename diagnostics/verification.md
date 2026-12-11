# CPU verification

The smoke run used the fixed Level I data and runner from `ee1dd28`, the model from `4e54462`, the training API from `6facb74`, and PyTorch 2.7.1+cpu. It used one thread, seed 1103, and a checkpoint produced after three outer training steps. The runner profile base configuration was overridden with `variant=coherent_open`, `outer_steps=3`, `profile_warmup=0`, and `meta_batch=2`. This intentionally small checkpoint verifies execution mechanics.

The selection command in the README produced 576 candidate rows, 168 selected-control rows, 14 condition summaries, and two paired contrasts in 36.0 seconds. Separate probes covered all four banks with 12 transfer rows and 16 intervention rows. The realized step norm matched the 0.01 control norm within 0.00002, the full model parameter tensors stayed unchanged, the relocation changed the bank's active sites, and both full and first-order auxiliary objectives produced finite gradients for the selected bank. The episode loader rejected held-out access without the main freeze.

The smoke run used validation data only. Its selected settings are disposable, and it provides no estimate of production H4 performance.

A separate compatibility check used the stabilized runner at `e6f8f75` with support-target scaling enabled. For validation program `p_0456` on `level1_graph_3`, the diagnostic and runner agreed on support scale 3.761657 and five-step raw query MSE 10.834053 on an initialized model. This check also compared raw query and calibration shifts against directly rescaled predictions and exercised update transfer and interventions for all four banks.
