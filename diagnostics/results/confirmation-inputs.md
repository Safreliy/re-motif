# H4 confirmation inputs

The main freeze was created at 12:23:38 UTC on December 11, 2026, after the H4 validation setting froze at 12:15:12 UTC. The main freeze file is `artifacts/runs/level1_definitive/freeze.json` at commit `db7618c8` and has SHA-256 `422adab81fef7f457798d8216bab664d64b4a2cffc02d7c308972bcaaf47f970`. The diagnostics code and repaired split manifest match the hashes in the H4 validation freeze.

The main runner's freeze loader verified each checkpoint, run metadata file and config hash for both variants at seeds 3301, 3307, 3313, 3319 and 3323. All ten use deployment `e6f8f75583fc93b0c4a5915652980cb519ae2823` and support-only target scaling. These checks were completed before generating any held-out episodes.

| Seed | Coherent-open selected step | Untied selected step |
| --- | ---: | ---: |
| 3301 | 160 | 160 |
| 3307 | 80 | 80 |
| 3313 | 80 | 160 |
| 3319 | 160 | 160 |
| 3323 | 160 | 160 |

Run the frozen diagnostic from the integrated repository with the confirmation artifacts mounted in their original layout under `artifacts/runs/level1_definitive`.

```sh
run_root=artifacts/runs/level1_definitive
set --
for variant in coherent_open untied; do
  for seed in 3301 3307 3313 3319 3323; do
    set -- "$@" --run-dir "$run_root/confirmation/$variant-candidate1-seed$seed"
  done
done
python -m diagnostics.mechanisms test "$@" \
  --splits artifacts/splits/level1/split_manifest.json \
  --main-freeze "$run_root/freeze.json" \
  --protocol diagnostics/results/level1-validation-freeze.json \
  --revision e6f8f75583fc93b0c4a5915652980cb519ae2823 \
  --output diagnostics-test
```
