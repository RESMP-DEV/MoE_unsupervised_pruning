<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/MoE_unsupervised_pruning

## What matters

- RESMP-DEV/MoE_unsupervised_pruning is the source of truth for cluster-driven expert pruning for Mixture-of-Experts large language models.
- The vendored model code is deployed by copying `transformers_py/` into the installed `transformers` package, `qwen2moe_model_py/` into its `qwen2_moe` model directory, and `deepseek_model_py/` into the downloaded DeepSeek model.
- The environment is pinned: torch 2.3.0+cu123, transformers 4.43.3, flash_attn 2.6.3, scikit-learn 1.5.1.
- Pruning runs through `./scripts/pruning_mash.sh` with the suggested parameters for DeepseekV2Lite.
- Keep changes scoped: a broad refactor needs a smaller explicit fix that preserves behavior.

## Blocking

- A change that edits the vendored model code in `transformers_py/`, `qwen2moe_model_py/`, or `deepseek_model_py/` without keeping it consistent with the `transformers` 4.43.3 layout it replaces.
- A change that moves the pinned torch 2.3.0, transformers 4.43.3, flash_attn 2.6.3, or scikit-learn 1.5.1 requirement without updating `README.md`.
- A change that writes pruned artifacts outside `pruned_result/`.
- A change that replaces `./scripts/pruning_mash.sh` as the prune entry point without a matching command in `README.md`.

## Accepted

- Do not flag the manual copy into `site-packages`: `README.md` documents it as how this research code is deployed.

## Severity calibration

- **critical:** Credible data loss or corruption, credential exposure, remote code execution, or silently invalid model results that would be promoted.
- **high:** A reproducible correctness, validation, compatibility, or security defect with a reachable changed-code path.
- **medium:** A real gap that does not break the contract: a missing test or a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `./scripts/pruning_mash.sh` runs the DeepseekV2Lite prune to completion, with its exit code in the PR body.
- A change to pruning or dataset code adds or updates a check in `pruning_check.py` or `dataset_check.py`.
