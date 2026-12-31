# Spatial and Intermediate Evidence for Two-Stage Routing

This development study asks whether features computed during one frozen ResNet-18 forward improve acquisition for a **fixed** HF classifier. The [protocol](dynamics/frozen/fidelity_spatial.json) includes all 30 original partners, including ResNet-34. Each case receives its LF prediction or one HF replacement. No other model runs before acquisition. The runner reuses saved HF top-1 outcomes.

## Run on the HPC

Update the code checkout on the login node.

~~~bash
git switch main
git pull --ff-only origin main
git submodule update --init --recursive
~~~

Use the same x9 or `csf_dynamics_env.sif` environment as the earlier fidelity jobs, with Python 3.12, torch 2.6.0 and torchvision 0.21.0. One CUDA GPU suffices. The original Torch cache needs only `resnet18-f37072fd.pth`. Use the existing `DYN_ENV` if the packages in `requirements-hpc.txt` live outside the container.

In the GPU allocation, return to the checkout inside the container. Keep the original `IMAGENET1K_DIR` pointing to the parent of `val/`. Set `DYN_ROOT` to the parent of these existing run folders, using the same paths as for the three-stage study.

- `fidelity_panel` with the 31 development exports and manifest
- `fidelity_distillation` with its original teacher fit, student, locks and raw records
- `fidelity_supervision` with the original packed development inputs and locks
- `fidelity_conditional` with the Rescue development scores, locks and raw calibration files

No three-stage, Rank or laptop-only analysis folders are needed. The job loads only development cases. The only new image work is one ResNet-18 pass per development image plus the separate 300-image smoke check.

~~~bash
nvidia-smi
nohup bash run_fidelity_spatial.sh >> dyn_fidelity_spatial.log 2>&1 &
tail -f dyn_fidelity_spatial.log
~~~

The [launcher](run_fidelity_spatial.sh) runs the archive check, extraction smoke check and full development screen in sequence. It stops at the first failure. Set `DYN_WORKERS` to adjust the default eight loader workers. Keep the allocation active. The smoke output is separate and contributes no fitted scores to the full run.

Wait for `[spatial] development complete`. Then collect the full and smoke folders along with the log.

~~~bash
cat "$DYN_ROOT/fidelity_spatial_dev/summary.md"
tar -czf dyn_fidelity_spatial.tgz dyn_fidelity_spatial.log \
    -C "$DYN_ROOT" fidelity_spatial_dev fidelity_spatial_smoke
~~~

If interrupted, repeat the launcher. Each completed feature or score cache is published atomically, checked against the input and code digests and reused. An interrupted stage restarts from its beginning. Each output folder has a single-writer lock. Preserve old results if an input or implementation changes. The runner rejects incompatible caches.

### Individual commands

The environment must already include the project dependencies. The archive check and report replay need no GPU or images.

~~~bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg
cmd=(python -u -m dynamics.fidelity_spatial --out-root "$DYN_ROOT")
"${cmd[@]}" --check
"${cmd[@]}" --smoke --imagenet-dir "$IMAGENET1K_DIR" --workers 8
"${cmd[@]}" --run --imagenet-dir "$IMAGENET1K_DIR" --workers 8
"${cmd[@]}" --replay
python -m pytest -q tests/test_fidelity_spatial.py
~~~

## What the comparisons isolate

The primary comparison uses Combined minus FE-Lite at **2×** the historical ResNet-18 p90. Each method gets exactly the same number of calls per 100 images for a given partner. Counts are the largest affordable integers on that partner's original FE-Lite curve in the conditional experiment. The six points are 1×, 1.25×, 1.5×, 2×, 3× and 4×. A separate 20-call point compares every partner at the same usage. The multiples index previously measured quotas. The new routing operations still need their own latency measurements.

| Gate | Evidence available to the gate |
|---|---|
| MSR | Lower maximum softmax probability gets priority |
| FE-Lite | Archived distilled score from the pooled LF representation and 13 summaries |
| FE-Rescue | Archived score from the conditional teacher projected to the same student architecture |
| Pooled | FE-Lite plus a fitted correction from its 13 summaries |
| Spatial | Pooled correction inputs plus 11 summaries of class evidence across the final 7×7 map |
| Intermediate | Pooled correction inputs plus 384 channel means and eight activation summaries from layer2 and layer3 |
| Combined | All three correction input blocks |

The [feature code](dynamics/fidelity_spatial_model.py) applies the original classifier weights for the top five global classes to each spatial location. It checks that the mean local class scores, including bias, reproduce the global logits. Summary features measure dispersion, concentration of absolute evidence, overlap and how often a competing class wins locally. The intermediate summaries describe variation and concentration of channel energy. All features come from the LF forward. Intermediate blocks have no classifier or stopping decision. Only compact summaries and channel means are stored.

Each new head learns a correction to Lite using the signed change in correctness. For a training case with partner $j$ the response is

$$
C_{H_j} - C_L - s^{\mathrm{inner}}_{\mathrm{Lite},j}.
$$

Regenerate the inner Lite predictions with both the outer fold and the case's inner fold excluded. Fit its FE-23 teacher by cross-fitting again on the other three folds. Standardize predictors on the four outer training folds only. Ridge regression fits a lineage-weighted shared response and deviations for each partner. The mean squared loss uses penalties 0.1 for summaries and 1 for the 384 channel means, multiplied by 10 for deviations. The intercept is unpenalized. Add the estimated correction to the original held-out Lite score. All four corrections share this loss and training procedure. Comparing Combined with Pooled isolates the added information.

## Reading the outputs

- `summary.md` and `comparison.png` / `comparison.svg` report the comparison. The primary plot shows matched-call gains and a 30-partner heatmap at 2×.
- `pooled.csv` gives accuracy, corrections, harmful switches, shared outcomes, calls exchanged with Lite and paired differences in percentage points. Weight each lineage equally and partners equally within a lineage. Counts of wins, ties and losses use unweighted partner comparisons. Zero-call partners remain in the panel.
- `by_partner.csv` covers each HF model. `by_fold.csv` shows lineage-weighted variation across outer folds. Training sets overlap, so the five folds are descriptive. The reference oracle knows the labels and maximizes accuracy with **exactly** the same number of calls, including any unavoidable harmful replacements.
- `quotas.csv` contains the 180 inherited capacity decisions. Use `k_lite` as the common quota. `features/` stores the ordered blocks, checks and metadata. `scores/` stores the four out-of-fold priority matrices and fold IDs.
- `mode=within_fold` is primary. Filter the original shuffled order within each held-out fold and form 20 batches of 100 per fold. `mode=shortlist` limits only the four corrections to Lite's first $\min(2k,100)$ candidates before selecting $k$. Training remains unchanged. `mode=legacy` reproduces the original mixed-fold shuffling and verifies both archived control gains in every partner–budget cell. Ties preserve batch order.

This is an exploratory development screen. A positive 2× point estimate against both Lite and Rescue motivates a separate live benchmark. No final all-data fit, test evaluation or new latency claim is made here.
