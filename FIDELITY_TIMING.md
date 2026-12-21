# GPU Time Budgets for MSR, FE-8 and FE-23

This experiment measures inference latency on one GPU and replays accuracy on the 40,000 held-out images of the A16 panel. The [protocol](dynamics/frozen/fidelity_timing.json) fixes the choices before timing. This is an exploratory comparison on a previously examined panel.

## Run on the HPC

Update the code checkout where GitHub is accessible.

~~~bash
git pull --ff-only origin main
git submodule update --init --recursive
~~~

Use one **exclusive GPU** in the same x9 or `csf_dynamics_env.sif` environment as the panel. Prefer the original A100. Keep the same torchvision cache, ImageNet tree and results parent. Use consistent CPU allocations and thread settings. The runner verifies the cached weights and does no downloads. The full `$DYN_ROOT/fidelity_panel` directory must be present. No laptop FE files are needed.

~~~bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python -u -m dynamics.fidelity_timing --check \
    --imagenet-dir "$IMAGENET1K_DIR" --out-root "$DYN_ROOT"
~~~

The check verifies CUDA, imports, checkpoint hashes, image lists, panel manifests, development exports and the presence of test exports. The optional smoke run uses ResNet-50 and ViT-B/32 at 1, 20, 50 and 100 HF calls. It needs the full LF training reference to measure FE-23. It writes only development results to `fidelity_timing_smoke`. Wait for it to finish before launching the full study.

~~~bash
python -u -m dynamics.fidelity_timing --smoke --workers 8 \
    --imagenet-dir "$IMAGENET1K_DIR" --out-root "$DYN_ROOT"
~~~

Launch the full experiment inside the active GPU allocation. Rerunning the command reuses complete partner files and repeats an interrupted partner.

~~~bash
nohup python -u -m dynamics.fidelity_timing --workers 8 \
    --imagenet-dir "$IMAGENET1K_DIR" --out-root "$DYN_ROOT" \
    > dyn_fidelity_timing.log 2>&1 &
tail -f dyn_fidelity_timing.log
~~~

After `[timing] complete`, read the report and package the data.

~~~bash
cat "$DYN_ROOT/fidelity_timing/summary.md"
tar -czf dyn_fidelity_timing.tgz -C "$DYN_ROOT" fidelity_timing
~~~

Use `--out /path/to/new_directory` for a separate run, including a different GPU type. Keep `--out-root` pointing at the parent of the original panel. A lock rejects concurrent writers. Changes to the FE fit, hardware specification, protocol or benchmark source invalidate resume. Restarting reconstructs the resident reference bank and retains the original time caps.

For offline replay put `fidelity_timing` and `fidelity_panel` under the same parent. The following uses the local `runs` directory. No ImageNet files, weights or CUDA device are needed.

~~~bash
python -m dynamics.fidelity_timing --replay --out-root runs
~~~

## What each measurement includes

- **LF** is ResNet-18 and its top-1 decision for 100 preprocessed GPU-resident images. **HF** is a direct full-batch call to the partner.
- **Gate** starts from the LF output. It measures online scores, any FE transform and partner head, and stable ranking. MSR computes the negative maximum softmax response. FE-8 uses eight logit scores. FE-23 also uses the feature vector from that LF pass and all fifteen feature scores, including the full 100,000-row kNN search.
- **Prefix** starts from images and computes LF, its prediction and the gate. Subtracting the LF time in the same round estimates the incremental latency. Negative differences are retained as timing noise.
- **Cascade** starts from images, executes the prefix, gathers the top `k` rows, runs HF on them and scatters the HF decisions into the LF predictions. Every positive quota, including 100, pays for this path. At zero the policy returns LF directly.

Networks use FP32 with AMP and TF32 disabled. Scores and fitted heads follow the panel's double-precision recipes. The timer synchronizes CUDA before and after each operation and records wall milliseconds including host launch time. Image decoding, preprocessing, host-to-device transfer, checkpoint loading, training and reference fitting are outside the timer. The results describe this implementation and batch size on the measured hardware. There is no separate sensor or network acquisition in this panel.

## How the budget is enforced

1. Reconstruct the frozen FE fit from all 10,000 development cases and check the original penalty choices. Build the FE-23 bank from the training reference. Require Spearman correlation of at least 0.995 per live score and top-20 route overlap of at least 95% per gate and partner against the development archive across three batches. Allow at most one native versus archived top-1 discrepancy per network on those 300 cases.
2. Set one common cap at each of 1, 1.25, 1.5, 2, 3 and 4 times the p90 of 100 warmed LF-only calls. The focal comparison is FE-23 minus MSR at 2×. Latency is the compute budget proxy.
3. For each partner, warm every shape three times. Run 25 calibration rounds on distinct shuffled development batches. Randomize operation order each round. Measure every integer quota from 1 through 100 for all three gates. Compare complete cascade p90 with the cap, allowing irregular timing curves. This is 225,000 timed calibration cascades plus warm-ups, controls and audits.
4. Among feasible quotas and the LF-only bypass, choose the one with the most correct out-of-fold development predictions. Prefer fewer calls on ties. The largest feasible quota is recorded separately. Direct HF is a reference and never enters this selection.
5. Recheck both the chosen actions and the largest feasible quotas on 25 disjoint development batches. Retain the original choices and report overruns. A p90 budget allows individual batches to exceed the cap.
6. Lock choices and timing digests before reading held-out outcomes. Apply the quotas to 400 shuffled batches of 100 using the archived LF scores and paired predictions. Rank independently within each batch and resolve ties by shuffled position. This preserves the earlier archived head decisions. Accuracy comes from replay, while time comes from live model executions. The earlier FE analysis ranked the entire test split at once.

## Read the results

Start with `summary.md`. Check audit overruns before interpreting a difference as achievable at a cap. Compare the full panel with the two-gate audit subset, whose partner composition can differ by contrast.

| File | Contents |
|---|---|
| `overhead.csv` | Gate p50 and p90, µs/image, paired prefix increment and relative LF cost |
| `latency.csv` | All operation and quota p50 and p90 times, split by calibration and audit |
| `policies.csv` | Caps, largest feasible and chosen quotas, audit times and overrun flags |
| `accuracy.csv` | All 540 cells with test calls, LF and direct HF references |
| `pooled.csv` | Equal-lineage performance, mean HF use, bypasses and overrun counts |
| `contrasts.csv` | Pairwise differences for all partners and pairs passing both audits |
| `by_partner.csv` | Pairwise differences and intervals for each HF model and budget |
| `full_capacity_*.csv` | Parallel accuracy, pooled, contrast and partner tables using every affordable HF call |
| `run.json`, `raw/`, `fit/`, `policy_lock.json` | Environment, LF reference, parity checks, timings, refit and decision records |

For each FE row in the accuracy tables, `ranking_gain_vs_msr_pp` compares FE with MSR at FE's quota. The `quota_effect_vs_msr_pp` column measures how MSR changes from its own quota to that quota. Their sum is FE minus MSR under the common cap. Matched-quota MSR is an accounting comparison and may itself exceed the cap.

Accuracy differences are in percentage points. The 95% pointwise percentile intervals use 2,000 paired resamples of whole test batches with the same draws across all comparisons. Each represented lineage has equal weight, divided equally among its included models. The intervals condition on the fitted gates, observed timings, selected quotas and grouping of images. They exclude variation from refitting or repeating the benchmark on another GPU.
