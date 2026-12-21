# Distilling FE-23 at Equal GPU Latency

Can a small ResNet-18 gate preserve enough of FE-23's routing advantage to outperform MSR under a common time cap? This experiment compares **FE-Lite, MSR, FE-8 and FE-23** for each of the 30 A16 HF partners. The [student protocol](dynamics/frozen/fidelity_distillation.json) extends the [original timing design](dynamics/frozen/fidelity_timing.json). The original test panel has already been examined. Treat this as an exploratory follow-up.

## Run on the HPC

From the root of the code repository, update the checkout where GitHub is accessible.

~~~bash
git pull --ff-only origin main
git submodule update --init --recursive
~~~

Use a single exclusive GPU in the same x9 or `csf_dynamics_env.sif` environment as the timing study. Prefer the original A100 80 GB PCIe. Keep the same checkpoint cache and ImageNet tree. `DYN_ROOT` is the parent of `fidelity_panel`. The runner verifies and copies the frozen teacher from `$DYN_ROOT/fidelity_timing/fit` when present. Otherwise it reconstructs the teacher from the panel's development files. It always measures new timings.

~~~bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
: "${DYN_ROOT:?Set the parent of fidelity_panel}" "${IMAGENET1K_DIR:?Set the ImageNet root}"
python -u -m dynamics.fidelity_distillation --check \
    --imagenet-dir "$IMAGENET1K_DIR" --out-root "$DYN_ROOT"
python -u -m dynamics.fidelity_distillation --smoke --workers 8 \
    --imagenet-dir "$IMAGENET1K_DIR" --out-root "$DYN_ROOT"
~~~

The check verifies CUDA, checkpoints, image lists, panel files and the optional teacher fit. The smoke run builds the teacher reference bank, fits all student heads and times ResNet-50 and ViT-B/32 at 1, 20, 50 and 100 calls. It stops after the development audit. Inspect `fidelity_distillation_smoke/imitation_oof.csv`, `overhead.csv` and `policies.csv` for functional checks. Keep smoke measurements separate from the full study.

After `[distill] smoke complete`, launch the full benchmark inside the GPU allocation. It has 300,000 timed calibration cascades, plus warm-ups, controls and audits. Allow more wall time than the original three-gate job. Keep the allocation active for the entire job.

~~~bash
nohup python -u -m dynamics.fidelity_distillation --workers 8 \
    --imagenet-dir "$IMAGENET1K_DIR" --out-root "$DYN_ROOT" \
    >> dyn_fidelity_distillation.log 2>&1 &
tail -f dyn_fidelity_distillation.log
~~~

Rerun the same command after an interruption. Completed HF blocks are verified and reused. The interrupted block starts over. The initial LF reference and fitted heads stay fixed. Each resumed block records the current LF p90. A file lock prevents concurrent writers. Changes to code, study design, hardware specification or fit require a separate `--out` folder.

After `[distill] complete`, read the report and package the results.

~~~bash
cat "$DYN_ROOT/fidelity_distillation/summary.md"
tar -czf dyn_fidelity_distillation.tgz -C "$DYN_ROOT" \
    fidelity_distillation fidelity_distillation_smoke
~~~

For CPU replay, put `fidelity_panel` and the complete `fidelity_distillation` folder under the same parent. This example uses `runs/`. The saved fit, raw timings, choices and test priorities suffice with the panel. Replay needs neither ImageNet pixels nor a GPU.

~~~bash
python -m dynamics.fidelity_distillation --replay --out-root runs
~~~

## What the student learns

For each development image and HF partner, the teacher estimates the expected change in correctness when switching from LF to HF. A correct HF prediction that fixes an LF error contributes +1 to that outcome. A switch that spoils a correct LF prediction contributes −1. The student regresses on the continuous, signed FE-23 prediction. It uses no hard labels in its loss.

- **LF inputs** come from one ResNet-18 forward. Concatenate its 512 pooled features with maximum softmax response, the top eight logits, the top logit's gaps to the next two, the feature norm and the feature mean. Regenerate these inputs because the panel retained scores and decisions only.
- **Student** uses a linear term for each input and 13 positive hinges for each of the 13 summaries. Fit quantiles and standardization on fitting rows only. Solve one multi-output ridge regression in FP64, with mean squared error penalties of 0.001 for the summary block and 1.0 for the feature block. The intercept is unpenalized. There is no student hyperparameter search.
- **Deployment** folds standardization into an FP32 head. One partner requires 694 slopes, a bias and 169 shared knots, or 3,456 bytes of persistent tensor data. It uses no reference bank, training rows, teacher calls or HF outputs to rank inputs.
- **Quota calibration** uses the original five class-balanced folds and fixed FE-23 penalties. For each held-out fold, refit the inner teacher on three of the other four folds to predict the fourth. Fit the student on those 8,000 cross-fitted targets and score the excluded 2,000 rows. This keeps the outer fold out of both levels. The final student uses all 10,000 rows and the original five-fold teacher predictions.
- **Parity checks** compare image IDs, labels, top-1 decisions and maximum softmax responses against the LF archive. On three development batches each deployed student head must agree numerically with the CPU implementation and share at least 95% of its top-20 selections. Student agreement with FE-23 is an outcome to measure.

## How to compare the gates

The endpoint is **FE-Lite minus MSR top-1 accuracy in percentage points at 2× LF p90**, pooled equally across lineages and equally within each lineage. Evaluate FE-8 and FE-23 contrasts and all six caps descriptively.

1. Measure a common LF-only reference from 100 warmed, synchronized calls. Set caps at 1, 1.25, 1.5, 2, 3 and 4 times that p90. Each batch contains 100 GPU-resident preprocessed images. The experiment excludes image decoding, transfers, training, reference fitting and sensor acquisition.
2. For each HF partner, randomize all four gates and controls within each round. Use three warm-ups per configuration and 25 calibration rounds. Every positive quota from 1 to 100 pays for LF, scoring, stable ranking, gathering images, HF inference and merging predictions. Zero calls bypass the gate. Direct HF is a separate reference.
3. At each cap choose the affordable quota with maximal total out-of-fold development accuracy. Prefer fewer calls on ties. Also record the largest affordable quota. Audit both on 25 disjoint development batches. Never revise choices after the audit.
4. Lock all policies and raw timing digests before reading test predictions or extracting test priorities. Apply the chosen quotas to 400 shuffled batches of 100. Reuse the archived LF and HF decisions for all four arms. Controls use archived scores, and FE-Lite uses regenerated LF inputs and the actual one-head FP32 implementation.
5. Use 2,000 paired test-batch bootstrap draws for pointwise 95% percentile intervals. They condition on the fits, partners, batch assignment and timing estimates. A calibrated p90 can miss its cap during the audit. Report all partners and the subset where both members of a contrast pass. Subsets can differ by contrast.

## Output guide

| Files under `fidelity_distillation/` | Interpretation |
|---|---|
| `summary.md`, `pooled.csv` | Primary paired comparison, absolute accuracy, average HF use, audit overruns and matched-use diagnostics |
| `contrasts.csv`, `by_partner.csv` | FE-Lite minus each control, with paired intervals and audit status |
| `accuracy.csv` | 720 cells with calls, LF and direct HF references, ranking and quota effects versus MSR |
| `full_capacity_*.csv` | Same evaluation when spending the largest affordable quota |
| `imitation_oof.csv`, `imitation_test.csv` | Teacher RMSE, Spearman correlation, top-20 overlap, accuracy for each gate at exactly 20 calls |
| `overhead.csv`, `latency.csv` | Isolated gate time, paired LF increment and timing quantiles by operation |
| `policies.csv`, `policy_lock.json`, `raw/`, `run.json` | Caps, quotas, independent audits, full timing samples and run provenance |
| `fit/`, `student/`, `test/` | Verified teacher, student coefficients and OOF priorities, held-out student priorities and parity checks |

At the student's quota, compare FE-Lite with MSR at the same number of calls. This difference estimates the ranking contribution. Changing MSR's own quota to the student's quota accounts for the remaining difference. Matched-use comparisons can exceed the cap and serve only as diagnostics.
