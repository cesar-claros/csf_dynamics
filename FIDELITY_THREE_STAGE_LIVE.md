# End-to-End Three-Stage Latency on the HPC

Use one exclusive **NVIDIA A100 80GB PCIe** inside the same x9 or `csf_dynamics_env.sif` environment as the conditional and Hybrid studies. This experiment times ResNet-18 → ResNet-34 → one of the remaining 29 HF partners alongside separate direct FE-Lite and FE-Rescue runs. The [three-stage model](FIDELITY_THREE_STAGE.md) is unchanged. The [live protocol](dynamics/frozen/fidelity_three_stage_live.json) specifies the measured search, audit and oracle.

## Run on the HPC

In the existing code checkout on the login node, update the repository.

~~~bash
git switch main
git pull --ff-only origin main
git submodule update --init --recursive
~~~

In the GPU allocation, enter the project container and return to the code checkout. Export `DYN_ROOT` as the parent of the four complete archives below and `IMAGENET1K_DIR` as the ImageNet tree used for the panel. Keep the original 31 torchvision checkpoints visible through the same Torch cache. Use the same Python environment as FE-Hybrid. If the packages in `requirements-hpc.txt` are installed under `DYN_ENV`, the launcher adds it to `PYTHONPATH`.

- `$DYN_ROOT/fidelity_panel`
- `$DYN_ROOT/fidelity_distillation`
- `$DYN_ROOT/fidelity_supervision`
- `$DYN_ROOT/fidelity_conditional`

The full archives include manifests, development fits, calibration blocks and test caches. The runner reconstructs the small second head from those inputs on CPU. There is no laptop fit to upload. The smoke run and full run have separate outputs and fresh timing samples.

~~~bash
nvidia-smi
nohup bash run_fidelity_three_stage.sh >> dyn_fidelity_three_stage.log 2>&1 &
tail -f dyn_fidelity_three_stage.log
~~~

The [launcher](run_fidelity_three_stage.sh) checks the inputs, runs the development-only smoke test on ResNet-50 and ViT-B/32 and starts the full job if both checks succeed. It prints the summary after `[three-stage] complete`. Keep the allocation active. Stopping `tail` leaves the job running. Rerun the same launch command after an interruption. An advisory lock prevents simultaneous writers. Run one timing job per GPU.

The recommended search scheduled 24,727 complete calibration paths on the local archives. Each path gets 25 timed batches plus three warmups. Allow around 13 GPU-hours plus setup and scheduling margin. This planning estimate sums prior batch-cost estimates over the schedule. Actual elapsed time may differ. An allocation of 18–24 hours leaves room for variation. For shorter allocations, the run saves blocks of up to 160 paths and resumes from the last completed block.

### Collect the Results

After completion, check the summary and collect both output directories. The local log lives alongside the compressed file.

~~~bash
cat "$DYN_ROOT/fidelity_three_stage_live/summary.md"
tar -czf dyn_fidelity_three_stage.tgz -C "$DYN_ROOT" \
  fidelity_three_stage_live fidelity_three_stage_smoke
~~~

### Alternative Commands

The individual steps below are equivalent to the launcher. They also let you stop after the smoke test. Run them from the checkout with the project environment active.

~~~bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg
cmd=(python -u -m dynamics.fidelity_three_stage_live
     --out-root "$DYN_ROOT" --imagenet-dir "$IMAGENET1K_DIR" --workers 8)
"${cmd[@]}" --check &&
"${cmd[@]}" --smoke &&
"${cmd[@]}" --live
~~~

To measure every possible ordered count pair, use this separate launch **instead of** the recommended run. It requires substantially more time, roughly five GPU-days based on the archived curves. It writes `fidelity_three_stage_live_exhaustive`. Use that name in the collection commands and add `--exhaustive` to a replay. This mode measures 155,150 configurations including both direct gates.

~~~bash
nohup bash run_fidelity_three_stage.sh --exhaustive \
  >> dyn_fidelity_three_stage_exhaustive.log 2>&1 &
~~~

CPU planning needs the source archives. Replay additionally needs the full live output from the same code version. Replay verifies calibration blocks, quota selection, audits, the saved test scores and the input locks. The plotting command alone reads the result CSVs.

~~~bash
python -m dynamics.fidelity_three_stage_live --plan --out-root "$DYN_ROOT"
python -m dynamics.fidelity_three_stage_live --replay --out-root "$DYN_ROOT"
python -m dynamics.plot_fidelity_three_stage_live --out "$DYN_ROOT/fidelity_three_stage_live"
python -m pytest -q tests/test_fidelity_three_stage.py tests/test_fidelity_three_stage_live.py
~~~

## What the Timer Measures

Start from a batch of 100 images resident on the GPU. Synchronize immediately before and after inference and record elapsed wall time. Use evaluation mode and FP32 with TF32 disabled. Each timed call includes the following work.

1. Run ResNet-18 once and form the initial predictions.
2. For the ordered path, run the first FE-Lite gate, sort and gather $m$ images, run ResNet-34, and merge its class IDs. With $h>0$, score those paid decisions together with their LF outputs, rank again, select $h$ of those images by original batch index, run the fixed HF model and merge its predictions.
3. For direct FE-Lite or FE-Rescue, use the corresponding deployed gate and run only the selected HF images. With no calls, every path returns plain ResNet-18.

The timer covers host launch overhead, gathers, sorting and GPU completion. File reads, transformations, input transfer, model loading and gate initialization are outside it. The original panel uses a shared input transform. In a physical sensing task, separate acquisition costs would need to be measured too.

## Budget Selection and Audit

The six caps are 1×, 1.25×, 1.5×, 2×, 3× and 4× one fresh LF-only p90, measured over 100 passes after 30 warmups. The anchor stays fixed on resume. Each candidate uses the same 25 ordered development batches. Operation order is randomized within each block. Each direct gate has its own calibration curve for counts 1 through 100. Only full-path measurements can make a positive count feasible.

The default nested search includes every MF-only quota and all pairs with up to 20 MF terminal fixes and 20 HF-only fixes, plus a spaced grid and the development winners over the five earlier cost scenarios up to 4.4×. A batch with $a$ MF fixes and $d$ HF-only fixes requires $(m,h)=(a+d,d)$. This rectangle replaces an initial limit of 20 total fixes that missed some oracle combinations in an offline check. The old estimates shortlist operations and support an additional audit of the old decisions. They never replace a live price. Unmeasured pairs are ineligible. The best affordable measured policy may differ from the optimum over the full grid.

Select the highest out-of-fold development accuracy using all 10,000 development images. Prefer fewer calls, then fewer HF calls. The primary cascade permits stopping at ResNet-34. A genuine split has $0<h<m$. The `both` control forces this split when feasible. The `mf` control stops at ResNet-34. The `best_two` and `flex` controls select one route per partner and cap using development performance. The frozen 2× primary contrast is cascade minus direct Lite. All results are exploratory given prior work on this test panel.

Lock the choices, then independently measure each selected path on 25 different development batches. A gate passes when its audit p90 is at or below the original shared cap. Family-weighted means of individual p90 values are descriptive. Check per-partner pass flags for feasibility. Even the LF bypass gets a fresh audit. Audit misses stay in the full results. No route is retuned after this check.

## Interpreting the Results

Only after locking all 29 partners does the experiment replay the paired test predictions and LF outputs on the original 400 shuffled test batches. This reuses the archived top-1 decisions to assess accuracy. Live timings come from actual model forwards on the separate development batches. Two thousand paired whole-batch bootstrap draws give pointwise 95% intervals conditional on prices, models and policies. Within a subset, represented lineages receive equal mass.

- `summary.md` and `budget_summary.csv` summarize accuracy, counts, caps and audit pass counts. `subset=all` retains all 29 partners. `subset=joint_audit` uses only partners where the three primary methods all met the cap on the independent audit. A missing joint row means zero passes.
- `pooled.csv` includes paired effects, oracle gaps and additional active and possible subsets. `by_partner.csv` contains the 174 individual comparisons. See `cascade_m`, `cascade_h`, `cascade_price_ms`, `cascade_audit_ms`, `cascade_pass` and `joint_pass`. Corresponding `proxy_*` fields retime the old base quotas at the new session's caps.
- `oracle_accuracy_pct` is the nested fixes-only reference using measured affordable counts. It pays for ResNet-34 on every HF case. `direct_oracle_accuracy_pct` uses the union of the affordable direct counts. Both know correctness and can vary counts per batch. They have no separately executable inference time. `slot_accuracy_pct` allows unused slots and `union_accuracy_pct` removes the budget entirely.
- `oracle_grid_uncertain_pct` counts the percentage of batches where some unmeasured pair could improve the nested oracle if affordable. `oracle_grid_max_extra_pp` bounds that improvement in points by treating all unmeasured pairs as free. A zero bound certifies that measuring additional pairs could not improve the fixes-only reference for those outcomes.
- `latency.csv`, `raw/`, `run.json`, `fit/`, `policies.csv`, `policy_lock.json` and `test/` retain operation samples, anchors, fitted weights, quota decisions and replay inputs. Keep hidden files when copying the run. The `figures/` directory holds the overview and partner heatmap in PNG and SVG.
