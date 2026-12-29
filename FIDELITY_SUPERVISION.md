# Direct supervision versus distilled FE-Lite

Does training the same lightweight gate on FE-23 predictions improve accuracy over training it directly on observed switching outcomes? The [frozen protocol](dynamics/frozen/fidelity_supervision.json) fixes this follow-up after the FE-Lite analysis and before the direct student run. The ImageNet-1k test panel has already been examined. Interpret the comparisons as exploratory.

## Run on the HPC

Use the code repository, the x9 or `csf_dynamics_env.sif` environment from the previous job, the same torchvision checkpoint cache and one exclusive **NVIDIA A100 80GB PCIe**. The prior GPU model is checked because both policies share its measured latency curve. All 30 HF checkpoints are needed for the short live audit. There is no FE-23 reference fit or HF test inference.

Keep the original `fidelity_panel` and full `fidelity_distillation` directories intact under `$DYN_ROOT`. The earlier smoke folder and analysis outputs are unnecessary. The code verifies the exact archived run and policy digests. Use `IMAGENET1K_DIR` for the same ImageNet root. From the code checkout, update the repository where GitHub is accessible.

~~~bash
git pull --ff-only origin main
git submodule update --init --recursive
~~~

Inside the allocation, check the environment and inputs.

~~~bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python -u -m dynamics.fidelity_supervision --check \
    --imagenet-dir "$IMAGENET1K_DIR" --out-root "$DYN_ROOT"
~~~

Run a development-only smoke test with ResNet-50 and ViT-B/32. This uses the original full price curves and three new audit rounds. The output is `fidelity_supervision_smoke`. Check for `[supervision] smoke complete` before starting the full run.

~~~bash
python -u -m dynamics.fidelity_supervision --smoke --workers 8 \
    --imagenet-dir "$IMAGENET1K_DIR" --out-root "$DYN_ROOT"
~~~

Run all 30 partners inside the active allocation. If interrupted, run the same command again. It verifies the fit and completed blocks and repeats the interrupted block. Use a new `--out` directory to change the code or environment between runs.

~~~bash
nohup python -u -m dynamics.fidelity_supervision --workers 8 \
    --imagenet-dir "$IMAGENET1K_DIR" --out-root "$DYN_ROOT" \
    >> dyn_fidelity_supervision.log 2>&1 &
tail -f dyn_fidelity_supervision.log
~~~

After `[supervision] complete`, read the summary and archive both runs.

~~~bash
cat "$DYN_ROOT/fidelity_supervision/summary.md"
tar -czf dyn_fidelity_supervision.tgz -C "$DYN_ROOT" \
    fidelity_supervision fidelity_supervision_smoke
~~~

To regenerate the reports on CPU, place `fidelity_supervision`, `fidelity_distillation` and `fidelity_panel` under the same parent. The following command uses `runs/`. It needs no GPU, checkpoints or ImageNet images.

~~~bash
python -m dynamics.fidelity_supervision --replay --out-root runs
~~~

## Compare with the oracle

Once the full supervision run finishes, the [CPU oracle analysis](FIDELITY_ORACLE.md) compares both students with the best switches available for each LF/HF pair. It writes separate results under `$DYN_ROOT/fidelity_oracle/`.

~~~bash
python -u -m dynamics.fidelity_oracle --out-root "$DYN_ROOT" --require-direct
~~~

## What changes

- **FE-Lite** uses its original frozen coefficients, out-of-fold development scores and saved test priorities. This student learned the continuous cross-fitted predictions of FE-23.
- **FE-Direct** uses observed HF correctness minus LF correctness. A fix is +1, a harm is −1, and both other cases are zero. It fits all 30 partner targets in one solve. No teacher outputs enter this loss.
- Both use the same `fidelity_student.fit`, 512 ResNet-18 features, 13 summaries, quantile hinges, training-fold normalization, penalties and deployed FP32 gate. The development folds and shuffled batches of 100 are unchanged. Each fold's direct predictions use the other 8,000 rows. The final direct fit uses all 10,000 development images.

The original archive lacks the LF features. The runner regenerates them and checks that fitting the original targets reproduces the frozen FE-Lite priorities on development. It retains these packed development inputs with the direct fit. It obtains direct test priorities from the live LF model only after locking the choices and audit. It reuses all original LF and HF decisions on the same 40,000 test images.

## Equal latency and fresh audit

The primary estimate is **FE-Lite minus FE-Direct top-1 accuracy in percentage points at 2× LF p90, with identical largest affordable quotas**. A positive value favors distillation. The original LF p90 is 17.644381 ms per batch. The primary cap is 35.288762 ms.

The code applies the archived FE-Lite p90 price at each quota to both gates because their inference operations and batch shapes are identical. These are shared calibration prices. New live measurements check whether each selected configuration meets its cap. The two scores can send different images to HF.

| Rule | Choice at each of 1×, 1.25×, 1.5×, 2×, 3× and 4× LF latency |
|---|---|
| `capacity` | Use the largest measured affordable count for both gates. This isolates ranking at a quota chosen without accuracy labels. |
| `matched_lite` | Give both gates the original development-selected FE-Lite count. |
| `optimized` | Each gate maximizes its own out-of-fold accuracy over the same affordable counts. Prefer fewer calls on ties. |

Each positive quota pays for LF, scoring, sorting, gathering, HF and merging. The zero-call action bypasses the gate. The audit times both heads in randomized order at the union of the selected quotas on the original 25 development audit batches. It also measures LF, direct HF, each isolated gate and each LF-plus-gate prefix. Audit times never change the selected policies. Compare the all-partner results with the subset for which both fresh p90s fit the cap. The subset can vary by rule and budget.

Accuracy pools the represented lineages equally and models equally within each lineage. The 2,000 paired bootstrap draws resample complete test batches. The pointwise 95% intervals condition on the fitted models and measured decisions. An interval containing zero leaves the direction unresolved. No equivalence margin was chosen.

## Outputs

| File under `fidelity_supervision/` | Contents |
|---|---|
| `summary.md` | Primary comparison, independent audit and all caps |
| `pooled.csv` | Accuracy, HF use, paired intervals, wins, ties, losses and overruns for all partners and jointly passing subsets |
| `accuracy.csv` | 540 paired rows across 30 partners, six caps and three rules |
| `fixed20.csv`, `fixed20_pooled.csv` | Accuracy and paired intervals at 20 calls regardless of cost, plus selection overlap by partner |
| `policies.csv` | Shared prices, development choices and separate live audit p50 and p90 times |
| `latency.csv`, `overhead.csv` | Operation timings and paired gate overheads |
| `run.json`, `raw/`, `policy_lock.json` | Frozen choices, raw timing samples, fresh LF reference by session and file digests |
| `direct/`, `test/` | Direct model, packed LF development inputs, folds, out-of-fold scores and direct test priorities |

In the optimized comparison, `ranking_pp` compares both gates at the FE-Lite count. `quota_pp` measures how FE-Direct accuracy changes from its own count to that count. They sum to `delta_pp`. The quota term is identically zero for both equal-count rules.
