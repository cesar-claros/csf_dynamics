# Direct Conditional Fidelity Estimation

FE-Conditional predicts whether a fixed HF partner can correct a ResNet-18 mistake and whether it might spoil a correct prediction. It learns directly from LF logits, pooled features and paired correctness labels. The [frozen protocol](dynamics/frozen/fidelity_conditional.json) compares FE-Conditional, [FE-Rescue](FIDELITY_RESCUE.md), [FE-Lite and FE-Direct](FIDELITY_SUPERVISION.md) and a [fixes-only oracle](FIDELITY_ORACLE.md). The same ImageNet-1k test panel has been examined in earlier experiments. Treat the results as exploratory.

## Run on the HPC

Update the code repository on the login node.

~~~bash
git pull --ff-only origin main
git submodule update --init --recursive
~~~

Use one exclusive **NVIDIA A100 80GB PCIe** inside the previous x9 or `csf_dynamics_env.sif` environment. Keep the previous torchvision cache with all 31 checkpoints, ImageNet tree in `$IMAGENET1K_DIR` and results parent in `$DYN_ROOT`. These paths must be visible in the container. Keep the full directories `fidelity_panel`, `fidelity_distillation` and `fidelity_supervision` intact. No laptop outputs, smoke folders, earlier raw oracle table or new HF test pass are required. If the original FE-Rescue development fit is present, the runner verifies and uses it. Otherwise it reconstructs that control from the original development archives.

From the checkout, run the preflight and a development-only smoke test. The smoke test fits all 30 heads and benchmarks ResNet-50 and ViT-B/32 at 1, 20, 50 and 100 calls with three calibration and three audit rounds.

~~~bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python -u -m dynamics.fidelity_conditional --check \
    --imagenet-dir "$IMAGENET1K_DIR" --out-root "$DYN_ROOT" &&
python -u -m dynamics.fidelity_conditional --smoke --workers 8 \
    --imagenet-dir "$IMAGENET1K_DIR" --out-root "$DYN_ROOT"
~~~

Wait for `[conditional] smoke complete`. Launch the full run in the active allocation. Allow several hours for the two complete calibration curves across 30 HF models. `nohup` keeps the process running after a terminal disconnect while the allocation and container remain active.

~~~bash
nohup python -u -m dynamics.fidelity_conditional --workers 8 \
    --imagenet-dir "$IMAGENET1K_DIR" --out-root "$DYN_ROOT" \
    >> dyn_fidelity_conditional.log 2>&1 &
tail -f dyn_fidelity_conditional.log
~~~

The job saves its fitted heads and one timing record per completed partner. After interruption, use the same command, code, paths, GPU type and environment. It validates the saved work and restarts any incomplete block. Use a new `--out PATH` for an independent run. The smoke and full directories are independent.

Once `[conditional] complete` appears, review the summary and copy the new results together.

~~~bash
cat "$DYN_ROOT/fidelity_conditional/summary.md"
tar -czf dyn_fidelity_conditional.tgz -C "$DYN_ROOT" \
    fidelity_conditional fidelity_conditional_smoke
~~~

## CPU modes

For a development-only fit, use the original LF checkpoint in the torchvision cache. Alternatively pass `--lf-checkpoint /path/to/resnet18-f37072fd.pth`. The runner checks its entire SHA-256 against the panel. This mode reconstructs the full logits from the archived 512 features using the original classifier and checks agreement with the saved summaries and top-1 predictions. The default full job also does this automatically.

~~~bash
python -u -m dynamics.fidelity_conditional --fit-only --out-root runs \
    --out runs/fidelity_conditional_dev
~~~

For replay, put the completed HPC directory alongside the three original archives. No images or model checkpoints are needed. The plotting command can also run on its own with the study CSVs.

~~~bash
python -m dynamics.fidelity_conditional --out-root runs --replay
python -m dynamics.plot_fidelity_conditional --out runs/fidelity_conditional
python -m pytest -q tests/test_fidelity_conditional.py tests/test_fidelity_rescue.py
~~~

## Conditional model

Let $L$ and $H_j$ denote the indicators of a correct LF and HF prediction for a fixed partner $j$. Use three binary logistic regressions at inference.

| Head | Training examples | Positive outcome |
|---|---|---|
| $e=P(L=0\mid x)$ | All cases | LF error |
| $q_j=P(H_j=1\mid L=0,x)$ | LF errors | HF corrects the error |
| $r_j=P(H_j=0\mid L=1,x)$ | LF successes | HF introduces an error |

Shared errors provide the negative labels for $q_j$. The probability of a shared error is $e(1-q_j)$. Rank each batch by the expected change in accuracy

$$
g_j(x)=e(x)q_j(x)-[1-e(x)]r_j(x).
$$

The gate combines 512 pooled LF features, all 1,000 class logits, 13 existing FE-Lite summaries and 169 summary hinges. Raw logits are an affine function of the pooled features, so this block changes regularization and adds no independent information. On each fitting fold, compute summary knots, means and scales from the training partition. Minimize mean binary cross-entropy on the relevant subset plus half the weighted squared norm of standardized slopes. Penalties are 1 for pooled features, 2 for class logits and 0.001 for summaries and hinges. Intercepts are free. Each score uses the original LF pass alone. Teacher targets, other student scores and HF predictions never enter the conditional fit as features.

Use the original five folds for excluded-fold gains and the final 10,000 images for the refit. The portable model stores 61 affine outputs in the order $e$, the 30 correction logits and the 30 harm logits. The deployed gate stages three outputs for one partner. Use the FP32 logits and features of the same ResNet-18 forward pass.

~~~python
import numpy as np
from dynamics.fidelity_conditional_model import Gate, Model

with np.load("runs/fidelity_conditional/fe_conditional.npz", allow_pickle=False) as w:
    model = Model(w["knots"], w["coef"], w["bias"])
    j = w["hf"].tolist().index("resnet50-v1")

gate = Gate(model, j, logits.device)
priority, probabilities = gate.score(logits, features)
~~~

## Latency comparison and oracle

The primary estimate is **FE-Conditional minus FE-Rescue accuracy at 2× original LF p90** with each architecture's full affordable quota. The original LF p90 is 17.644381 ms per 100 images. The cap is 35.288762 ms. Evaluate all 30 partners at 1×, 1.25×, 1.5×, 2×, 3× and 4×.

1. Interleave fresh timing of FE-Conditional and FE-Lite at every count from 1 to 100 on 25 common development batches. Time synchronized FP32 inference, scoring, sorting, gathering, HF and merging. Bypass scoring at zero calls. FE-Rescue, FE-Direct and FE-Lite have identical single-head operations and share the new FE-Lite calibration curve. FE-Conditional pays for all three probabilities and their combination.
2. Lock three policies without interpolation. `capacity` takes the maximum affordable count per architecture. `matched` takes the maximum count affordable for both architectures, using their set intersection even when timings are nonmonotone. `optimized` maximizes each gate's out-of-fold accuracy over its own feasible counts, preferring fewer calls on ties.
3. Audit the actual four gates at their selected counts on 25 disjoint development batches. Include LF, direct HF, the isolated gate with ranking and the LF-plus-gate prefix. Report overruns and the jointly passing subset without changing decisions.
4. Lock the timing files and policies before opening test predictions. Reuse the paired LF and HF outcomes. Run ResNet-18 once per test batch for the live scores and retain features and logits. Verify the actual control rankings against the original Lite, Direct and projected Rescue priorities.
5. For the common capped oracle, let $F$ count the available fixes in a batch. Choose the largest measured count at most $F$ affordable on either price curve, then call HF only on fixes. This is an outcome-aware reference. Each architecture's own strict oracle is reported separately. With nonmonotone prices the strict oracle can fall below a policy that pads calls with neutral cases. The slot bound allows up to the maximum affordable count and always upper-bounds the corresponding gate.

Weight each lineage equally and each partner equally within its lineage. Use 2,000 shared bootstrap resamples of 400 whole test batches. Pointwise paired 95% intervals condition on the fitted gates, measured prices and locked policies.

## Output guide

| Files in `fidelity_conditional/` | Contents |
|---|---|
| `fe_conditional.npz`, `fit/` | Portable weights, development logits, OOF priorities, correction probabilities and fitted FE-Rescue parameters |
| `development.csv`, `development_by_partner.csv` | OOF results at historical FE-Lite quotas, before any new timing. These are ranking checks only. |
| `run.json`, `raw/`, `policy_lock.json` | Hardware, code, calibration, audit and policy provenance |
| `latency.csv`, `policies.csv`, `overhead.csv` | p50 and p90 timings, quotas, independent audit checks and gate overhead |
| `test/` | Frozen 40,000-row LF logits and pooled features, all gate priorities, conditional probabilities and validation checks |
| `summary.md`, `pooled.csv`, `by_partner.csv` | Three policies × six budgets × 30 partners, paired intervals, oracle gaps, fixes, harms, neutral calls and HF usage |
| `diagnostics.csv`, `diagnostics_by_partner.csv` | AUROC, average precision and probability Brier scores on the relevant LF outcomes |
| `development`, `capacity`, `matched`, `optimized` plots | PNG and SVG comparisons. Test whiskers show paired intervals. |

Positive `vs_*_pp` values favor FE-Conditional. `oracle_gap_pp` is the common strict oracle minus FE-Conditional. Individual `*_strict_gap_pp` columns use each architecture's own affordable counts. The percentage of calls is also the mean count per batch of 100. The joint audit subset can change with budget and rule.
