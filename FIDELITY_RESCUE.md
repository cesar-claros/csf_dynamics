# FE-Rescue

Can a fixed high-fidelity model correct a particular ResNet-18 error? FE-Rescue learns that conditional probability and uses it to train a lightweight gate for each of the 30 partners. The [protocol](dynamics/frozen/fidelity_rescue.json) fixes the primary comparison, losses, splits and timing assumption before the new fits. The original test panel has been examined, so these comparisons are exploratory.

## Reproduce the experiment

From the code checkout, use the project Python environment. Keep the full `fidelity_panel`, `fidelity_distillation`, `fidelity_supervision` and `fidelity_oracle` runs together under `runs/`. The [supervision run](FIDELITY_SUPERVISION.md) supplies packed LF development rows, direct priorities and the old policies. The [oracle run](FIDELITY_ORACLE.md) must include the supervision comparison. The smoke archives are unnecessary. This CPU analysis needs no images, model checkpoints or GPU.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m dynamics.fidelity_rescue --out-root runs --freeze-only
python -m dynamics.fidelity_rescue --out-root runs --replay
python -m dynamics.plot_fidelity_rescue --out runs/fidelity_rescue
python -m pytest -q tests/test_fidelity_rescue.py
~~~

Omit both mode flags to fit and evaluate in sequence. `--freeze-only` ends after writing the weights and quotas. `--replay` requires a matching fit and policy lock. Use `--out PATH` on both commands to keep a separate run. The runner checks the archived folds, original runs, student bases, price curves and test manifests. It verifies all 1,080 original FE-Lite and FE-Direct rows against the archived oracle analysis before publishing tables. Changing the frozen protocol or fit code requires a new output directory.

## Learning to switch

For LF-only information \(x\), let \(L\) and \(H_j\) indicate that ResNet-18 and its fixed HF partner \(j\) predict correctly. Train penalized logistic regressions on the 23 LF confidence scores.

| Estimate | Rows used | Positive label |
|---|---|---|
| \(e(x)=P(L=0\mid x)\) | All development cases | LF wrong |
| \(q_j(x)=P(H_j=1\mid L=0,x)\) | LF errors | HF corrects the error |
| \(r_j(x)=P(H_j=0\mid L=1,x)\) | LF successes | HF spoils a correct answer |

A shared error is a negative example for \(q_j\). Its predicted probability is \(e(1-q_j)\). The expected change in accuracy from switching is

\[
g_j(x) = E[H_j-L\mid x] = e(x)q_j(x) - [1-e(x)]r_j(x).
\]

A fix earns one, a harm loses one and agreement in correctness earns zero. A shared error can still consume one of the scarce calls. For each fixed partner and quota, rank the batch by descending predicted gain. Fit the teacher using training-fold empirical mid-ranks, the existing hinge basis and standardized inputs. The loss for each logit is mean binary cross-entropy on its subset plus \(0.01\lVert w\rVert_2^2/2\), with a free intercept.

For the ablation, replace \(q_j(x)\) with that partner's correction frequency on training-fold LF errors. Keep the error and harm models and repeat the same compression. The comparison tests the value of instance-dependent correctability within this design. The full teacher is a quota-matched diagnostic with no latency claim.

## One lightweight gate per partner

The two archived students share the same basis of 512 pooled LF features, 13 summaries and 169 hinges. Fit a ridge map with penalty 0.01 and a free intercept from the 60 standardized out-of-fold FE-Lite and FE-Direct scores to the cross-fitted gains. All 60 scores are functions of LF input alone. All partners contribute training information. For an affine score bank \(Z=\Phi W+b\) and projection \(ZA+c\), store \(WA\) and \(bA+c\). At inference a single partner needs just 169 knots, 694 slopes and one bias in FP32. The gate evaluates one score using the existing `fidelity_student.Gate`.

Use the five original development folds. When selecting a quota, rebuild teacher and base scores inside each outer training set. The inner FE-Lite fit also excludes the inner validation fold when building its own teacher targets. Use all 10,000 development cases for the final projection and refit. Lock 540 policies before opening the 40,000 test outcomes and student test priorities.

The diagnostic head learns the logit of \(q_j\) on LF errors. Apply a sigmoid to obtain its probability. It runs separately. The latency comparison charges just the signed-gain head.

~~~python
from pathlib import Path

import numpy as np

from dynamics import fidelity_student as student

with np.load(Path("runs/fidelity_rescue/fe_rescue.npz"), allow_pickle=False) as weights:
    j = weights["hf"].tolist().index("resnet50-v1")
    head = student.Student(weights["knots"], weights["coef"], weights["bias"])

# logits and features are FP32 outputs of the same ResNet-18 forward pass.
gate = student.Gate(head, j, logits.device)
priority = gate(logits, features)
~~~

For the full run directory, `dynamics.fidelity_rescue.load_student(path)` checks the frozen fit. Its `conditional=True` option loads the diagnostic logit instead. In the portable export, select `conditional_coef` and `conditional_bias` for that head.

## Equal budgets and limitations

The batch size is 100. Each positive count uses the archived full-cascade A100 p90 for the identical FE-Lite architecture. Zero calls bypass scoring. Use the six multiples of 17.644381 ms in the existing study. Primary inference compares FE-Rescue with FE-Lite at **2×**, using the maximum affordable count for each partner. The other rules use FE-Lite's development-selected count for all gates (`matched_lite`) or choose each gate's best affordable count on out-of-fold development predictions (`optimized`). Ties favor fewer calls. The capped oracle uses true outcomes and chooses the largest affordable count no greater than the available fixes in each batch.

Only development inputs are packed in the archives. Test replay applies the affine projection to saved FP32 student priorities. This is algebraically equivalent to a fused head in exact arithmetic. Small rounding differences could move a boundary case. The development fit checks the fused scores against the projection. FE-Rescue has no live A100 audit. The `both_prior_audits` subset only reflects the two earlier gates.

Use equal mass per lineage, then equal weight per partner within lineage. Share 2,000 draws of 400 entire batches across all partners and scores. Pointwise paired 95% intervals condition on these fits, policies, batches and price curves.

## Results under `runs/fidelity_rescue/`

| File | What it contains |
|---|---|
| `fit/`, `policy_lock.json`, `test/` | Development fit, locked choices and archived LF-only predictions |
| `fe_rescue.npz` | Portable heads in the saved HF order |
| `summary.md`, `pooled.csv`, `by_partner.csv` | Accuracy, costs, outcomes, paired intervals, oracle gaps and all 540 configurations |
| `conditional.csv`, `conditional_by_partner.csv` | Fix versus shared-error AUROC and average precision, plus Brier scores for probability heads |
| `conditional_quintiles.csv` | Post-hoc fix rates after sorting known LF errors within each partner, from low to high score |
| `selection_overlap.csv` | Post-hoc intersection of selected calls divided by pooled calls at full capacity, undefined at zero |
| `figures/` | PNG and SVG plots of accuracy, correctability and all 180 primary model–budget combinations |

`_pct` and `_pp` fields use percentages and percentage points. Conditional diagnostic rates, AUROC and average precision use the unit interval. `rescue_strict_gap_pp` is capped oracle minus FE-Rescue. `vs_lite_pp` and `vs_direct_pp` take FE-Rescue first.
