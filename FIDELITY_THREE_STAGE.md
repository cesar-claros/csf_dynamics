# Three-Stage Fidelity Selection

ResNet-18 runs on every image. FE-Lite decides which images get ResNet-34. A second gate can then buy a prediction from one fixed HF model for a subset of the ResNet-34 images. Each of the other 29 panel members serves as HF in a separate comparison.

## Reproduce the Study

From `code/` use the existing project Python environment. Keep the original `fidelity_panel`, `fidelity_distillation`, `fidelity_supervision` and `fidelity_conditional` directories together under `runs/`. The study reads cached predictions, LF logits and pooled features, folds, first-stage priorities, FE-Rescue priorities and A100 calibration curves. CPU replay uses no new image passes. The [protocol](dynamics/frozen/fidelity_three_stage.json) records the input digests and decision rules.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m dynamics.fidelity_three_stage --out-root runs --freeze-only
python -m dynamics.fidelity_three_stage --out-root runs
python -m dynamics.plot_fidelity_three_stage --out runs/fidelity_three_stage
python -m dynamics.fidelity_three_stage --out-root runs --replay
python -m pytest -q tests/test_fidelity_three_stage.py
~~~

The first command fits both second-stage heads, optimizes the quotas on development data and writes the lock before any test scoring. The second command can also run alone. It creates a missing fit, recomputes the development choices, checks the lock and then evaluates the test panel. `--replay` requires saved artifacts and checks the recomputed scores and quotas. Use `--out PATH` to give a new experiment its own directory. Keep the same code and numerical environment for strict replay.

The tests include synthetic comparisons with exhaustive enumeration, held-out fold checks, stable ties, zero-call bypasses, price checks and oracle bounds. When the default study is present, the archive test also reconstructs all 174 base accuracies from class IDs and compares the callable cascade on the first five batches per policy.

## Learning and Inference

Let $L_i,M_i,H_{ij}$ indicate correct classification for the LF, intermediate and fixed HF model $j$. On each batch of 100, the archived ResNet-18 → ResNet-34 FE-Lite gate ranks the images by expected improvement. Send the first $m$ to ResNet-34. For each purchased image estimate

$$
s_j(x_i,\hat y_{Mi})\approx \mathbb{E}[H_{ij}-M_i \mid z_{Li},f_{Li},\hat y_{Mi}].
$$

The target equals $+1$ for an HF correction, $-1$ for an HF harm and zero otherwise. A ridge head uses the 694 FE-Lite basis values and 11 measures of how the LF logits support the purchased ResNet-34 class. These include its logit, probability, gap, log rank, two confidence interactions and five rank indicators. The matched LF-only head omits all 11. The data provide the intermediate top-1 class. Neither MF nor HF feature tensors are needed.

Each of the five development folds uses knots, standardization and heads fit on the other folds. Refit on all 10,000 development images for test inference. Rerank only the selected $m$ images and use HF for the first $h$. The remaining $m-h$ keep ResNet-34 and the other $100-m$ keep ResNet-18. Each prediction uses only one partner. The archived test replay computes each second priority once over the union of purchased prefixes. Within each policy the second gate only scores candidates from its own prefix.

### Run One Cascade

For a batch of 100, provide the aligned LF FP32 logits and pooled features, the two models in evaluation mode, and their inputs in the same original batch order. Initialize the gate and quota once. Adapt the callbacks if the views must be acquired on demand. Both callbacks receive **original batch indices** and return just the top-1 IDs in the supplied order.

~~~python
import json
from pathlib import Path

from dynamics import fidelity_three_stage_model as model

out = Path("runs/fidelity_three_stage")
partner = "resnet50-v1"
table = json.loads((out / "policy_lock.json").read_text())["policies"]
row = next(r for r in table if r["hf"] == partner
           and r["scenario"] == "base" and r["budget_lf"] == 3)
quota = model.Quota(row["cascade_m"], row["cascade_h"])
gate = model.load_model(out, partner, logits.device)
prediction = gate(
    (logits, pooled_features),
    quota,
    lambda ids: resnet34(middle_inputs[ids]).argmax(1),
    lambda ids: hf_model(high_inputs[ids]).argmax(1),
)
~~~

The callable skips empty stages. The second gate can see the purchased MF class. The HF answer becomes available only after the final selection. `Quota` applies to the nested path. If using `flex` instead, read `flex_path` first and run the indicated direct gate for `lite` or `rescue`.

## Budget and Comparators

The [policy search](dynamics/fidelity_three_stage_policy.py) scores all 5,151 pairs $0\le h\le m\le100$ at the six original latency caps. Among feasible pairs it maximizes total out-of-fold correct predictions. Ties favor fewer total calls and then fewer HF calls. Sorting is stable, including the inherited order within ResNet-34 prefixes. Nonmonotone curves retain every calibrated count.

For $h>0$, estimated time per batch is $T_M(m)+a[T_H(h)-T_L]+\delta$. $T_M$ and $T_H$ are complete two-stage FE-Lite p90 curves. Both include the shared LF pass. The base estimate sets $a=1$ and $\delta=0.25$ ms. For $h=0$ use $T_M(m)$ with $T_M(0)=T_L$. For a direct Lite or Rescue call use $T_H(k)$, following the archived shared timing design. The five scenarios reselect quotas on the same development data. Adding percentile differences is a proxy for serial execution. **The new three-stage latency has yet to be timed end to end.**

| Output prefix | Policy |
|---|---|
| `cascade` | Allow LF only, stopping at ResNet-34, or further escalation. |
| `blind` | Same $m,h$ and same MF images, reranked using only LF information. |
| `both` | Require $0<h<m$ if feasible. Check `both_possible` or use `subset=possible` for the restricted comparison. |
| `mf` | Optimize FE-Lite to ResNet-34 with $h=0$. |
| `lite`, `rescue` | Direct LF to HF at development-selected quotas. `_capacity` uses each largest affordable count. |
| `best_two` | Choose Lite, Rescue or stopping at ResNet-34 on development data for each partner and cap. |
| `flex` | Add the cascade to the same development choice. Only the chosen path runs. |
| `oracle` | With labels, maximize useful corrections per batch under the ordered cost constraints. |
| `direct_oracle` | With labels, buy only useful direct HF corrections under the direct curve. |
| `slot`, `union` | Relaxed nested bound allowing idle slots, and unlimited accuracy if any of the three models is correct. |

The nested oracle uses at most $A$ MF fixes and $D$ HF-only fixes, where $A$ counts LF errors corrected by MF and $D$ counts shared LF/MF errors corrected by HF. It maximizes $m$ subject to exact cost, $m-h\le A$, $h\le D$ and $0\le h\le m$. Ties minimize HF calls. With irregular curves, an affordable larger count can have an unaffordable smaller count. The slot bound covers policies that spend such excess capacity on irrelevant calls. Neither oracle may select a different HF partner for individual images.

## Outputs

- `fit/`, `policy_lock.json`, `policies.csv` and `development.csv` hold fitted parameters, folds, quotas and development scores. `test/` holds second priorities and the mask of purchased rows.
- `by_partner.csv` has 870 scenario, budget and partner combinations. `pooled.csv` has wide paired estimates for all partners and the available subsets. Subsets reweight represented lineages. `budget_summary.csv` gives one row per scenario, cap and primary or control policy.
- `summary.md` summarizes the base study. `figures/` contains PNG and SVG files. `output/pdf/fidelity_three_stage.pdf` contains all five figures.
- Point estimates average the five lineages equally and weight members equally within each lineage. The 2,000 paired percentile draws resample whole 100-image batches across all methods and partners together. Intervals are pointwise, conditional on the fitted gates, panel, timing estimates and selected quotas.
