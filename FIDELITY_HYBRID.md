# FE-Hybrid for Cost-Constrained Inference

FE-Hybrid learns a small correction to the archived FE-Lite gate. The [frozen design](dynamics/frozen/fidelity_hybrid.json) specifies all decisions before the fit. The earlier [conditional study](FIDELITY_CONDITIONAL.md) used the same 40,000 test images. Treat this follow-up as exploratory.

## Reuse the archived results on CPU

From `code/`, use the project Python environment. Place the full `fidelity_panel`, `fidelity_distillation`, `fidelity_supervision` and `fidelity_conditional` directories under `runs/`. Preserve all original manifests, fits, raw timings, tables and test caches. The smoke archives are separate and unused. CPU replay requires no images, checkpoints or HF inference.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u -m dynamics.fidelity_hybrid --out-root runs --freeze-only
python -u -m dynamics.fidelity_hybrid --out-root runs
~~~

The second command also works by itself. It freezes the weights and all quotas before loading test scores and outcomes. Use `--replay` to require the saved fit, policies and test priorities. Sources stay read-only. To reuse a completed Hybrid fit for another pricing run, add `--fit-from PATH_TO_HYBRID_RUN`. For a second independent run, specify a new `--out` directory.

**The main CPU result compares rankings at matched counts.** Each gate gets the largest count affordable on both archived calibration curves for that partner and cap. The CPU run has no FE-Hybrid latency measurements. The capacity and development-selected tables use the FE-Conditional timings for FE-Hybrid as a proxy. Their feasibility for FE-Hybrid remains unverified. The sensitivity tables add 0.10, 0.25 or 0.50 ms per batch to positive Hybrid counts only. Each scenario keeps zero-call LF bypass unchanged.

## Model

Let $\ell$ denote the signed FE-Lite score and $G=e q-(1-e)r$ the conditional gain. The conditional probabilities estimate LF error, HF correction given an LF mistake, and HF harm given a correct LF prediction. For a fixed partner, center $q$ using its mean on the fitting rows, $u=q-\bar q$. The deployed priority is

$$
s = \ell + b + w_1(G-\ell) + w_2 u + w_3\ell u.
$$

Fit the correction to $H-L-\ell$, where $H$ and $L$ are binary indicators of HF and LF correctness. Use all images, including cases in which both predictions are correct or both are wrong. Each of 30 partners has its own coefficients. Minimize the mean squared residual plus $0.1\|w\|_2^2$ on standardized predictors with an unpenalized intercept. Fold the standardization into the saved slopes and intercept. The interaction lets the correction vary with FE-Lite’s score. Use the resulting signed score for ranking.

The final fit uses the two archived five-fold out-of-fold predictions and the corresponding conditional correction probabilities on 10,000 development inputs. To obtain independent development scores for stopping, exclude one outer fold. Rebuild the base predictions inside the remaining four folds using cached LF inputs. Each inner Lite fit cross-fits its FE-23 teacher on the remaining three folds. Fit the correction on the inner predictions, then apply it to the archived predictions for the excluded outer fold. The ten unordered pairs of folds share fits in both directions. No test data set the model, regularization, budgets or stopping decisions.

For inference, supply the logits and pooled features from the same ResNet-18 pass, with the chosen HF partner in the frozen panel order. One linear layer produces Lite and three conditional logits from a shared basis. Only the selected partner's weights are staged.

~~~python
from pathlib import Path
from dynamics import fidelity_hybrid_model as hybrid
from dynamics.fidelity_study import HF

model = hybrid.load_model(Path("runs/fidelity_hybrid"))
gate = hybrid.Gate(model, HF.index("resnet50-v1"), logits.device)
priority = gate(logits, features)
~~~

The CPU study combines the archived FP32 component priorities. It verifies the fused gate against the separate components on identical LF inputs and checks the top-20 overlap with the archived priorities. Reconstructed summaries can differ across devices. The optional live run scores the deployed gate on the cached LF test tensors and checks it against the archived combination.

## Measure FE-Hybrid and audit all five gates on the A100

On the HPC login node, update the existing code checkout. All source files are on `main`. The transfer bundle is unnecessary.

~~~bash
git switch main
git pull --ff-only origin main
git submodule update --init --recursive
~~~

Use one exclusive **NVIDIA A100 80GB PCIe** with the same x9 or `csf_dynamics_env.sif` environment as the [conditional study](FIDELITY_CONDITIONAL.md). Inside the container, keep the original 31 torchvision checkpoints and set `IMAGENET1K_DIR` to the same ImageNet tree. Set `DYN_ROOT` to the parent of the full `fidelity_panel`, `fidelity_distillation`, `fidelity_supervision` and `fidelity_conditional` archives. Preserve their original raw timings, CSVs, fits and test caches.

From the code checkout in the GPU allocation, run preflight and the development-only smoke check. The smoke run fits all 30 corrections and times ResNet-50 and ViT-B/32 at four counts. If the optional development fit is already unpacked, add `--fit-from runs/fidelity_hybrid_reference` to the smoke command. Otherwise the archived development inputs suffice.

~~~bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLBACKEND=Agg
: "${DYN_ROOT:?Set DYN_ROOT to the previous results parent}"
: "${IMAGENET1K_DIR:?Set IMAGENET1K_DIR to the ImageNet directory}"
python -u -m dynamics.fidelity_hybrid --check \
  --out-root "$DYN_ROOT" --imagenet-dir "$IMAGENET1K_DIR" &&
python -u -m dynamics.fidelity_hybrid --smoke --workers 8 \
  --out-root "$DYN_ROOT" --imagenet-dir "$IMAGENET1K_DIR"
~~~

Wait for `[hybrid] development smoke complete`. Launch the full live study in the same allocation. It reuses the smoke fit and collects fresh timing samples. Keep the allocation active until completion.

~~~bash
nohup python -u -m dynamics.fidelity_hybrid --live --workers 8 \
  --fit-from "$DYN_ROOT/fidelity_hybrid_smoke" \
  --out-root "$DYN_ROOT" --imagenet-dir "$IMAGENET1K_DIR" \
  >> dyn_fidelity_hybrid.log 2>&1 &
tail -f dyn_fidelity_hybrid.log
~~~

The full run measures the complete Hybrid cascade for 1–100 HF calls per batch of 100 on each partner, with 25 calibration rounds. It reuses the original single-head and conditional calibration curves. Each gate faces the same six caps of 1×, 1.25×, 1.5×, 2×, 3× and 4× the archived LF p90. The primary comparison uses full capacity at 2×. An independent audit times **all five gates** at their selected counts on 25 separate batches. The audit never changes the selected counts. Timing covers GPU-resident inference and excludes acquisition and preprocessing.

Existing control calibration and fresh measurements come from different sessions. Check `passes_all` and `subset=joint_audit` in `pooled.csv` before making latency claims. `overhead.csv` reports isolated gate and ranking time per image and the additional LF processing time. `latency.csv` reports the full cascade measurements.

Repeat the launch command to resume verified timing blocks. After `[hybrid] complete`, inspect the summary and collect the results.

~~~bash
cat "$DYN_ROOT/fidelity_hybrid_live/summary.md"
tar -czf dyn_fidelity_hybrid.tgz -C "$DYN_ROOT" \
  fidelity_hybrid_live fidelity_hybrid_smoke
~~~

## Outputs and checks

CPU output defaults to `runs/fidelity_hybrid/`. Live and smoke runs append `_live` and `_smoke`. Preserve the entire directory including its hidden lock file when copying it.

- `fit/` holds deployable weights, provenance, the development fold assignment and excluded-fold predictions. `policy_lock.json` binds the choices to the run and fit.
- `development.csv` includes the development scores used for stopping. The optimized rows are selection estimates.
- `summary.md`, `pooled.csv` and `by_partner.csv` report the six budgets and all three rules. `vs_*_pp` subtracts each control from Hybrid. `oracle_gap_pp` subtracts Hybrid from the capped oracle. The common oracle sees both outcomes and buys only fixes at affordable integer counts on the union of calibration paths.
- `figures/` contains PNG and SVG overviews and partner matrices. `sensitivity_*.csv` contains hypothetical extra costs for the CPU run. The live study adds `raw/`, `latency.csv` and `overhead.csv`.
- Weights average within each of five HF lineages and then across lineages. Pointwise 95% intervals resample 400 batches of 100 jointly across models and gates 2,000 times, conditional on the fits and price curves.

~~~bash
python -m dynamics.fidelity_hybrid --replay --out-root runs
python -m dynamics.fidelity_hybrid --live --replay --out-root runs
python -m dynamics.plot_fidelity_hybrid --out runs/fidelity_hybrid
python -m pytest -q tests/test_fidelity_hybrid.py
~~~

Each replay command requires its corresponding completed run. The plot command needs only the two main CSVs. With the CPU sensitivity table it also renders the comparison of assumed gate costs.
