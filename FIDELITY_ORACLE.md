# Oracle bounds for fidelity selection

How much could better routing recover with the **same two predictors**? The [post-hoc protocol](dynamics/frozen/fidelity_oracle.json) compares each frozen gate with a label-aware selector for the same ResNet-18 and HF partner. Gates only see LF information. Test labels enter the evaluation and the hypothetical oracles. They never choose the trained gates, quotas or prices.

## Run on CPU

From the code repository, use the same Python environment as the [supervision experiment](FIDELITY_SUPERVISION.md). Keep the full `fidelity_panel` and `fidelity_distillation` archives, including their CSVs, under `$DYN_ROOT`. After the full `fidelity_supervision` run finishes, use the following commands.

~~~bash
git pull --ff-only origin main
python -u -m dynamics.fidelity_oracle --out-root "$DYN_ROOT" --require-direct
cat "$DYN_ROOT/fidelity_oracle/summary.md"
~~~

The analysis needs no GPU, images, checkpoints or new training. It checks the panel, model identities, saved priorities, timing curves and locked decisions. It replays the supervision audit in temporary storage and checks every gate accuracy against the original CSVs. The source runs stay unchanged.

To analyze only the four original gates before the direct run exists, omit `--require-direct`. For example, with the two original archives under `runs/`, use `python -m dynamics.fidelity_oracle --out-root runs`. A present `fidelity_supervision` directory must be complete. Smoke outputs are ignored. Use `--out PATH` for a separate analysis destination.

## The comparison

The main comparison uses the largest affordable quota at 2× LF p90, or 35.288762 ms per batch of 100 images. The report includes all six caps. The original MSR, FE-8, FE-23 and FE-Lite results include both full capacity and development-optimized stopping. With FE-Direct available, the additional two-gate comparison includes capacity, matched FE-Lite quotas and independent stopping. Both students pay the archived FE-Lite calibration prices. Audit overruns are reported without changing any decision.

For a fixed partner and batch, let $L$ be the number of correct LF predictions and $F$ the number of cases where LF is wrong and HF is right. Each such switch gains one correct prediction. Switching on an LF success can only tie or hurt. Switching when both models err cannot help. Consequently the fewest calls that achieve the best unrestricted accuracy are exactly the $F$ fixes. The oracle never chooses between different HF partners for the same image.

Let $k$ be the gate's locked quota, $S$ the set of counts with measured calibration p90 within the cap (including zero for LF bypass), and $K=\max S$. The following quantities count **correct answers per batch**. Subtract $L$ for the corresponding number of helpful calls.

| Reference | Correct answers | Interpretation |
|---|---:|---|
| `matched_oracle_pct` | $L+\min(F,k)$ | Best ranking with at most the gate's chosen number of calls |
| `slot_oracle_pct` | $L+\min(F,K)$ | Upper bound using every available slot when useful |
| `strict_oracle_pct` | $L+\max\{j\in S:j\leq F\}$ | Best policy restricted to fixes at measured affordable counts |
| `pair_oracle_pct` | $L+F$ | Best accuracy from these two predictors without a cap |
| `perfect_strict_pct` | $L+\max\{j\in S:j\leq 100-L\}$ | Hypothetical infallible replacement at the same prices |
| `perfect_pct` | $100$ | Infallible replacement with no cap, used on all LF errors |

The figures use the **strict** oracle. Calibration can be nonmonotone. For example, two calls can exceed a cap that three calls meet. If exactly two fixes exist, a quota of three might achieve both fixes with a neutral third call. The strict oracle forbids that extra call and might score below the gate. The slot bound always upper-bounds the gate. Oracle selection itself has no measured latency. These calculations condition on the original full-cascade prices.

## Reading the gap

If a gate makes $f$ fixes and $h$ harmful switches, it gets $L+f-h$ correct. Its shortfall from perfect prediction splits into five terms.

$$
100-(L+f-h)
= (100-L-F)
+ [F-\min(F,K)]
+ [\min(F,K)-\min(F,k)]
+ [\min(F,k)-f] + h.
$$

In column order these are `both_wrong_pct`, `budget_limited_pp`, `stopping_pp`, `ranking_missed_pp` and `harm_pct`. The last two sum to `matched_gap_pp`. Adding the stopping term gives `slot_gap_pp`. The exact price constraint can lower that benchmark, so `strict_gap_pp` is computed separately. All gaps are reference minus gate, in percentage points.

`calls_pct` splits into `fix_pct`, `harm_pct`, `called_both_correct_pct` and `called_both_wrong_pct`, all per 100 inputs. `non_improving_pct` includes harmful and neutral calls. `fix_share_of_calls_pct` divides fixes by total calls after weighting and is blank at zero calls. A reduction in calls does not imply a proportional reduction in latency.

## Outputs

The default folder is `$DYN_ROOT/fidelity_oracle/`.

| File | Contents |
|---|---|
| `summary.md` | Results at 2×, all gate comparisons, pointwise intervals and audit overruns |
| `overview.png` | Accuracy and HF use across caps at full capacity |
| `partners.png` | All 30 paired comparisons at 2×, sorted by unrestricted pair accuracy |
| `by_partner.csv` | 1,440 verified gate decisions and their oracles, plus 1,080 when supervision is present |
| `pooled.csv` | 48 weighted comparisons, plus 36 for supervision. The `_lo` and `_hi` columns give pointwise 95% intervals |
| `protocol.json` | Copy of the analysis definitions |

Compute the minima and feasible counts **within each of the original 400 shuffled test batches** before pooling. The analysis averages equally across lineages and equally within lineage. The same 2,000 bootstrap resamples of complete batches are shared across partners, policies and oracles. Intervals for differences use the paired differences directly. They condition on the fitted gates, archived timings and selected quotas. This is a descriptive follow-up on previously examined test data.
