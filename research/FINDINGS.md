# Findings

The packaged release reproduced exactly on the exposed fixed split. Seven-bin ridge reached 176.72 mm/s RMSE, the single-seed TCN reached 144.40 and the three-seed TCN ensemble reached 141.28. All nine saved inference streams and their MSEs matched exactly. Full fixed-grid retraining also matched the 38 parameter, scaler and validation arrays, 14 prediction, target and index arrays, 1,462 tree arrays, model choices, training curves and reported metrics. See the [saved-inference receipt](results/release_inference.json), [retraining receipt](results/release_retraining.json) and [prepared audit replay](results/release_prepared.json).

## Familiar conditions in chronological folds

All 860 scored rolling trials had at least one outer-fit donor for their maze/version. The table reports pooled RMSE and four test-block RMSEs in mm/s. The template and all of its reconstructions require annotated phase and the condition label. Counts-only models still use movement-aligned windows.

| Predictor | Pooled | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Condition-phase template | 105.01 | 104.12 | 104.86 | 109.80 | 101.08 |
| Template + matched-history ridge | 102.95 | 102.42 | 102.88 | 107.51 | 98.80 |
| Template + smooth ridge | 103.24 | 102.70 | 103.13 | 107.81 | 99.14 |
| Template + Wiener cascade | 103.79 | 103.80 | 103.61 | 108.04 | 99.52 |
| Template + matched MLP | 104.18 | 105.69 | 104.46 | 107.40 | 98.98 |
| Template + dilated TCN | 103.84 | 105.12 | 104.74 | 106.93 | 98.36 |
| Template + undilated TCN, three layers | 107.18 | 109.02 | 107.58 | 111.44 | 100.37 |
| Template + undilated TCN, two layers | 104.96 | 105.57 | 106.65 | 106.99 | 100.49 |
| Template + TCN ensemble | 102.49 | 103.68 | 102.78 | 105.98 | 97.30 |
| Template + centered-input ridge | **98.32** | 98.54 | 98.00 | 101.81 | 94.79 |
| Counts-only matched MLP | 151.07 | 155.81 | 152.42 | 150.75 | 145.09 |
| Counts-only dilated TCN | 143.54 | 147.74 | 142.99 | 144.42 | 138.87 |

Matched-history ridge reduced MSE against the template by **3.89%** (paired 95% interval 3.23% to 4.83%, 10-trial blocks). The single-seed TCN reduced it by **2.22%** (0.84% to 4.15%). The ensemble reached **4.75%** (3.35% to 6.57%). All three point estimates fell short of the roadmap's 5% development gate. Against ridge, the single-seed TCN increased residual MSE by **1.73%** (0.23% to 2.91% higher). It improved counts-only MSE versus the matched MLP by **9.72%** (7.74% to 11.32%). The advantage for recovering total velocity did not carry over after subtracting the task trajectory.

The exploratory centered-input ridge reduced MSE by **12.34%** versus the template (10.64% to 14.43%) and **8.79%** versus ordinary residual ridge (7.30% to 10.51%). It improved every rolling fold. Ordinary residual ridge sees both condition means and trial-level deviations in the neural inputs even though its target has had the condition mean removed. Subtracting a fit-derived condition-phase neural mean changes this balance and recovers more signal in the matched familiar-maze setting. The result depends on privileged metadata at inference and is a development finding.

Wider residual models offered little benefit under this tuning budget. The small MLP and TCN reached 103.47 and 103.43 mm/s, respectively, compared with 104.18 and 103.84 for the larger versions. The three-layer undilated control performed worse than the dilated TCN, while the two-layer undilated control narrowed the gap. Both undilated variants preserve the full history and approximately match parameter count. Their kernel shapes differ, and the three-layer version also changes depth. These comparisons do not identify an effect of dilation alone. The centered-input result is a preprocessing gain. Within the noncentered comparisons, raw standardized counts yielded 102.81 for ridge and 104.42 for the TCN, compared with 102.95 and 103.84 using the shared square-root preprocessing. Ensembling improved over the seed-7 TCN at three times the parameter count. The rolling TCN picked the earliest tested checkpoint and strongest tested penalty in every fold. Ordinary residual ridge picked the highest tested penalty in every fold. The grid edges indicate that the best attainable regularization for these model classes remains unresolved. For template residual \(r\) and predicted correction \(f\), the gain in MSE is \(2E[r f]-E[f^2]\), averaging both coordinates. In the first rolling fold, the TCN's correction contributed 1,337 (mm/s)² of squared magnitude against a cross term of 1,127 (mm/s)². The correction aligned with the residual, but its magnitude cost more than the cross term recovered.

## Whole-trial controls and temporal sensitivity

Condition-matched derangements degraded rolling predictions on both eligible cohorts. Across folds, 743 of 860 rolling trials had donors under unrestricted matching and 299 had donors within the same contiguous 50-trial group. On the 299-trial subset, centered ridge scored 10,234 (mm/s)² with intact traces and 13,135 (mm/s)² at the median of the pooled shuffles. Ordinary ridge scored 11,255 versus 12,298 and the seed-7 TCN scored 11,296 versus 13,376. The within-group control narrows the time difference between matched trials and retains a penalty for breaking identity. It does not isolate trial identity from all short-timescale changes in neural activity or behavior. These comparisons support trial-specific information conditional on the alignment and task, even where the net improvement above the template is small.

Increasing ridge history from 50 to 150 to 350 ms lowered rolling RMSE from 103.86 to 103.37 to 102.95 on the same rows. Holding target rows and input length fixed in the lag sweep, rolling RMSE went from 108.56 at −100 ms through 107.64 at zero to 106.65 at +100 ms. These values have a four-phase denominator. Later counts improve offline prediction over this range and may capture concurrent or subsequent movement-related activity. The sweep cannot identify the biological direction of causation.

## Held-out maze IDs

Every held-out trial lacked a condition donor. The condition template therefore collapsed to the phase-only velocity mean. These folds cover 1,719 trials, with 9 held-out maze IDs per fold. RMSE is in mm/s.

| Predictor | Pooled | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase fallback alone | 354.39 | 354.47 | 360.69 | 364.82 | 336.92 |
| Phase fallback + condition-residual ridge | 344.54 | 344.02 | 351.26 | 355.32 | 326.83 |
| Phase fallback + condition-residual TCN | 342.38 | 340.13 | 349.67 | 352.71 | 326.37 |
| Phase fallback + centered-input ridge | 314.62 | 311.69 | 320.61 | 324.20 | 301.47 |
| Phase-only template + phase-residual ridge | 183.30 | 171.76 | 181.19 | 187.62 | 192.01 |
| Counts-only ridge | 183.31 | 172.68 | 180.65 | 186.71 | 192.63 |
| Counts-only matched MLP | 159.40 | 153.76 | 154.18 | 161.79 | 167.49 |
| Counts-only dilated TCN | **153.97** | 147.99 | 150.32 | 155.89 | 161.36 |

The residual decoders trained with condition templates recovered little of the between-condition velocity when the template was missing. Even centering neural inputs improved the phase-fallback reconstruction only to 314.62. Changing the ridge training target to use phase-only residuals, with the same phase prior at evaluation, lowered RMSE to 183.30. The change reduced MSE by 71.70% versus condition-residual ridge (70.79% to 72.41% with 10-trial blocks) and nearly matched counts-only ridge. The counts-only TCN improved MSE by 6.69% over the matched MLP (5.36% to 8.14%). The phase-only experiment isolates a train/evaluation target mismatch from a general inability to decode unseen trajectories. It does not remove the potential effect of within-session recording drift.

## Computational cost

The table gives the median of eight fold-wise measurements. CPU seconds include model selection and refit and omit the trajectory-template setup. Batch-one latency uses standardized inputs and excludes template lookup, binning and I/O. Decoder parameter counts exclude fit-only scaler statistics and privileged template arrays. Centered-input ridge has the same number of learned regression coefficients as ordinary ridge and additionally stores condition-phase neural means with up to 5,040 values per represented condition.

| Decoder | Parameters | CPU seconds | Median latency (µs) | p95 (µs) | p99 (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Residual ridge | 1,262 | 0.68 | 10.4 | 21.2 | 106.1 |
| Centered-input residual ridge | 1,262 | 1.12 | 6.8 | 10.4 | 133.4 |
| Matched residual MLP | 12,029 | 4.87 | 36.8 | 125.9 | 269.5 |
| Residual TCN | 11,842 | 8.43 | 41.1 | 161.9 | 270.4 |
| Two-layer undilated residual TCN | 11,594 | 9.86 | 41.6 | 133.2 | 218.7 |
| Three-layer undilated residual TCN | 11,801 | 14.72 | 66.7 | 164.3 | 259.7 |
| Residual TCN ensemble | 35,526 | 23.85 | 83.7 | 443.2 | 796.5 |

The completed research fits and ablations consumed 931 CPU seconds in aggregate, counting each ensemble member once and excluding frozen-release retraining. The reported residual contrast between ridge and TCN therefore combines near-equivalent error at markedly different model sizes and compute costs.

The single-session evidence supports testing conditional residualization again on unexposed data and budgeting a lightweight ridge baseline. The counts-only TCN remains a strong comparator for directly predicting total velocity. This batch gives no independent estimate of cross-session generalization, response to channel drift, or end-to-end streaming performance.
