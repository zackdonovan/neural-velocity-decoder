# Trial-specific velocity decoding on Jenkins MC_Maze

This study builds on [audit PR #1](https://github.com/zackdonovan/neural-velocity-decoder/pull/1) at `7fe26f4d6c2315395d1f9bd69c1edb08c2f2faee`. It reuses the split integrity checks in that PR and leaves the packaged benchmark files unchanged. All 1,719 trials, including the previously exposed evaluation data, contribute development evidence from a single session. The metrics describe that session and these analysis choices. The grouped and rolling protocols reuse trials across protocols and cannot be treated as independent replications.

## Results

See [findings](FINDINGS.md), [model comparisons](results/comparison.svg) and [history and lag sweeps](results/history_lag.svg).

## Prediction contracts and targets

For trial \(i\), let \(v_{it}\) be the two-axis velocity at annotated phase \(t\), and let \(c_i\) be the pair (maze ID, trial version). The privileged template \(m(c_i,t)\) averages velocity at that phase among fitting trials with the same condition. A phase-only mean across fitting trials supplies the fallback when the condition has zero donors. For each training trial, leave the entire trial out of both means. For inner validation and outer evaluation, use only their corresponding fitting trials. This avoids the mechanical shrinkage of training residuals from including their own velocity in the mean. Singletons use the fallback when cross-fitting. Template uncertainty remains in the residual, especially for low donor counts.

A residual decoder fits \(f(X_{it})\) to \(v_{it}-m^{(-i)}(c_i,t)\) using neural counts. The reconstruction \(m(c_i,t)+f(X_{it})\) requires **privileged condition and annotated phase** through the template. The phase-only ridge diagnostic requires **privileged annotated phase** and uses a phase-only target in both fitting and evaluation. The centered-input ridge diagnostic further subtracts a condition-phase mean of the standardized neural windows, estimated with the same leave-one-trial-out and fallback rules. It uses condition and phase for both the neural inputs and the reconstructed velocity and is therefore also **privileged**. A **counts-only** decoder directly estimates \(v_{it}\) from the ordered neural window and uses no explicit condition or phase features. All inputs are still sampled using annotated movement onset. These experiments evaluate causal window ordering at nonpositive input shifts, with zero shift sharing the target bin. They do not establish online availability, one-sided target provenance, or causal effects of neural activity.

## Splits and model comparisons

- **Rolling trial folds.** Use the final roughly half of the ordered trials in four disjoint, contiguous test blocks. Each fit expands over earlier trials and excludes trials ending less than 2 s before the first test trial starts. Use the last approximately 20% of eligible fit trials for inner validation, with a second 2 s purge. Refit with the entire eligible outer fitting set.
- **Held-out maze stress test.** Use four grouped folds holding out complete maze IDs across versions. Within each outer fit, use a chronological inner validation tail and 2 s inner purge. Outer grouped folds intentionally allow training trials from both sides of held-out trial times. The protocol measures maze transfer within the same recording. All held-out mazes require a phase fallback. This changes both the baseline and the residual target distribution.
- **Shared preprocessing and tuning.** Fit the release's per-unit transform on physical bins counted once per fitting trial. Models share clipped, standardized square-root inputs. Raw standardized counts form an explicit ridge and TCN ablation. Use the same full-window fit statistics for the history and lag sweeps. Standardize each target axis using its training mean and scale. Choose settings by native-unit inner validation MSE, then refit with the selected setting and new outer fit statistics. Each model has four validation candidates. Linear grids vary the penalty, and networks evaluate epochs 8 and 24 at each of two weight penalties. Neural training uses Adam with the release learning rate and clipping, and batches of at most 128. The four candidates match selection breadth, with different computational cost per candidate.
- **Matched histories and parameter counts.** The main comparisons use seven 50 ms bins and 90 units. Matched-history ridge uses 1,262 coefficients including intercepts. Smooth ridge minimizes standardized squared loss plus \(\alpha[\lVert W\rVert_F^2+10\lVert DW\rVert_F^2]\), with \(D\) the first-difference operator along lags for each unit and an unpenalized intercept. The Wiener cascade adds a fitted cubic per output to the ridge prediction. The 19-unit ReLU MLP has 12,029 parameters and the 32-channel dilated TCN has 11,842. The three-layer undilated width-three TCN has 11,801. The two-layer undilated width-three/width-five TCN has 11,594 and matches the depth and receptive field of the dilated TCN, with a change of width and kernel taps. Smaller MLP and TCN variants probe capacity. Primary nonlinear comparisons use seed 7. Two additional TCN seeds and their ensemble isolate aggregation cost and accuracy from single-model comparisons.
- **History, lag and shuffle.** Ridge uses the most recent 1, 3 or 7 bins for the same eight scoring phases. The lag sweep scores the same middle four phases for all offsets and preserves seven input bins. Positive shifts supply later neural counts and are offline controls. Negative shifts supply earlier windows. For the fixed fitted ridge and TCN, shuffle complete residual-prediction traces across distinct trials with identical condition and phase schedules. Add the original trial's template afterward. Report unrestricted within-fold donors and donors within consecutive 50-trial groups. Both controls retain the same eligible trial subset for paired comparison. Shuffle distributions are descriptive given potential time dependence and the use of random cyclic reassignments.

## Uncertainty and runtime

MSE averages the x and y squared errors equally over the scored phases and trials. RMSE is the square root of pooled MSE. Paired improvements use the same trial and row support. Moving-block bootstrap intervals resample chronological trial order within each test fold and retain its trial count. They use 4,000 replicates, with block lengths 5, 10 and 20 trials. In grouped folds, consecutive eligible trials may be separated by omitted mazes and time gaps. The intervals describe within-session uncertainty conditional on the fitted models and fold composition. They omit retraining uncertainty and dependence across overlapping fits, and they are unadjusted for the number of comparisons.

Fold JSON records wall and CPU seconds for scaling, selection, refitting and evaluation prediction. Batch-one decoder p50/p95/p99 use 120 calls on standardized arrays and include target unscaling. Ensemble timing uses the three fitted decoders and their average. Count binning, input scaling, template lookup and I/O are outside the timed calls. Concurrent folds and the release replay can affect wall and tail times. The host was a Xeon Platinum 8573C with one numerical thread per experiment process.

## Reproduce

From the repo root, use Python 3.12 and the pinned `requirements.txt`. Matplotlib 3.10.8 is needed only for regenerating the plots. Choose a fresh output directory outside the checkout.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run=$(mktemp -d)
python -m unittest discover
python -m unittest research.test_protocol
python verify_package.py
python check_project.py --output "$run/inference"
python audit/prepared_baseline.py --output "$run/prepared.json"
python reproduce.py "$run/retrain"
for fold in {0..7}; do
  python -m research.run "$run/research" --fold "$fold"
done
python -m research.ablate "$run/research"
python -m research.summarize "$run/research"
python -m research.plot "$run/research"
```

The [results directory](results/) contains fold manifests and score arrays indexed by source trial row, predictions in mm/s, axes in x/y order, template donor counts, tuning grids, timing measurements, bootstrap intervals and all 100 shuffle MSE values per comparison. The original scored phases are the eight common phases verified against the prepared ledger. Lag predictions refer to zero-based phase positions 2 through 5 in those arrays. For plots, regression results and metrics, the primary model uses seed 7 and the bootstrap and shuffle seeds are recorded in the summary.

## Raw data access

A small byte-range request to both the pinned DANDI API endpoint and the last archived S3 blob URL failed with a proxy CONNECT HTTP 403, before an origin response or receipt of bytes. The Cloud network status showed an enforced restricted allowlist without either hostname. No target-file access status was established at either origin. The prepared fold outputs include SHA-256 hashes of the three input arrays and trial ledger. Raw acquisition and numerical reconstruction remain open. A repeat needs access to both hosts or a local file matching the size and SHA-256 in the root `SOURCE.json`.
