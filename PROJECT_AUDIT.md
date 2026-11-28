# Project audit

Audited release `fc00f4253638e9e39daf35cb85028dba9a8fde4d` on November 28, 2026. The study tests whether a small temporal convolutional network improves offline hand-velocity decoding from 90 M1 units on later trials from one Jenkins MC_Maze session. The published result is reproducible from the prepared arrays. The design supports a within-session comparison on familiar conditions. It leaves open whether the architecture captures trial-specific dynamics better than simple alternatives or works when onset, task condition, or stable units are unavailable.

## Reproduced results

| Check | Result |
| --- | --- |
| Release tests | 15/15 passed, including output collision, symlinks, serialization and failed writes |
| Package verification and saved inference | 66 release files verified. All nine streams on 2,752 rows reproduced exactly, including MSE. The packaged one-window inference example also reproduced exactly. |
| Synthetic math and wrapper checks | Passed. All 59 finite-difference gradient comparisons reproduced, with maximum absolute error 3.78e-11. The wrapper tests reproduced label invariance, the ensemble, and tamper detection on fixtures. |
| Full fixed-grid retraining | Passed exact numerical comparisons for 38 parameter, scaler and validation arrays, 14 prediction, target and index arrays, 1,462 tree arrays, all selected settings and curves, and all pooled, trial and block metrics. |
| Raw NWB | The pinned DANDI API and the archived S3 blob URL returned HTTP 403 from this environment. Fresh timestamp verification, fit-row spot checks, and independent evaluation reconstruction remain unverified here. The reports in `audit/` retain their historical scope. |
| Historical provenance and portability | The public tree omits the pre-acquisition seal chain. The timing of model selection and earlier macOS replay cannot be established by this Linux run. |

Environment: Linux x86-64, Xeon Platinum 8573C, Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, h5py 3.15.1, joblib 1.6.0, and threadpoolctl 3.8.0. OpenBLAS and OpenMP were each limited to one thread for the release checks and retraining. See the commands below.

### Fixed-split baseline and diagnostic controls

| Model or control | Evaluation MSE (mm/s)² | RMSE (mm/s) | Mean coordinate R² |
| --- | ---: | ---: | ---: |
| Fit mean | 123,488.9 | 351.41 | −0.00250 |
| Ridge, final bin | 76,112.8 | 275.89 | 0.37300 |
| Ridge, seven bins | 31,230.9 | 176.72 | 0.74316 |
| Boosted trees, seven bins | 34,366.6 | 185.38 | 0.71696 |
| TCN, seed 7 | 20,851.0 | 144.40 | 0.82705 |
| TCN, seed 23 | 21,521.7 | 146.70 | 0.82160 |
| TCN, seed 51 | 21,481.2 | 146.56 | 0.82164 |
| TCN ensemble | 19,960.3 | 141.28 | 0.83436 |
| Validation-selected blend | 19,960.3 | 141.28 | 0.83436 |
| Phase-only fit template | 121,720.8 | 348.89 | 0.01096 |
| Condition × phase fit template | 11,208.9 | 105.87 | 0.90725 |

The ensemble reduces MSE 36.09% versus matched-history ridge and 41.92% versus trees. It beats ridge on 302/344 trials and all ten descriptive blocks. The fitted blend gives 100% weight to the ensemble, so its identical stream provides no additional evidence.

The diagnostic templates average fitting targets by relative bin, with and without the `(maze_id, trial_version)` condition. Every validation and evaluation condition-phase cell was represented in fitting. The condition × phase template has 43.84% lower evaluation MSE than the TCN and also leads on validation (105.12 vs 138.70 mm/s RMSE). This control requires the trial condition and offline annotated onset. Its advantage quantifies the strength of stereotyped trajectories on this split. Its input contract differs from the counts-only decoder.

Reassigning whole TCN prediction traces to different trials within matching condition and phase schedules increased MSE from 19,933.3 to a median of 29,286.4 across 100 seeded shuffles (range 28,377.0–30,246.1). The matched subset covers 335/344 trials. This is equivalent to supplying a matched donor trial's counts to the row-local frozen model. The difference is consistent with trial-specific information beyond condition and phase, although within-session drift can also contribute. This post hoc perturbation is descriptive and supplies no population inference or estimate of the incremental value above a condition template. The next experiment should predict fit-derived trajectory residuals directly.

## Architecture and mathematical checks

- **Acquisition and preparation.** `SOURCE.json` pins the NWB asset and content hash. `prepare.py` reads sorted spike timestamps and picks M1 by the documented leading digit of the unit ID. It checks observation coverage and behavior timestamps, creates half-open 50 ms bins, and uses windows made from seven successive bins. The 14-bin segment runs from −250 to +450 ms around annotated movement onset. The eight targets average recorded x/y velocity over the final input bin, with the first target spanning +50 to +100 ms. The NWB conversion and offset are applied before expressing targets in mm/s. The published NLB conversion notes explain the electrode-index caveat. [NLB dataset documentation](https://neurallatents.github.io/datasets)
- **Splits.** The chronological 60/20/20 split uses only officially train-tagged trials. Prepared data and ledger agree on all trial rows, IDs, unit order, history overlap within trials and time boundaries. Fit, validation and evaluation have 1,032, 343 and 344 trials with exactly eight rows per trial. The gaps from the previous nominal split's last stop to the first used trial are 5.874 s and 2.714 s. Six shared history bins per adjacent example make row-level uncertainty inappropriate. The two-second purge prevents boundary adjacency under this protocol and cannot remove longer-range session effects.
- **Fitting.** The scaler uses fit counts and targets only. Ridge solves penalized least squares on flattened lagged counts with an unpenalized intercept and chooses raw or clipped square-root features. The TCN uses fit-standardized square-root counts, two valid width-three convolutions with dilations 1 and 2, ReLUs and a two-output linear map. Its receptive field is `1 + 2 + 4 = 7` bins and the selected 32-channel network has 11,842 parameters per seed. Backprop uses `(prediction − target)/N`, which is the derivative of mean squared error averaged over the two outputs. Training in standardized target space weights axes by inverse fit variance. Checkpoint selection and reported MSE use native coordinates. Trees fit one histogram-boosted regressor per axis. Mean coordinate R² averages two separately centered coordinate scores. RMSE is the square root of pooled coordinate MSE.
- **Selection and artifacts.** `study.py fit` searches two ridge transforms by nine penalties for each window length, four TCN configurations by 40 checkpoints per seed, four tree settings and 15 blend weights. A single validation block controls all choices. `study.py score` checks the frozen model and evaluation hashes and emits predictions with row identities, pooled metrics and trial/block metrics. The sealed implementation and artifact files supply a stable reproduction target. Hashes establish byte identity relative to these manifests. The historical order of experiments requires independent records.
- **Inference.** `infer.py` accepts pre-binned counts and exact ordered unit IDs and writes a label-free NPZ. It has no streaming bin builder, live alignment, missing-unit strategy or calibration interface. The CLI runs all comparative models and loads a scikit-learn tree pickle. The bundled freeze is an integrity check relative to the provided metadata. It grants no authenticity to externally supplied model folders.

## Ranked findings

| Priority | Finding | Consequence |
| --- | --- | --- |
| Critical | Successful, movement-aligned reaches from one session dominate the evidence. Evaluation contains only known condition-phase cells. | No independent session, novel task condition, or onset-free claim follows from the result. Treat the exposed split as development data for all new experiments. |
| Critical | The neural feature windows contain no direct target values in the examined code. Sample selection uses future knowledge of movement onset for streaming purposes, and the provenance notes allow noncausal source velocity processing. | The decoder is causal with respect to supplied bin endpoints. End-to-end real-time causality and positive-horizon forecasting remain unevaluated. |
| High | The strongest timing/condition control exceeds the published neural scores with privileged inputs. No residual target benchmark, negative control or held-out condition test was part of the release. | Isolate single-trial signal before interpreting an aggregate R² gain as evidence of improved dynamics modeling. |
| High | Ridge is a legitimate matched-history linear baseline. Trees use a narrow grid on 630 sparse features. The previous comparison omits a linear–nonlinear cascade, temporal regularization and a parameter-matched MLP. | The improvement bundles preprocessing, receptive-field bias, nonlinear capacity, checkpoint selection and ensembling. Attribution to dilation or temporal convolution is unsupported. |
| High | One validation block serves all model, checkpoint and blend decisions. Three seeds share the same data and the reported trial/block summaries are descriptive. | No uncertainty for a new session or population can be inferred. A paired trial/block analysis can describe conditional uncertainty. Independent sessions are needed for transfer claims. |
| Medium | `prepare.py` requires a fresh `data/` directory inside its root. Legacy synthetic and raw checks write named reports into their own package tree. | Run these checks in a disposable copy. The additive prepared baseline runner writes to stdout or creates a fresh external report. |
| Medium | Exact replay depends on NumPy/BLAS, sklearn and private tree internals. The retraining comparison uses Python `assert` and `zip` without checking top-level estimator and feature-threshold cardinality. The public package lacks CI and an explicit software license. | Run with assertions enabled. Strengthen comparison and add separate exact-versus-tolerance reporting before adding platforms. Confirm licensing before assuming redistribution rights for the release code. |

The release is strong on preservation for a small CPU study. Its central gap is an experiment that forces a decoder to generalize beyond event-aligned, familiar trajectories. The reported score cannot be compared directly to the official NLB velocity result because the split, bins, feature construction and scoring protocol differ. [NLB paper](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/979d472a84804b9f647bc185a877a8b5-Paper-round2.pdf)

## Reproduction commands

Use Python 3.12 with `requirements.txt`. Choose a new external run directory. The synthetic scripts write their historical report paths, so use a disposable copy for those and all raw checks.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run=$(mktemp -d)
python -m unittest discover -v
python verify_package.py
python check_project.py --output "$run/inference"
python audit/prepared_baseline.py --output "$run/prepared-baselines.json"
python reproduce.py "$run/retrain"
```

For raw replay, retrieve the pinned NWB with `download_raw.py` or use an existing file whose size and SHA-256 match `SOURCE.json`. Run `audit/postscore_audit.py --post-score-confirmed --raw /path/to/pinned.nwb --report "$run/raw-audit.json"` for the independent evaluation reconstruction and prediction checks. To rebuild every prepared split, copy the checkout to scratch, move its packaged `data/` aside inside that copy, place the pinned file under the copy's `raw/` using the original filename and run `prepare.py` there. Compare all NPZ fields against the packaged copies and compare the ledger and metadata excluding preparation timestamps and file hashes. Run the legacy timestamp and six-row checks with the packaged arrays still present. An exact raw-source hash and numerical parity should both appear in the next reproduction receipt.
