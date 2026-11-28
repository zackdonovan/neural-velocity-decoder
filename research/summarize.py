"""Report per-fold losses, whole-trial shuffles and paired block intervals."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def losses(y, p):
    return ((y - p)**2).mean(axis=1)


def score(y, p):
    axis = losses(y, p).mean(0)
    return dict(mse=float(axis.mean()), rmse=float(np.sqrt(axis.mean())),
                mse_per_axis=axis.tolist(),
                r2_per_axis=(1 - axis/y.reshape(-1, 2).var(0)).tolist())


def matched_shuffle(d, label, block, repeats=100):
    groups = defaultdict(list)
    for i, key in enumerate(d["condition"]):
        groups[(int(key), i // block)].append(i)
    groups = [np.array(group) for group in groups.values() if len(group) > 1]
    eligible = np.concatenate(groups)
    truth = d["truth"][eligible]
    priors = d["template"][eligible]
    corrections = d[label] - d["template"]
    rng = np.random.default_rng(12497)
    results = []
    for _ in range(repeats):
        donors = []
        for group in groups:
            order = rng.permutation(len(group))
            assignments = np.empty_like(order)
            assignments[order] = np.roll(order, 1)
            donors.extend(group[assignments])
        results.append(float(losses(truth, priors + corrections[donors]).mean()))
    return dict(trials=len(eligible), source_trial_rows=d["trial"][eligible].tolist(),
                block=block, seed=12497, actual=score(truth, d[label][eligible]),
                template=score(truth, priors), shuffled_mse=results)


def paired_interval(loss_pair, block, replicates=4000):
    """Keep validation-fold composition fixed and resample within each scored fold."""
    rng = np.random.default_rng(9061)
    sample = np.zeros((replicates, 2))
    total = np.zeros(2)
    trials = 0
    for pair in loss_pair:
        n = len(pair)
        starts = rng.integers(0, n-block+1, size=(replicates, (n+block-1)//block))
        indices = (starts[..., None] + np.arange(block)).reshape(replicates, -1)[:, :n]
        sample += pair[indices].sum(axis=1)
        total += pair.sum(axis=0)
        trials += n
    difference = (sample[:, 0] - sample[:, 1])/trials
    relative = 1 - sample[:, 1]/sample[:, 0]
    return dict(block=block, trials=trials, replicates=replicates, seed=9061,
                mse_difference=float((total[0]-total[1])/trials),
                mse_ci=np.percentile(difference, [2.5, 97.5]).tolist(),
                relative_gain=float(1-total[1]/total[0]),
                relative_ci=np.percentile(relative, [2.5, 97.5]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    runs = args.runs
    results = {}
    by_protocol = defaultdict(list)
    reserved = {"truth", "lag_truth", "trial", "maze", "condition", "support"}
    for i in range(8):
        stats = json.loads((runs / f"fold{i}.json").read_text())
        with np.load(runs / f"fold{i}.npz") as archive, np.load(runs / f"ablations{i}.npz") as extra:
            d = dict(archive)
            if not np.array_equal(extra["trial"], d["trial"]):
                raise ValueError("Ablation trial order mismatch")
            for name in ("phase_ridge", "centered_ridge"):
                d[name] = extra[name]
        scores = {k: score(d["lag_truth" if k.startswith("lag_") else "truth"], p)
                  for k, p in d.items() if k not in reserved}
        controls = {k: [matched_shuffle(d, k, block) for block in (len(d["trial"]), 50)]
                    for k in ("res_ridge", "res_tcn", "centered_ridge")}
        decomposition = {}
        for label in ("res_ridge", "res_tcn", "res_tcn_ensemble"):
            correction = d[label] - d["template"]
            residual = d["truth"] - d["template"]
            decomposition[label] = {
                "correction_mse": float(np.mean(correction**2)),
                "twice_residual_correction_product": float(2*np.mean(residual*correction)),
            }
        results[str(i)] = dict(decomposition=decomposition, protocol=stats["protocol"], test_trials=len(d["trial"]),
                               unseen_trials=int((d["support"] == 0).sum()),
                               median_donors=float(np.median(d["support"])),
                               scores=scores, shuffle=controls)
        by_protocol[stats["protocol"]].append(d)
    comparisons = [("template", "res_ridge"), ("template", "res_tcn"),
                   ("template", "res_tcn_ensemble"), ("template", "centered_ridge"),
                   ("res_ridge", "centered_ridge"),
                   *( (baseline, "res_tcn") for baseline in
                      ("res_ridge", "res_smooth", "res_cascade", "res_mlp", "res_undilated", "res_undilated_wide") ),
                   *((baseline, "counts_tcn") for baseline in
                     ("counts_ridge", "counts_smooth", "counts_cascade", "counts_mlp", "counts_undilated")),
                   ("phase", "phase_ridge"),
                   ("res_ridge", "phase_ridge"), ("res_tcn", "res_tcn_ensemble")]
    summary = {}
    for protocol, datasets in by_protocol.items():
        truth = np.concatenate([d["truth"] for d in datasets])
        lag_truth = np.concatenate([d["lag_truth"] for d in datasets])
        pooled = {k: score(lag_truth if k.startswith("lag_") else truth,
                           np.concatenate([d[k] for d in datasets]))
                  for k in datasets[0] if k not in reserved}
        intervals = {}
        for a, b in comparisons:
            pair = [np.column_stack([losses(d["truth"], d[k]).mean(axis=1) for k in (a, b)])
                    for d in datasets]
            intervals[f"{a} vs {b}"] = [paired_interval(pair, block) for block in (5, 10, 20)]
        summary[protocol] = dict(pooled=pooled, intervals=intervals)
    with (runs / "summary.json").open("x") as stream:
        json.dump(dict(folds=results, protocols=summary), stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
