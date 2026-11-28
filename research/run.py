"""Run development-only comparisons on the packaged Jenkins movement windows."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_info, threadpool_limits

from audit.prepared_baseline import ROOT, ROLES, check_splits, load_arrays
from engine import scaler, transform
from research.models import Network, linear_candidates


def load():
    ledger = json.loads((ROOT / "data/TRIAL_LEDGER.json").read_text())
    arrays = {role: load_arrays(ROOT / "data" / f"{role}.npz") for role in ROLES}
    check_splits(arrays, ledger)
    trial_ids = np.concatenate([arrays[role]["source_trial_row"][::8] for role in ROLES])
    selected = {entry["source_trial_row"]: entry for entry in ledger}
    entries = [selected[trial] for trial in trial_ids]
    x = np.concatenate([arrays[role]["x"] for role in ROLES]).reshape(-1, 8, 7, 90)
    y = np.concatenate([arrays[role]["y"] for role in ROLES]).reshape(-1, 8, 2)
    phases = np.concatenate([arrays[role]["bin_index"] for role in ROLES]).reshape(-1, 8)
    if not np.all(phases == phases[0]) or len(set(trial_ids)) != len(trial_ids):
        raise ValueError("Expected eight common phases per unique trial")
    maze = np.array([entry["maze_id"] for entry in entries])
    _, condition = np.unique([(entry["maze_id"], entry["trial_version"])
                              for entry in entries], axis=0, return_inverse=True)
    return x, y, trial_ids, maze, condition, entries


def templates(y, condition, fit, query, leave_one_out=False):
    """Average complete aligned trajectories, with a phase-only fallback."""
    if leave_one_out and not np.array_equal(fit, query):
        raise ValueError("Leave-one-out requires matching fit and query indices")
    adjustment = y[query] if leave_one_out else 0
    phase = (y[fit].sum(axis=0) - adjustment) / (len(fit) - leave_one_out)
    phase = np.broadcast_to(phase, y[query].shape)
    result = phase.copy()
    support = np.zeros(len(query), dtype=int)
    donors = defaultdict(list)
    for trial in fit:
        donors[condition[trial]].append(trial)
    for key in np.unique(condition[query]):
        mask = condition[query] == key
        group = donors[key]
        count = len(group) - leave_one_out
        if count > 0:
            subtract = y[query[mask]] if leave_one_out else 0
            result[mask] = (y[group].sum(axis=0) - subtract) / count
            support[mask] = count
    return phase, result, support


def folds(maze, entries):
    starts = np.array([entry["start"] for entry in entries])
    stops = np.array([entry["stop"] for entry in entries])

    def purge(fit, test, seconds=2):
        distance = np.maximum(starts[fit, None] - stops[test],
                              starts[test] - stops[fit, None])
        return fit[(distance >= seconds).all(axis=1)]

    n = len(maze)
    for i, test in enumerate(np.array_split(np.arange(n // 2, n), 4)):
        fit = purge(np.arange(test[0]), test)
        valid = fit[-len(fit)//5:]
        train = purge(fit[fit < valid[0]], valid)
        yield "rolling", i, train, valid, fit, test
    for i, (fit, test) in enumerate(GroupKFold(n_splits=4).split(maze, groups=maze)):
        valid = fit[-len(fit)//5:]
        train = purge(fit[fit < valid[0]], valid)
        if np.intersect1d(maze[fit], maze[test]).size:
            raise ValueError("Maze leakage")
        yield "grouped", i, train, valid, fit, test


def rows(x):
    return x.reshape(-1, *x.shape[2:])


def preprocess(x, y, train, other, kind, scale_windows):
    a, b = rows(x[train]), rows(x[other])
    # Release scaler, fit on unique physical bins when windows overlap.
    full = np.concatenate([scale_windows[train, 0], scale_windows[train, 1:, -1]], axis=1)
    s = scaler({"counts": full.reshape(-1, full.shape[-1]), "y": y})
    return transform(a, s, kind), transform(b, s, kind)


def center_inputs(a, b, condition, train, other, phases):
    fit = np.arange(len(train))
    query = np.arange(len(train), len(train)+len(other))
    data = np.concatenate((a, b)).reshape(len(train)+len(other), phases, *a.shape[1:])
    keys = condition[np.concatenate((train, other))]
    expected_fit = templates(data, keys, fit, fit, True)[1]
    expected_query = templates(data, keys, fit, query)[1]
    return a-rows(expected_fit), b-rows(expected_query)


def fit_predict(name, x, train, valid, fit, test, targets, kind, seed, scale_windows=None,
                center_by_condition=None):
    if scale_windows is None:
        scale_windows = x
    start = time.perf_counter()
    cpu_start = time.process_time()
    a, b = preprocess(x, targets[0], train, valid, kind, scale_windows)
    c, d = preprocess(x, targets[2], fit, test, kind, scale_windows)
    if center_by_condition is not None:
        a, b = center_inputs(a, b, center_by_condition, train, valid, x.shape[1])
        c, d = center_inputs(c, d, center_by_condition, fit, test, x.shape[1])
    y, v, refit = targets
    scale = y.std(axis=0).clip(1e-9)
    mean = y.mean(axis=0)
    yn = (y-mean)/scale
    refit_mean, refit_scale = refit.mean(axis=0), refit.std(axis=0).clip(1e-9)
    refit_norm = (refit-refit_mean)/refit_scale
    grid = []
    if name in ("ridge", "smooth", "cascade"):
        settings = (100, 600, 2400, 9600) if name != "smooth" else (25, 150, 600, 2400)
        for alpha, (predict, _) in zip(settings, linear_candidates(name, a, yn, settings)):
            grid.append((float(np.mean((v - (predict(b)*scale+mean))**2)), alpha, 0))
        _, setting, epoch = min(grid)
        predict, params = next(linear_candidates(name, c, refit_norm, (setting,)))
        def predict_native(z):
            return predict(z)*refit_scale+refit_mean
    else:
        for penalty in (0.0001, 0.01):
            net = Network(name, a.shape[1:], seed)
            for epoch in net.epochs(a, yn, penalty, seed, 24):
                if epoch in (8, 24):
                    prediction = net.forward(b)[0]*scale+mean
                    grid.append((float(np.mean((v-prediction)**2)), penalty, epoch))
        _, setting, epoch = min(grid)
        net = Network(name, c.shape[1:], seed)
        for _ in net.epochs(c, refit_norm, setting, seed, epoch):
            pass
        params = sum(p.size for p in net.p)
        def predict_native(z):
            return net.forward(z)[0]*refit_scale+refit_mean
    prediction = predict_native(d)
    train_seconds = time.perf_counter() - start
    cpu_seconds = time.process_time() - cpu_start
    latencies = []
    for j in range(120):
        tick = time.perf_counter_ns()
        predict_native(d[j % len(d):j % len(d)+1])
        latencies.append((time.perf_counter_ns() - tick)/1000)
    return prediction, dict(parameters=params, wall_seconds=train_seconds,
                            cpu_seconds=cpu_seconds, validation_grid=grid, setting=setting,
                            epochs=epoch, latency_us=np.percentile(latencies, [50, 95, 99]).tolist()), predict_native, d


def targets_for(y, condition, train, valid, fit, test):
    inner_fit = templates(y, condition, train, train, True)[1]
    inner_val = templates(y, condition, train, valid)[1]
    phase, template, cells = templates(y, condition, fit, test)
    outer_fit = templates(y, condition, fit, fit, True)[1]
    residual = [rows(y[index] - prior) for index, prior in
                zip((train, valid, fit), (inner_fit, inner_val, outer_fit))]
    direct = [rows(y[index]) for index in (train, valid, fit)]
    return residual, direct, phase, template, cells


def run_fold(x, y, ids, maze, condition, split):
    protocol, number, train, valid, fit, test = split
    residual, direct, phase, template, cells = targets_for(y, condition, train, valid, fit, test)
    truth = y[test]
    output = {"truth": truth, "trial": ids[test], "maze": maze[test],
              "condition": condition[test], "support": cells,
              "phase": phase, "template": template}
    models = {}
    ensemble_members = []

    def run(label, name, inputs=x, targets=residual, kind="robust", seed=7, prior=template):
        prediction, stats, predict, design = fit_predict(
            name, inputs, train, valid, fit, test, targets, kind, seed, scale_windows=x)
        if label in ("res_tcn", "res_tcn_seed23", "res_tcn_seed51"):
            ensemble_members.append((predict, design))
        output[label] = prediction.reshape(prior.shape) + prior
        models[label] = stats

    for name in ("ridge", "smooth", "cascade", "mlp", "mlp_small", "tcn", "tcn_small", "undilated", "undilated_wide"):
        run(f"res_{name}", name)
    for name in ("ridge", "smooth", "cascade", "mlp", "tcn", "undilated"):
        run(f"counts_{name}", name, targets=direct, prior=np.zeros_like(template))
    for name in ("ridge", "tcn"):
        run(f"res_{name}_raw", name, kind="raw")
    for seed in (23, 51):
        run(f"res_tcn_seed{seed}", "tcn", seed=seed)
    output["res_tcn_ensemble"] = np.mean([output[k] for k in
                                         ("res_tcn", "res_tcn_seed23", "res_tcn_seed51")], axis=0)
    members = [models[k] for k in ("res_tcn", "res_tcn_seed23", "res_tcn_seed51")]
    ensemble = {key: sum(m[key] for m in members)
                for key in ("parameters", "wall_seconds", "cpu_seconds")}
    times = []
    for j in range(120):
        tick = time.perf_counter_ns()
        np.mean([predict(design[j:j+1]) for predict, design in ensemble_members], axis=0)
        times.append((time.perf_counter_ns() - tick)/1000)
    ensemble["latency_us"] = np.percentile(times, [50, 95, 99]).tolist()
    models["res_tcn_ensemble"] = ensemble
    for bins in (1, 3):
        run(f"res_ridge_h{bins}", "ridge", inputs=x[:, :, -bins:])
    # Same target phases (positions 2–5) for every lag. Positive lag uses later counts.
    lag_y = y[:, 2:6]
    lag_targets, _, _, lag_template, _ = targets_for(lag_y, condition, train, valid, fit, test)
    output["lag_truth"] = lag_y[test]
    output["lag_template"] = lag_template
    for lag in (-2, -1, 0, 1, 2):
        run(f"lag_{lag:+d}", "ridge", inputs=x[:, 2+lag:6+lag],
            targets=lag_targets, prior=lag_template)
    stats = dict(protocol=protocol, fold=number, train=ids[train].tolist(),
                 validation=ids[valid].tolist(), refit=ids[fit].tolist(),
                 test=ids[test].tolist(), models=models)
    return output, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fold", type=int, choices=range(8), required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    x, y, ids, maze, condition, entries = load()
    with threadpool_limits(limits=1):
        output, stats = run_fold(x, y, ids, maze, condition, list(folds(maze, entries))[args.fold])
        stats["environment"] = dict(python=platform.python_version(), numpy=np.__version__,
                                    platform=platform.platform(), blas=threadpool_info())
    files = [*(f"data/{role}.npz" for role in ROLES), "data/TRIAL_LEDGER.json"]
    stats["inputs_sha256"] = {file: hashlib.sha256((ROOT / file).read_bytes()).hexdigest()
                              for file in files}
    with (args.output / f"fold{args.fold}.npz").open("xb") as stream:
        np.savez_compressed(stream, **output)
    with (args.output / f"fold{args.fold}.json").open("x") as stream:
        json.dump(stats, stream, indent=2, allow_nan=False)
    print(args.fold, stats["protocol"], "complete", flush=True)


if __name__ == "__main__":
    main()
