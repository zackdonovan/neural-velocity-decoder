"""Check split integrity and replay diagnostic baselines on the exposed Jenkins data."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ROLES = ("fit", "validation", "evaluation")


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def check_splits(data, ledger):
    previous_stop = None
    summary = {}
    seen_rows = set()
    seen_ids = set()
    for role in ROLES:
        entries = [entry for entry in ledger if entry["split"] == role]
        nominal_rows = [entry["source_trial_row"] for entry in entries]
        nominal_ids = {entry["trial_id"] for entry in entries}
        if (len(set(nominal_rows)) != len(entries) or len(nominal_ids) != len(entries)
                or seen_rows.intersection(nominal_rows) or seen_ids.intersection(nominal_ids)):
            raise ValueError(f"Duplicate trial identity in {role}")
        if any(a["stop"] > b["start"] + 1e-9 for a, b in zip(entries, entries[1:])):
            raise ValueError(f"Overlapping or unordered trials in {role}")
        seen_rows.update(nominal_rows)
        seen_ids.update(nominal_ids)

        d = data[role]
        used = [entry for entry in entries if entry["valid_target_bins"]]
        expected = [
            (entry["source_trial_row"], entry["trial_id"], bin_index)
            for entry in used for bin_index in entry["valid_target_bins"]
        ]
        actual = list(zip(d["source_trial_row"], d["trial_id"], d["bin_index"], strict=True))
        if (d["x"].shape != (len(actual), 7, len(d["unit_ids"]))
                or d["x"].dtype.kind not in "iu" or (d["x"] < 0).any()
                or d["y"].shape != (len(actual), 2) or not np.isfinite(d["y"]).all()
                or d["bin_end"].shape != (len(actual),)):
            raise ValueError(f"Invalid count, target or timestamp arrays in {role}")
        if expected != actual or not np.array_equal(d["unit_ids"], data["fit"]["unit_ids"]):
            raise ValueError(f"Ledger rows or unit order disagree in {role}")
        # Each older window shares six count bins with the next window in a trial.
        within_trial = (np.diff(d["source_trial_row"]) == 0) & (np.diff(d["bin_index"]) == 1)
        if not np.array_equal(d["x"][:-1][within_trial, 1:], d["x"][1:][within_trial, :-1]):
            raise ValueError(f"Inconsistent overlapping windows in {role}")
        cursor = 0
        for entry in used:
            bins = np.asarray(entry["valid_target_bins"])
            ends = d["bin_end"][cursor:cursor + len(bins)]
            cursor += len(bins)
            if (not np.isfinite(ends).all() or np.any(ends - 0.35 < entry["start"] - 1e-9)
                    or np.any(ends > entry["stop"] + 1e-9)
                    or not np.allclose(np.diff(ends), np.diff(bins) * 0.05, rtol=0, atol=1e-9)):
                raise ValueError(f"Invalid window timing in {role}, trial {entry['trial_id']}")
        gap = min(entry["start"] for entry in used) - previous_stop if previous_stop is not None else None
        if gap is not None and gap < 2:
            raise ValueError(f"Split purge violated in {role}")
        previous_stop = max(entry["stop"] for entry in entries)
        summary[role] = {"trials": len(used), "rows": len(actual), "gap_seconds": gap}
    return summary


def row_keys(data, conditions):
    return [
        (int(phase), *conditions[int(trial)])
        for phase, trial in zip(data["bin_index"], data["source_trial_row"], strict=True)
    ]


def fit_templates(targets, keys):
    by_phase = defaultdict(list)
    by_condition_phase = defaultdict(list)
    for key, y in zip(keys, targets, strict=True):
        by_phase[key[0]].append(y)
        by_condition_phase[key].append(y)
    return (
        {key: np.mean(values, axis=0) for key, values in by_phase.items()},
        {key: np.mean(values, axis=0) for key, values in by_condition_phase.items()},
    )


def metrics(y, prediction):
    residual = (y - prediction) ** 2
    mse = np.mean(residual)
    r2 = 1 - residual.sum(axis=0) / ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    return {"mse": float(mse), "rmse_mm_s": float(np.sqrt(mse)), "mean_coordinate_r2": float(r2.mean())}


def matched_trial_shuffle(data, prediction, conditions, repeats=100, seed=20261128):
    """Reassign complete prediction traces to other trials with matching metadata."""
    groups = defaultdict(list)
    for trial in np.unique(data["source_trial_row"]):
        indices = np.flatnonzero(data["source_trial_row"] == trial)
        phases = tuple(data["bin_index"][indices])
        groups[(conditions[int(trial)], phases)].append(indices)

    matched = [np.stack(rows) for rows in groups.values() if len(rows) > 1]
    if not matched:
        raise ValueError("No trials have a distinct donor with the same condition and phase schedule")
    mask = np.concatenate([rows.ravel() for rows in matched])
    truth = data["y"][mask]
    rng = np.random.default_rng(seed)
    shuffle_mses = []
    for _ in range(repeats):
        donor_rows = []
        for rows in matched:
            order = rng.permutation(len(rows))
            donor = np.empty_like(order)
            donor[order] = np.roll(order, 1)
            donor_rows.append(rows[donor].ravel())
        shuffled = prediction[np.concatenate(donor_rows)]
        shuffle_mses.append(float(np.mean((truth - shuffled) ** 2)))
    return {
        "matched_trials": sum(len(rows) for rows in matched),
        "matched_rows": len(mask),
        "seed": seed,
        "repeats": repeats,
        "paired_mse": float(np.mean((truth - prediction[mask]) ** 2)),
        "shuffled_mse_median": float(np.median(shuffle_mses)),
        "shuffled_mse_min": min(shuffle_mses),
        "shuffled_mse_max": max(shuffle_mses),
    }


def run():
    ledger = json.loads((ROOT / "data/TRIAL_LEDGER.json").read_text())
    data = {role: load_arrays(ROOT / "data" / f"{role}.npz") for role in ROLES}
    split_summary = check_splits(data, ledger)
    conditions = {
        entry["source_trial_row"]: (entry["maze_id"], entry["trial_version"])
        for entry in ledger
    }
    phase, condition_phase = fit_templates(data["fit"]["y"], row_keys(data["fit"], conditions))
    inputs = [f"data/{role}.npz" for role in ROLES]
    inputs += ["data/TRIAL_LEDGER.json", "scores/predictions.npz", "models/validation.npz"]
    report = {
        "input_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in inputs},
        "numpy": np.__version__,
        "scope": "Post hoc diagnostics on exposed prepared arrays. Phase and condition templates use audit metadata.",
        "splits": split_summary,
        "diagnostics": {},
    }
    eval_data = data["evaluation"]
    published = load_arrays(ROOT / "scores/predictions.npz")
    for field in ("y", "bin_index", "bin_end", "trial_id", "source_trial_row"):
        if not np.array_equal(published[field], eval_data[field]):
            raise ValueError(f"Saved predictions are misaligned on {field}")
    for role in ("validation", "evaluation"):
        d = data[role]
        keys = row_keys(d, conditions)
        phase_pred = np.stack([phase[key[0]] for key in keys])
        condition_pred = np.stack([condition_phase.get(key, phase[key[0]]) for key in keys])
        reference = load_arrays(ROOT / "models/validation.npz") if role == "validation" else published
        for field in ("y", "bin_end", "trial_id"):
            if not np.array_equal(reference[field], d[field]):
                raise ValueError(f"{role} predictions are misaligned on {field}")
        predictions = {
            "fit_mean": np.broadcast_to(data["fit"]["y"].mean(axis=0), d["y"].shape),
            "phase_template": phase_pred,
            "condition_phase_template": condition_pred,
            **{name: reference[name] for name in ("ridge_history", "trees", "tcn_ensemble")},
        }
        report["diagnostics"][role] = {
            "unseen_condition_phase_rows": sum(key not in condition_phase for key in keys),
            "metrics": {name: metrics(d["y"], p) for name, p in predictions.items()},
        }
    evaluation = report["diagnostics"]["evaluation"]["metrics"]
    losses = np.mean((eval_data["y"] - published["tcn_ensemble"]) ** 2, axis=1)
    reference_losses = np.mean((eval_data["y"] - published["ridge_history"]) ** 2, axis=1)
    trials = np.unique(eval_data["source_trial_row"])
    wins = sum(
        losses[eval_data["source_trial_row"] == trial].mean()
        < reference_losses[eval_data["source_trial_row"] == trial].mean()
        for trial in trials
    )
    report["evaluation_comparison"] = {
        "tcn_trial_wins_vs_history_ridge": int(wins),
        "tcn_relative_mse_gain_vs_history_ridge": 1 - evaluation["tcn_ensemble"]["mse"] / evaluation["ridge_history"]["mse"],
        "tcn_relative_mse_gain_vs_condition_phase": 1 - evaluation["tcn_ensemble"]["mse"] / evaluation["condition_phase_template"]["mse"],
        "blend_identical_to_tcn_ensemble": np.array_equal(published["blend"], published["tcn_ensemble"]),
    }
    report["tcn_matched_trial_shuffle"] = matched_trial_shuffle(
        eval_data, published["tcn_ensemble"], conditions
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write to a new JSON file. Defaults to stdout.")
    args = parser.parse_args()
    payload = json.dumps(run(), indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)


if __name__ == "__main__":
    main()
