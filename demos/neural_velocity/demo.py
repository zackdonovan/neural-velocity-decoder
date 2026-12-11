"""Offline held-trial decoder replay. Supply a trusted checkout at the documented pin."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

PIN = "fc00f4253638e9e39daf35cb85028dba9a8fde4d"
MANIFEST = "786993b63ee633de2f93ba2c9587f5963a794c6a803398174da26f77eae12e26"
SIZES = {"fit": 1032, "validation": 343, "evaluation": 344}
MODELS = ("ridge_history", "tcn_ensemble")


def verify(root):
    ancestry = subprocess.run(
        ["git", "--no-replace-objects", "-C", root, "merge-base", "--is-ancestor", PIN, "HEAD"]
    )
    if ancestry.returncode:
        raise ValueError("cannot verify descent from pinned scientific base")
    manifest = (root / "PACKAGE_MANIFEST.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("wrong manifest")
    files = json.loads(manifest)["files"]
    for name, pin in files.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != pin["sha256"]:
            raise ValueError(f"changed input: {name}")
    return len(files)


def row_keys(data, trials):
    expected = [(r["trial_id"], r["source_trial_row"], b) for r in trials for b in r["valid_target_bins"]]
    actual = list(zip(data["trial_id"], data["source_trial_row"], data["bin_index"], strict=True))
    if actual != expected or not np.all(np.diff(data["bin_end"]) > 0):
        raise ValueError("row order or split identity mismatch")
    return [(r["maze_id"], r["trial_version"], b) for r in trials for b in r["valid_target_bins"]]


def main(root, out):
    files = verify(root)
    sys.path.insert(0, str(root))
    from infer import predict_file
    ledger = json.loads((root / "data/TRIAL_LEDGER.json").read_text())
    groups = defaultdict(list)
    scores, weights, trial_counts = {}, {}, {}
    previous_stop = -np.inf
    with TemporaryDirectory() as scratch:
        for split, size in SIZES.items():
            trials = [r for r in ledger if r["split"] == split and r["reason"] is None]
            if len(trials) != size or trials[0]["start"] - previous_stop < 2:
                raise ValueError("chronological split or boundary purge mismatch")
            previous_stop = trials[-1]["stop"]
            trial_counts[split] = size
            with np.load(root / f"data/{split}.npz") as d:
                keys = row_keys(d, trials)
                if split == "fit":
                    for key, y in zip(keys, d["y"], strict=True):
                        groups[key].append(y)
                    template = {key: np.mean(rows, axis=0) for key, rows in groups.items()}
                    continue
                inp, pred = [Path(scratch) / f"{split}-{name}.npz" for name in ("counts", "velocity")]
                x = d["x"]
                np.savez(inp, x=x, unit_ids=d["unit_ids"])
                predict_file(inp, pred)
                base = np.array([template[k] for k in keys])
                truth = d["y"]
                with np.load(pred) as p:
                    if split == "validation":
                        for name in MODELS:
                            delta = p[name] - base
                            norm = np.sum(delta**2)
                            weights[name] = float(np.clip(np.sum((truth-base)*delta)/norm, 0, 1)) if norm else 0.
                        continue
                    with np.load(root / "scores/predictions.npz") as frozen:
                        for name in (*p.files, "trial_id", "bin_index", "bin_end", "source_trial_row", "y"):
                            np.testing.assert_array_equal(frozen[name], p[name] if name in p else d[name])
                    predictions = {name: p[name] for name in MODELS}
                    predictions["condition_phase"] = base
                    for name in MODELS:
                        predictions["template+" + name] = base + weights[name]*(p[name]-base)
                    scores = {k: float(np.sqrt(np.mean((v-truth)**2))) for k,v in predictions.items()}
                    first = dict(trial=int(d["trial_id"][0]), counts_per_bin=x[0].sum(axis=1).tolist(),
                                 predicted=p["tcn_ensemble"][0].tolist(), measured=truth[0].tolist())
                    # Shared symmetric scale for the eight x-velocity samples of trial one.
                    traces = [truth[:8, 0], p["tcn_ensemble"][:8, 0]]
                    limit = max(1., max(float(np.abs(trace).max()) for trace in traces))
                    lines = []
                    for trace, color in zip(traces, ["#222", "#006db0"], strict=True):
                        points = " ".join(f"{50+50*i},{100-75*v/limit:.2f}" for i,v in enumerate(trace))
                        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{points}"/>')
                    out.mkdir(parents=True, exist_ok=False)
                    np.savez_compressed(out / "velocities.npz", trial_id=d["trial_id"], bin_index=d["bin_index"],
                                        measured=truth, **predictions)
    report = dict(session="Jenkins 2009-09-25", source=PIN, verified_files=files, trials=trial_counts,
                  rmse_mm_s=scores, validation_neural_weights=weights, first_window=first)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    rows = "".join(f"<tr><td>{condition}</td><td>{k}</td><td>{scores[k]:.2f}</td></tr>"
                   for k,condition in zip(scores, ["Counts only"]*2+["Condition and phase"]*3, strict=True))
    (out / "report.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Jenkins | Later-trial velocity decoding</title><main><h1>Later-trial velocity decoding</h1>
<p>Jenkins, 25 September 2009. Results pool two velocity coordinates over 344 later trials,
eight overlapping windows per trial. Lower RMSE is better.</p>
<table cellpadding="6"><thead><tr><th>Access</th><th>Estimator</th><th>RMSE (mm/s)</th></tr></thead>{rows}</table>
<p>Templates average fitting velocities by maze, version and phase. Both blends choose the neural
weight on the same earlier validation trials. All windows use offline movement alignment.</p>
<h2>First held window · trial {first['trial']}</h2><p>Spikes summed across 90 M1 units in each
50-ms bin: {first['counts_per_bin']}. The decoder receives the individual unit counts.</p>
<p>TCN predicted (x, y) {tuple(round(v,1) for v in first['predicted'])} mm/s.
Measured {tuple(round(v,1) for v in first['measured'])} mm/s.</p>
<h2>First held trial · x velocity</h2><p>Measured in black, TCN in blue. Successive windows
are 50 ms apart. Vertical range ±{limit:.1f} mm/s, horizontal line at zero.</p>
<svg viewBox="0 0 450 200" width="450" role="img" aria-label="Measured and decoded x velocity over eight windows">
<path d="M50 100H400" stroke="#999"/>{''.join(lines)}</svg>
<p>Data: Churchland and Kaufman, MC_Maze, DANDI 000128 v0.220113.0400, CC BY 4.0.
Single-session retrospective checkpoint replay.</p></main></html>""")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=Path(__file__).resolve().parents[2])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.source.resolve(), args.output.resolve())
