"""Check target mismatch and condition structure in the neural inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from research.run import fit_predict, folds, load, rows, targets_for, templates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    x, y, ids, maze, condition, entries = load()
    with threadpool_limits(limits=1):
        for i, (_, _, train, valid, fit, test) in enumerate(folds(maze, entries)):
            index_sets = (train, valid, fit)
            priors = (
                templates(y, condition, train, train, True)[0],
                templates(y, condition, train, valid)[0],
                templates(y, condition, fit, fit, True)[0],
            )
            phase_targets = [rows(y[index] - prior) for index, prior in zip(index_sets, priors)]
            residual, _, phase, template, _ = targets_for(y, condition, train, valid, fit, test)
            output = {"trial": ids[test]}
            costs = {}
            for label, targets, prior, center in (
                    ("phase_ridge", phase_targets, phase, None),
                    ("centered_ridge", residual, template, condition)):
                correction, stats, _, _ = fit_predict(
                    "ridge", x, train, valid, fit, test, targets, "robust", 7,
                    center_by_condition=center)
                output[label] = correction.reshape(prior.shape)+prior
                costs[label] = stats
            with (args.output / f"ablations{i}.npz").open("xb") as stream:
                np.savez_compressed(stream, **output)
            with (args.output / f"ablations{i}.json").open("x") as stream:
                json.dump(costs, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
