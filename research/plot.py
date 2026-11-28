"""Plot model comparisons and history/lag diagnostics from the summary."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    reports = json.loads((args.runs / "summary.json").read_text())["protocols"]
    plt.rcParams["svg.hashsalt"] = "jenkins-residual-decoding"
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained", sharex=True)
    residual_names = ["template", "res_ridge", "res_smooth", "res_cascade", "res_mlp",
                      "res_tcn", "res_undilated_wide", "res_tcn_ensemble", "centered_ridge"]
    residual_labels = ["Template alone", "Ridge", "Smooth ridge", "Cascade", "MLP", "Dilated TCN",
                       "Undilated TCN (2 layers)", "TCN ensemble", "Centered-input ridge"]
    direct_names = ["counts_" + name for name in ("ridge", "smooth", "cascade", "mlp",
                                                  "tcn", "undilated")]
    direct_labels = ["Ridge", "Smooth ridge", "Cascade", "MLP", "Dilated TCN",
                     "Undilated TCN (3 layers)"]
    for column, (protocol, report) in enumerate(reports.items()):
        for row, (names, labels, contract) in enumerate([
                (residual_names, residual_labels, "Metadata-assisted reconstruction"),
                (direct_names, direct_labels, "Counts-only prediction")]):
            ax = axes[row, column]
            values = [report["pooled"][name]["rmse"] for name in names]
            colors = ["#b67636" if name == "template" else "#316782" for name in names]
            ax.barh(labels[::-1], values[::-1], color=colors[::-1])
            ax.set_title(f"{protocol.capitalize()} · {contract}")
            ax.grid(axis="x", alpha=0.2)
    for ax in axes[1]:
        ax.set_xlabel("RMSE (mm/s)")
    fig.savefig(args.runs / "comparison.svg", metadata={"Date": None})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    for protocol, report in reports.items():
        score = report["pooled"]
        axes[0].plot([50, 150, 350], [score[key]["rmse"] for key in
                                     ("res_ridge_h1", "res_ridge_h3", "res_ridge")],
                     "o-", label=protocol.capitalize())
        axes[1].plot([-100, -50, 0, 50, 100], [score[f"lag_{lag:+d}"]["rmse"]
                                               for lag in range(-2, 3)], "o-")
    axes[0].set_xlabel("Count history (ms)")
    axes[1].set_xlabel("Input shift (ms, positive is later)")
    for ax in axes:
        ax.set_ylabel("RMSE (mm/s)")
        ax.grid(alpha=0.2)
    axes[0].legend()
    fig.savefig(args.runs / "history_lag.svg", metadata={"Date": None})
    for name in ("comparison.svg", "history_lag.svg"):
        path = args.runs / name
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    main()
