"""Regenerate the report's threshold-sweep figure from saved trial counts."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "results/matched_decoder_sweep.json")
    parser.add_argument("--output", type=Path, default=root / "figures/threshold-sweep.pdf")
    args = parser.parse_args()

    data = json.loads(args.input.read_text())
    parameters = data["parameters"]
    thresholds = parameters["threshold_grid"]
    trials = parameters["trials_per_sigma"]
    levels = sorted(data["noise_levels"].items(), key=lambda item: float(item[0]))
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(
        1, len(levels), sharex=True, sharey=True, squeeze=False,
        layout="constrained", figsize=(7.0, 2.1),
    )
    for axis, (sigma, level) in zip(axes[0], levels, strict=True):
        for decoder, label, marker, color, line in (
            ("exhaustive", "Exhaustive", "o", "#0072B2", "-"),
            ("interpolation", "Interpolation", "s", "#D55E00", "--"),
        ):
            recovery = [
                100 * level["policies"][str(t)]["metrics"][decoder]["exact"] / trials
                for t in thresholds
            ]
            axis.plot(thresholds, recovery, label=label, marker=marker,
                      markersize=3, color=color, linestyle=line)
        axis.axvline(parameters["primary_threshold"], color=".35", linestyle=":", linewidth=.8)
        axis.set(title=rf"$\sigma={sigma}$", xlabel=r"Confidence threshold $\tau$", ylim=(-2, 103))
        axis.set_xticks([0, .05, .10, .15, .20], ["0", ".05", ".10", ".15", ".20"])
        axis.grid(axis="y", alpha=.28)
    axes[0, 0].set_ylabel("Exact recovery (%)")
    axes[0, 0].legend(loc="lower left", fontsize=7)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
