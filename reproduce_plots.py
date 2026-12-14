"""Regenerate the threshold-sweep figure from saved or freshly simulated trials."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="plot a specific benchmark JSON file")
    source.add_argument("--rerun", action="store_true", help="run the threshold sweep before plotting")
    parser.add_argument("--histo", type=Path, default=root / "HIsto",
                        help="HIsto checkout for --rerun (defaults to the included submodule)")
    parser.add_argument("--trials", type=int, default=1000,
                        help="trials per noise level with --rerun")
    parser.add_argument("--output", type=Path, help="figure output path")
    args = parser.parse_args()

    input_path = args.input or root / "results/matched_decoder_sweep.json"
    default_name = "threshold-sweep-rerun.pdf" if args.rerun else "threshold-sweep.pdf"
    output_path = args.output or root / "figures" / default_name
    if args.rerun:
        if args.trials < 2:
            parser.error("--trials must be at least 2")
        if not (args.histo / "streamlit_app/core.py").is_file():
            parser.error("HIsto is missing. Run git submodule update --init --recursive.")
        input_path = output_path.with_name(f"{output_path.stem}-results.json")
        if input_path.exists() or output_path.exists():
            parser.error("rerun output already exists; choose a new path with --output")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            sys.executable, str(root / "matched_decoder_sweep.py"),
            "--histo", str(args.histo.resolve()), "--trials", str(args.trials),
            "--output", str(input_path),
        ], check=True)
        print(input_path)

    data = json.loads(input_path.read_text())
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
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    print(output_path)


if __name__ == "__main__":
    main()
