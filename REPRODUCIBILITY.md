# Reproduce the threshold-sweep figure

## Rerun the simulation and regenerate the figure

If you already cloned the repository without its submodule, initialize it:

    git submodule update --init --recursive

The HIsto submodule pins commit 57952a02657f03accfaf66e3cf5bb072e1ea1529,
the decoder revision used for the threshold sweep. From the project root, run:

    uv run --project HIsto --locked --group sage --managed-python --python 3.13 python reproduce_plots.py --rerun

The command uses HIsto's locked dependencies, including the SageMath packages.
The first run downloads dependencies. It regenerates 1,000 paired trials per
noise level for three-codeword bundles at q = N = 16 and K = 2, with the
benchmark's original seeds and threshold grid. The outputs are:

- figures/threshold-sweep-rerun-results.json
- figures/threshold-sweep-rerun.pdf

For a quick check, append --trials 10 --output figures/smoke.pdf to the
command. Use --output with a fresh path for repeated runs. The script
keeps generated counts separate from the checked-in benchmark data.

## Plot the saved results

With Python 3.12 or newer, run:

    python -m pip install -r requirements-plots.txt
    python reproduce_plots.py

This reads results/matched_decoder_sweep.json and writes
figures/threshold-sweep.pdf. HIsto, SageMath, and LaTeX are unnecessary for
this step. Each figure point divides the number of exact recoveries by
the number of trials. The dotted line marks the preset threshold, 0.025.
