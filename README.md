# Confidence-Based Histogram Erasures

Clone the submission branch and its pinned HIsto dependency:

    git clone --branch work --recurse-submodules https://github.com/ahmad8743/CSE-5313-Project.git
    cd CSE-5313-Project

With [uv](https://docs.astral.sh/uv/) installed, rerun the threshold experiment and regenerate the figure from the new counts:

    uv run --project HIsto --locked --group sage --managed-python --python 3.13 python reproduce_plots.py --rerun

This runs 1,000 trials per noise level and writes the new counts and figure under figures/. To render the figure from the checked-in results, use Python 3.12 or newer:

    python -m pip install -r requirements-plots.txt
    python reproduce_plots.py

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for output paths and a quick smoke run.
