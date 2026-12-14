# Reproduce the threshold-sweep figure

Use Python 3.12 or newer. From this directory, run:

    python -m pip install -r requirements-plots.txt
    python reproduce_plots.py

The script reads the saved exact-recovery counts in
results/matched_decoder_sweep.json and writes figures/threshold-sweep.pdf.
HIsto, SageMath, and a LaTeX installation are unnecessary for plotting.
Use --output PATH to write the figure elsewhere.

The data contain 1,000 paired trials per noise level for three-codeword
bundles at q = N = 16 and K = 2. Each point divides the number of exact
recoveries by the number of trials. The dotted line marks the preset
confidence threshold, 0.025.

## Rerun the simulation

To regenerate the trial counts, use the benchmark scripts in the full
CSE-5313-Project repository and a separate HIsto checkout at commit
57952a02657f03accfaf66e3cf5bb072e1ea1529. In the HIsto checkout, run
uv sync --locked --group sage to install its environment. From the
CSE-5313-Project checkout, use that environment's Python:

    /path/to/HIsto/.venv/bin/python matched_decoder_sweep.py \
      --histo /path/to/HIsto --output /tmp/matched_decoder_sweep.json
    python reproduce_plots.py --input /tmp/matched_decoder_sweep.json

HIsto's repository is https://github.com/Harshahi/HIsto.
