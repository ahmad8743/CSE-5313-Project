"""Paired real-AWGN benchmark using HIsto's Sidorenko–Fischer decoder."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

THRESHOLDS = (0.0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2)
N = 16
OBJECTS = 3
SIGMA = 1.0


def punctured_unbundle(core, ctx, support, retained):
    """Use HIsto's interpolation and root scoring with a punctured degree budget."""
    from sage.coding.guruswami_sudan.interpolation import gs_interpolation_linalg

    alphabet = ctx["points"]
    points = [(alphabet[j], alphabet[a]) for a, j in zip(*np.nonzero(support))]
    agreement = int(retained.sum())
    tau = len(points) - agreement
    weight = ctx["K"] - 1
    # Degrees above this cannot fit the interpolation budget.
    for ell in range(2, (agreement - 1) // weight + 1):
        try:
            polynomial = gs_interpolation_linalg(points, tau, (1, ell), weight)
        except (IndexError, ValueError):
            continue
        return [f for f, score in core._scored_roots(ctx, polynomial, 1, support)
                if score >= agreement]
    raise RuntimeError("no interpolation polynomial at the punctured degree bound")


def trials(core, ctx, count, seed, thresholds, include_hard, punctured):
    rng = np.random.default_rng(seed)
    messages = list(map(tuple, np.ndindex(N, N)))
    encoded = np.array([core.encode(ctx, u) for u in messages])
    assert np.allclose(encoded.imag, 0)
    rows = []
    for trial in range(count):
        ids = rng.choice(len(messages), OBJECTS, replace=False)
        truth = {messages[i] for i in ids}
        observed = encoded[ids].sum(axis=0).real + rng.normal(0, SIGMA, N * N)
        soft = (ctx["H"].conj().T @ observed.reshape(N, N).T).real / N
        rounded = np.rint(soft).astype(int)
        _, _, bad = core.corrupted_columns(ctx, rounded)
        eligible = np.ones(N, dtype=bool)
        eligible[bad] = False
        confidence = 0.5 - np.abs(soft - rounded).max(axis=0)
        masks = {str(t): eligible & (confidence >= t) for t in thresholds}
        if include_hard:
            masks["hard"] = np.ones(N, dtype=bool)
        support = core.support_matrix(rounded)
        outcomes = {}
        cache = {}
        for label, retained in masks.items():
            key = retained.tobytes()
            if key not in cache:
                started = perf_counter()
                evidence = support * retained
                failed = False
                try:
                    if not evidence.any():
                        raise RuntimeError("no retained support")
                    if punctured and not retained.all():
                        roots = punctured_unbundle(core, ctx, evidence, retained)
                    else:
                        roots, _, _ = core.unbundle(
                            ctx, evidence, d=1, agree=int(retained.sum())
                        )
                    found = {tuple(core.message_of_poly(ctx, f)) for f in roots}
                except RuntimeError:
                    failed = True
                    found = set()
                cache[key] = {
                    "exact": found == truth,
                    "false_positives": len(found - truth),
                    "false_negatives": len(truth - found),
                    "retained": int(retained.sum()),
                    "decode_failure": failed,
                    "decoder_seconds": perf_counter() - started,
                }
            outcomes[label] = cache[key]
        rows.append(outcomes)
        if (trial + 1) % 100 == 0:
            print(f"seed {seed}: {trial + 1}/{count}", flush=True)
    return rows


def summary(rows, label):
    outcomes = [row[label] for row in rows]
    return {
        "exact": sum(r["exact"] for r in outcomes),
        "decode_failures": sum(r["decode_failure"] for r in outcomes),
        "mean_false_positives": float(np.mean([r["false_positives"] for r in outcomes])),
        "mean_false_negatives": float(np.mean([r["false_negatives"] for r in outcomes])),
        "mean_retained": float(np.mean([r["retained"] for r in outcomes])),
        "median_decoder_seconds": float(np.median([r["decoder_seconds"] for r in outcomes])),
    }


def paired(rows, baseline, modified):
    diff = np.array([int(r[modified]["exact"]) - int(r[baseline]["exact"]) for r in rows])
    delta = float(diff.mean())
    half = float(1.96 * diff.std(ddof=1) / np.sqrt(len(diff)))
    return {
        "wins": int((diff == 1).sum()),
        "losses": int((diff == -1).sum()),
        "exact_difference": delta,
        "approx_paired_95pct_interval": [delta - half, delta + half],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histo", type=Path, required=True)
    parser.add_argument("--train", type=int, default=300)
    parser.add_argument("--test", type=int, default=3000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--punctured", action="store_true",
                        help="also reduce the degree budget after erasures")
    args = parser.parse_args()
    if args.train < 1 or args.test < 2:
        parser.error("use at least one training trial and two test trials")
    sys.path.insert(0, str(args.histo.resolve()))
    from streamlit_app import core

    ctx = core.build_context(2, 4, 2)
    clean = [(0, 0), (1, 2), (3, 4)]
    decoded = core.decode(ctx, core.bundle_of(ctx, clean))
    assert set(map(tuple, decoded["messages"])) == set(clean)

    training = trials(core, ctx, args.train, 85313, THRESHOLDS, False, args.punctured)
    scores = {str(t): summary(training, str(t))["exact"] for t in THRESHOLDS}
    chosen = max(THRESHOLDS, key=lambda t: scores[str(t)])
    print(f"Training exact recoveries: {scores}; selected {chosen}", flush=True)
    test_thresholds = tuple(dict.fromkeys((0.0, chosen, 0.025)))
    test = trials(core, ctx, args.test, 935313, test_thresholds, True, args.punctured)
    result = {
        "histo_commit": subprocess.check_output(
            ["git", "-C", str(args.histo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "parameters": {"q": N, "K": 2, "objects": OBJECTS, "real_awgn_sigma": SIGMA,
                       "d": 1, "train": args.train, "train_seed": 85313,
                       "test": args.test, "test_seed": 935313},
        "policy": {
            "interpolation_degree_bound_exclusive": "retained positions" if args.punctured else "q",
            "agreement_threshold": "retained positions",
            "column_sum": "HIsto's modal rounded count",
        },
        "numpy_version": np.__version__,
        "timing": "Stage B only, with identical masks timed once per trial.",
        "training_exact_by_threshold": scores,
        "selected_threshold": chosen,
        "hard": summary(test, "hard"),
        "column_sum": summary(test, "0.0"),
        "column_sum_plus_confidence": summary(test, str(chosen)),
        "column_sum_vs_hard": paired(test, "hard", "0.0"),
        "confidence_vs_column_sum": paired(test, "0.0", str(chosen)),
        "confidence_vs_hard": paired(test, "hard", str(chosen)),
        "fixed_0.025": summary(test, "0.025"),
        "fixed_0.025_vs_column_sum": paired(test, "0.0", "0.025"),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
