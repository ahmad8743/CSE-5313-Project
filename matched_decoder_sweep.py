"""Compare both outer decoders on the same evidence across noise and thresholds."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from compare_histo_erasures import N, OBJECTS, THRESHOLDS, paired, punctured_unbundle, summary

DECODERS = ("exhaustive", "interpolation")
LABELS = ("all", *(str(t) for t in THRESHOLDS))
SIGMAS = (0.8, 1.0, 1.2)
SEED = 120726
FLOOR_LABEL = "0.025_with_floor"


def confidence_with_floor(eligible, confidence, floor):
    retained = eligible & (confidence >= 0.025)
    minimum = min(floor, int(eligible.sum()))
    restore = max(0, minimum - int(retained.sum()))
    dropped = np.flatnonzero(eligible & ~retained)
    ranked = dropped[np.argsort(-confidence[dropped], kind="stable")]
    retained[ranked[:restore]] = True
    assert retained.sum() == max((eligible & (confidence >= 0.025)).sum(), minimum)
    return retained


def run(core, ctx, count, sigma, seed, objects, erasure_floor=False, weighted_vote=False):
    if erasure_floor and weighted_vote:
        labels = ("0.0", "0.025", FLOOR_LABEL, "weighted_vote")
    elif weighted_vote:
        labels = ("modal_vote", "weighted_vote")
    elif erasure_floor:
        labels = ("0.0", "0.025", FLOOR_LABEL)
    else:
        labels = LABELS
    modal_baseline = FLOOR_LABEL if erasure_floor else "modal_vote"
    baseline = modal_baseline if weighted_vote and not erasure_floor else "0.0"
    rng = np.random.default_rng(seed)
    messages = list(np.ndindex((N,) * ctx["K"]))
    indices = {message: i for i, message in enumerate(messages)}
    encoded = np.array([core.encode(ctx, u) for u in messages])
    assert np.allclose(encoded.imag, 0)
    code = np.array([core.rs_encode(ctx, u) for u in messages])
    rows = []
    for i in range(count):
        ids = rng.choice(len(messages), objects, replace=False)
        truth = set(ids)
        observed = encoded[ids].sum(axis=0).real + rng.normal(0, sigma, N * N)
        soft = (ctx["H"].conj().T @ observed.reshape(N, N).T).real / N
        rounded = np.rint(soft).astype(int)
        support = core.support_matrix(rounded)
        true_hist = sum(core.ks_matrix(ctx, code[j]) for j in ids)
        correct = (true_hist == rounded).all(axis=0)
        _, estimated_objects, bad = core.corrupted_columns(ctx, rounded)
        eligible = np.ones(N, dtype=bool)
        eligible[bad] = False
        confidence = 0.5 - np.abs(soft - rounded).max(axis=0)
        estimates = [estimated_objects] * len(labels)
        weight = ctx["K"] - 1
        if weighted_vote:
            sums = rounded.sum(axis=0)
            totals, groups = np.unique(sums, return_inverse=True)
            scores = np.bincount(groups, weights=confidence)
            weighted_objects = int(totals[np.argmax(scores)])
            estimates = [estimated_objects, weighted_objects]
            masks = [
                confidence_with_floor(sums == estimate, confidence, estimate * weight + 1)
                for estimate in estimates
            ]
            if erasure_floor:
                masks[:0] = [eligible, eligible & (confidence >= 0.025)]
                estimates[:0] = [estimated_objects, estimated_objects]
        elif erasure_floor:
            fixed = eligible & (confidence >= 0.025)
            capped = confidence_with_floor(eligible, confidence, estimated_objects * weight + 1)
            masks = [eligible, fixed, capped]
        else:
            masks = [np.ones(N, dtype=bool), *(eligible & (confidence >= t) for t in THRESHOLDS)]
        cache, row = {}, {}
        for label, retained, estimate in zip(labels, masks, estimates, strict=True):
            key = retained.tobytes()
            if key not in cache:
                started = perf_counter()
                positions = np.flatnonzero(retained)
                matches = support[code[:, positions], positions]
                exhaustive = set(np.flatnonzero(matches.all(axis=1)))
                exhaustive_time = perf_counter() - started
                started = perf_counter()
                evidence = support * retained
                failed = False
                try:
                    if not evidence.any():
                        raise RuntimeError("no retained support")
                    if retained.all():
                        roots, _, _ = core.unbundle(ctx, evidence, d=1, agree=N)
                    else:
                        roots = punctured_unbundle(core, ctx, evidence, retained)
                    algebraic = {indices[tuple(core.message_of_poly(ctx, f))] for f in roots}
                except RuntimeError:
                    failed = True
                    algebraic = set()
                algebraic_time = perf_counter() - started
                assert algebraic <= exhaustive
                # All distinct support matches are roots whenever interpolation succeeds
                # with degree below retained agreement and yields a nonzero polynomial.
                if not failed:
                    assert algebraic == exhaustive
                cache[key] = {}
                for decoder, found, failure, seconds in (
                    ("exhaustive", exhaustive, False, exhaustive_time),
                    ("interpolation", algebraic, failed, algebraic_time),
                ):
                    cache[key][decoder] = {
                        "exact": found == truth,
                        "false_positives": len(found - truth),
                        "false_negatives": len(truth - found),
                        "retained": int(retained.sum()),
                        "incorrect_retained": int((~correct & retained).sum()),
                        "correct_erased": int((correct & ~retained).sum()),
                        "at_clean_column_bound": bool(
                            correct[retained].all() and retained.sum() > objects * (ctx["K"] - 1)
                        ),
                        "decode_failure": failure,
                        "decoder_seconds": seconds,
                    }
            for decoder in DECODERS:
                row[(decoder, label)] = {
                    **cache[key][decoder],
                    "below_estimated_floor": bool(retained.sum() <= estimate * weight),
                }
            row[("vote", label)] = {"exact": estimate == objects, "estimate": estimate}
        rows.append(row)
        if (i + 1) % 200 == 0:
            print(f"sigma={sigma}: {i + 1}/{count}", flush=True)
    return {
        label: {
            "metrics": {
                d: {
                    **summary(rows, (d, label)),
                    **{k: float(np.mean([r[(d, label)][k] for r in rows]))
                       for k in ("incorrect_retained", "correct_erased",
                                 "at_clean_column_bound", "below_estimated_floor")},
                }
                for d in DECODERS
            },
            ("vs_modal_vote" if weighted_vote and not erasure_floor else "vs_column_sum"): {
                d: paired(rows, (d, baseline), (d, label)) for d in DECODERS
            },
            **({"bundle_size_vote": {
                "correct": sum(r[("vote", label)]["exact"] for r in rows),
                "vs_modal_vote": paired(rows, ("vote", modal_baseline), ("vote", label)),
            }} if weighted_vote else {}),
            **({"vs_uncapped": {
                d: paired(rows, (d, "0.025"), (d, label)) for d in DECODERS
            }} if label == FLOOR_LABEL else {}),
            **({"vs_modal_vote": {
                d: paired(rows, (d, modal_baseline), (d, label)) for d in DECODERS
            }} if erasure_floor and weighted_vote and label == "weighted_vote" else {}),
            "interpolation_vs_exhaustive": paired(
                rows, ("exhaustive", label), ("interpolation", label)
            ),
        }
        for label in labels
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histo", type=Path, required=True)
    parser.add_argument("--dimension", type=int, choices=(2, 3), default=2,
                        help="Reed–Solomon message dimension K")
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--objects", type=int, default=OBJECTS)
    parser.add_argument("--sigmas", nargs="+", type=float, default=SIGMAS)
    parser.add_argument("--weighted-vote", action="store_true",
                       help="compare modal and confidence-weighted bundle-size estimates")
    parser.add_argument("--erasure-floor", action="store_true",
                        help="compare column-sum, threshold 0.025, and threshold with a floor")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.trials < 2 or not set(args.sigmas) <= set(SIGMAS):
        parser.error("requires at least two trials and sigma values from 0.8, 1.0, 1.2")
    codebook_size = N ** args.dimension
    if not 1 <= args.objects <= codebook_size:
        parser.error(f"objects must be between 1 and {codebook_size}")
    sys.path.insert(0, str(args.histo.resolve()))
    from streamlit_app import core

    ctx = core.build_context(2, 4, args.dimension)
    results = {
        "histo_commit": subprocess.check_output(
            ["git", "-C", str(args.histo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "numpy_version": np.__version__,
        "parameters": {"q": N, "K": args.dimension, "objects": args.objects, "interpolation_d": 1,
                       "trials_per_sigma": args.trials, "primary_threshold": 0.025,
                       "threshold_grid": ((0.025,) if args.weighted_vote and not args.erasure_floor else
                                          (0.0, 0.025) if args.erasure_floor else THRESHOLDS),
                       "erasure_floor": ("estimated t * (K - 1) + 1"
                                          if args.erasure_floor or args.weighted_vote else None),
                       "noise": "real AWGN"},
        "ablations": {
            "outer_decoder": DECODERS,
            "histogram_policy": (
                "modal vote versus sum of confidence weights by rounded column total; "
                "ties choose the smaller total; both use confidence threshold and floor"
                if args.weighted_vote and not args.erasure_floor else
                "column-sum only, uncapped confidence, confidence with floor, and "
                "confidence with floor and confidence-weighted tally vote"
                if args.weighted_vote else
                "modal rounded-sum filter and confidence erasures"
            ),
            "noise_sigma": args.sigmas,
        },
        "empty_mask": "all codewords match exhaustively; interpolation fails",
        "timing_note": "Decoder timings exclude preprocessing and codebook construction. "
                       "Identical masks are timed once per trial.",
        "noise_levels": {},
    }
    for sigma in args.sigmas:
        seed = SEED + SIGMAS.index(sigma) + 100 * (args.objects - OBJECTS)
        if args.erasure_floor:
            seed += 10000 * args.dimension
        if args.weighted_vote and not args.erasure_floor:
            seed += 30000 + 10000 * args.dimension
        results["noise_levels"][str(sigma)] = {
            "seed": seed,
            "policies": run(core, ctx, args.trials, sigma, seed, args.objects,
                            args.erasure_floor, args.weighted_vote),
        }
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
