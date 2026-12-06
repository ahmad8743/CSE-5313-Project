"""Reconstructed from the original conversation, not recovered source.

Run with Python 3.12 and numpy==2.3.5:
    python reconstructed_experiments.py

Outputs:
    rank_track.py
    erasure_track.py
    replicate_erasure.py
    requirements.txt
    results/reconstructed_rank.json
    results/reconstructed_erasure.json
    results/reconstructed_replication.json
    results/reconstruction_comparison.json

The erasure experiment uses exhaustive support matching, NOT the paper's
complete polynomial-time, error-tolerant outer decoder.
"""
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def save(name, value):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(value, indent=2) + "\n")


# ---------- Track A: binary linear-code recovery ----------

def messages(k):
    return (
        (np.arange(1 << k, dtype=np.uint32)[:, None] >> np.arange(k)) & 1
    ).astype(np.uint8)


def encode(x, g):
    return (1 - 2 * ((x @ g) % 2).astype(np.int16)).astype(np.int16)


def affine_solve(a, b):
    a = np.asarray(a, dtype=np.uint8)
    b = np.asarray(b, dtype=np.uint8)
    m, k = a.shape
    aug = np.column_stack((a, b)).copy()
    pivots, r = [], 0
    for col in range(k):
        choices = np.flatnonzero(aug[r:, col])
        if not len(choices):
            continue
        row = r + choices[0]
        aug[[r, row]] = aug[[row, r]]
        others = np.flatnonzero(aug[:, col])
        others = others[others != r]
        aug[others] ^= aug[r]
        pivots.append(col)
        r += 1
        if r == m:
            break
    if np.any((~aug[:, :k].any(axis=1)) & (aug[:, k] != 0)):
        return None
    particular = np.zeros(k, dtype=np.uint8)
    particular[pivots] = aug[:r, k]
    free = [j for j in range(k) if j not in pivots]
    basis = np.zeros((len(free), k), dtype=np.uint8)
    for j, col in enumerate(free):
        basis[j, col] = 1
        basis[j, pivots] = aug[:r, col]
    return particular, basis, r


def rank(a):
    return affine_solve(a, np.zeros(len(a), dtype=np.uint8))[2]


def constraints(y, t, g, method):
    fixed = np.flatnonzero(np.abs(y) == t).tolist()
    bits = [int(y[j] < 0) for j in fixed]
    groups = [
        np.flatnonzero(y == t - 2 * i).tolist() for i in range(t + 1)
    ]
    sizes = [
        min(len(groups[i]), (t - 1) // min(i, t - i))
        for i in range(1, t)
    ]
    i = 1 + int(np.argmax(sizes))
    available = groups[i].copy()
    for _ in range(sizes[i - 1]):
        j = available[0]
        if method == "rank_greedy":
            current = rank(g[:, fixed].T)
            j = next(
                (v for v in available
                 if rank(g[:, fixed + [v]].T) > current),
                j,
            )
        available.remove(j)
        fixed.append(j)
        bits.append(int(i > t // 2))
    return fixed, np.asarray(bits, dtype=np.uint8)


def recover(y, t, g, mu, method):
    residual, found, steps = y.copy(), [], []
    threshold = g.shape[1] * (1 + mu) / 2
    for remaining in range(t, 1, -1):
        started = perf_counter()
        fixed, bits = constraints(residual, remaining, g, method)
        solution = affine_solve(g[:, fixed].T, bits)
        if solution is None:
            return found, steps, False
        particular, basis, r = solution
        setup_seconds = perf_counter() - started
        accepted, examined = None, 0
        search_started = perf_counter()
        for coeff in messages(len(basis)):
            x = particular ^ ((coeff @ basis) % 2)
            c = encode(x, g)
            examined += 1
            if float(residual @ c) > threshold:
                accepted = x, c
                break
        steps.append({
            "remaining": remaining,
            "fixed_coordinates": len(fixed),
            "rank": r,
            "free_dimension": g.shape[0] - r,
            "candidates_available": 1 << (g.shape[0] - r),
            "candidates_examined": examined,
            "setup_seconds": setup_seconds,
            "search_seconds": perf_counter() - search_started,
        })
        if accepted is None:
            return found, steps, False
        found.append(accepted[0])
        residual -= accepted[1]
    if not np.all(np.abs(residual) == 1):
        return found, steps, False
    last = affine_solve(g.T, ((1 - residual) // 2).astype(np.uint8))
    if last is None:
        return found, steps, False
    found.append(last[0])
    return found, steps, True


def rank_tests():
    rng = np.random.default_rng(4313)
    for _ in range(50):
        k = 6
        a = rng.integers(0, 2, (rng.integers(0, 10), k), dtype=np.uint8)
        x = rng.integers(0, 2, k, dtype=np.uint8)
        b = (a @ x) % 2
        particular, basis, r = affine_solve(a, b)
        brute = messages(k)
        brute = brute[np.all((brute @ a.T) % 2 == b, axis=1)]
        generated = particular ^ ((messages(len(basis)) @ basis) % 2)
        assert len(brute) == 1 << (k - r)
        assert {tuple(v) for v in brute} == {tuple(v) for v in generated}

        g = rng.integers(0, 2, (k, 40), dtype=np.uint8)
        ids = rng.choice(1 << k, 7, replace=False)
        cs = encode(messages(k)[ids], g)
        for method in ("baseline", "rank_greedy"):
            fixed, bits = constraints(cs.sum(axis=0), 7, g, method)
            assert np.any(np.all(((1 - cs[:, fixed]) // 2) == bits, axis=1))

    g = messages(4).T
    original = messages(4)[[1, 3, 7, 9, 12]]
    y = encode(original, g).sum(axis=0)
    for method in ("baseline", "rank_greedy"):
        found, _, valid = recover(y, 5, g, 0.0, method)
        assert valid
        assert {tuple(v) for v in found} == {tuple(v) for v in original}
    assert affine_solve(
        np.array([[1], [1]], dtype=np.uint8),
        np.array([0, 1], dtype=np.uint8),
    ) is None


def run_rank():
    rank_tests()
    rng = np.random.default_rng(5313)
    settings = [
        (128, 12, 5), (128, 12, 7),
        (256, 12, 5), (256, 12, 7),
        (1024, 10, 3), (1024, 10, 5),
    ]
    records, summary = [], []
    for n, k, t in settings:
        msg = messages(k)
        for trial in range(30):
            g = rng.integers(0, 2, (k, n), dtype=np.uint8)
            assert rank(g.T) == k
            code = encode(msg, g)
            mu = float(np.max(np.abs(code[1:].sum(axis=1)))) / n
            ids = rng.choice(1 << k, t, replace=False)
            truth = {tuple(v) for v in msg[ids]}
            y = code[ids].sum(axis=0)
            guaranteed = bool((2 * t - 1) * mu < 1)
            for method in ("baseline", "rank_greedy"):
                started = perf_counter()
                found, steps, valid = recover(y, t, g, mu, method)
                seconds = perf_counter() - started
                exact = bool(
                    valid and len(found) == t
                    and {tuple(v) for v in found} == truth
                )
                if guaranteed:
                    assert exact, "Failure inside sufficient guarantee"
                records.append({
                    "n": n, "k": k, "t": t, "trial": trial,
                    "method": method, "incoherence": mu,
                    "guaranteed": guaranteed, "exact": exact,
                    "seconds": seconds, "steps": steps,
                })
        for method in ("baseline", "rank_greedy"):
            rs = [
                r for r in records
                if (r["n"], r["k"], r["t"], r["method"])
                == (n, k, t, method)
            ]
            summary.append({
                "n": n, "k": k, "t": t, "method": method,
                "exact": sum(r["exact"] for r in rs),
                "guaranteed": sum(r["guaranteed"] for r in rs),
                "median_seconds": float(np.median([r["seconds"] for r in rs])),
                "mean_candidates_examined": float(np.mean([
                    sum(s["candidates_examined"] for s in r["steps"])
                    for r in rs
                ])),
            })
        print("Rank:", summary[-2:], flush=True)
    result = {"seed": 5313, "summary": summary, "records": records}
    save("reconstructed_rank.json", result)
    return result


# ---------- Track B: RS/Hadamard confidence erasures ----------

def gf_mul(a, b, q):
    modulus = {8: 0b1011, 16: 0b10011}[q]
    result = 0
    while b:
        if b & 1:
            result ^= a
        b >>= 1
        a <<= 1
        if a & q:
            a ^= modulus
    return result


def construction(q):
    code = np.array([
        [gf_mul(a, x, q) ^ b for x in range(q)]
        for a in range(q) for b in range(q)
    ], dtype=int)
    h = np.array([
        [1 - 2 * ((a & b).bit_count() % 2) for b in range(q)]
        for a in range(q)
    ], dtype=float)
    return code, h


def histogram(code, chosen, q):
    counts = np.zeros((q, q), dtype=int)
    for index in chosen:
        counts[np.arange(q), code[index]] += 1
    return counts


def decode(code, rounded, retained):
    # All support matches are returned. No oracle or top-t truncation.
    supports = rounded[np.arange(code.shape[1])[None, :], code] > 0
    return np.flatnonzero(np.all(supports[:, retained], axis=1))


def erasure_tests():
    rng = np.random.default_rng(734)
    for q in (8, 16):
        for a in range(1, q):
            assert sorted(gf_mul(a, b, q) for b in range(q)) == list(range(q))
        for a in range(q):
            for b in range(q):
                for c in range(q):
                    assert gf_mul(a, b ^ c, q) == (
                        gf_mul(a, b, q) ^ gf_mul(a, c, q)
                    )
        code, h = construction(q)
        assert np.array_equal(h.T @ h, q * np.eye(q))
        assert np.unique(code, axis=0).shape[0] == q * q
        for a in range(q):
            for b in range(q):
                assert np.array_equal(h[:, a] * h[:, b], h[:, a ^ b])
        agreements = (code[:, None, :] == code[None, :, :]).sum(axis=2)
        np.fill_diagonal(agreements, 0)
        assert agreements.max() == 1
        for t in (2, 3):
            for _ in range(30):
                chosen = np.sort(rng.choice(len(code), t, replace=False))
                hist = histogram(code, chosen, q)
                assert np.allclose((hist @ h.T) @ h / q, hist)
                assert np.array_equal(decode(code, hist, np.ones(q, bool)), chosen)
                retained = np.zeros(q, bool)
                retained[rng.choice(q, t + 1, replace=False)] = True
                assert np.array_equal(decode(code, hist, retained), chosen)


def trials(q, t, sigma, count, seed, thresholds):
    rng = np.random.default_rng(seed)
    code, h = construction(q)
    outcomes = []
    for _ in range(count):
        chosen = np.sort(rng.choice(len(code), t, replace=False))
        hist = histogram(code, chosen, q)
        observed = hist @ h.T + rng.normal(0, sigma, (q, q))
        soft = observed @ h / q
        rounded = np.rint(soft).astype(int)
        valid = (rounded >= 0).all(axis=1) & (rounded.sum(axis=1) == t)
        confidence = 0.5 - np.abs(soft - rounded).max(axis=1)
        correct = (rounded == hist).all(axis=1)
        row = []
        for threshold in thresholds:
            retained = valid & (confidence >= threshold)
            recovered = decode(code, rounded, retained)
            row.append({
                "success": bool(np.array_equal(recovered, chosen)),
                "retained": int(retained.sum()),
                "incorrect_retained": int((retained & ~correct).sum()),
                "correct_erased": int((~retained & correct).sum()),
                "false_positives": int(np.setdiff1d(recovered, chosen).size),
                "false_negatives": int(np.setdiff1d(chosen, recovered).size),
                "candidate_count": int(len(recovered)),
                "overfull_candidate_set": bool(len(recovered) > t),
            })
        outcomes.append(row)
    return outcomes


def summarize(rows, index):
    return {
        key: float(np.mean([row[index][key] for row in rows]))
        for key in rows[0][index]
    }


def paired_counts(rows, index):
    baseline = sum(row[0]["success"] for row in rows)
    modified = sum(row[index]["success"] for row in rows)
    wins = sum(row[index]["success"] and not row[0]["success"] for row in rows)
    losses = sum(row[0]["success"] and not row[index]["success"] for row in rows)
    return baseline, modified, wins, losses


def run_erasure():
    erasure_tests()
    thresholds = [0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2]
    configs = [(8, 2, s) for s in (0.6, 0.9, 1.2, 1.5)]
    configs += [(8, 3, s) for s in (0.6, 0.9, 1.2)]
    configs += [(16, 3, s) for s in (1.0, 1.4, 1.8, 2.2)]
    summaries, raw = [], []
    for i, (q, t, sigma) in enumerate(configs):
        train = trials(q, t, sigma, 300, 20000 + i, thresholds)
        test = trials(q, t, sigma, 1000, 40000 + i, thresholds)
        selected = max(
            range(len(thresholds)),
            key=lambda j: sum(row[j]["success"] for row in train),
        )
        # max() preserves the first threshold on ties, preferring less erasure.
        baseline, modified, wins, losses = paired_counts(test, selected)
        entry = {
            "q": q, "K": 2, "objects": t, "sigma": sigma,
            "selected_threshold": thresholds[selected],
            "baseline_successes": baseline,
            "modified_successes": modified,
            "paired_wins": wins, "paired_losses": losses,
            "baseline": summarize(test, 0),
            "confidence_erasure": summarize(test, selected),
        }
        summaries.append(entry)
        raw.append({"configuration": entry, "training": train, "test": test})
        print("Erasures:", entry, flush=True)
    result = {"thresholds": thresholds, "summary": summaries, "raw": raw}
    save("reconstructed_erasure.json", result)
    return result


def run_replication():
    erasure_tests()
    rows = trials(16, 3, 1.0, 3000, 935313, [0, 0.025])
    baseline, modified, wins, losses = paired_counts(rows, 1)
    delta = (wins - losses) / len(rows)
    variance = (wins + losses - len(rows) * delta**2) / (len(rows) - 1)
    half = 1.96 * math.sqrt(variance / len(rows))
    result = {
        "q": 16, "K": 2, "objects": 3, "sigma": 1.0,
        "threshold": 0.025, "seed": 935313, "trials": 3000,
        "baseline_successes": baseline, "modified_successes": modified,
        "paired_wins": wins, "paired_losses": losses,
        "baseline": summarize(rows, 0),
        "confidence_erasure": summarize(rows, 1),
        "success_difference": delta,
        "approximate_paired_difference_95pct_interval": [
            delta - half, delta + half
        ],
    }
    save("reconstructed_replication.json", result)
    print("Fresh-seed replication:", result, flush=True)
    return result


def run_all():
    # Recreate familiar entry points without overwriting existing files.
    files = {
        "rank_track.py":
            "from reconstructed_experiments import run_rank\n"
            "if __name__ == '__main__':\n    run_rank()\n",
        "erasure_track.py":
            "from reconstructed_experiments import run_erasure\n"
            "if __name__ == '__main__':\n    run_erasure()\n",
        "replicate_erasure.py":
            "from reconstructed_experiments import run_replication\n"
            "if __name__ == '__main__':\n    run_replication()\n",
        "requirements.txt": "numpy==2.3.5\n",
    }
    for name, content in files.items():
        path = ROOT / name
        if not path.exists():
            path.write_text(content)

    a = run_rank()
    b = run_erasure()
    c = run_replication()

    rank_totals = {
        method: sum(r["exact"] for r in a["records"] if r["method"] == method)
        for method in ("baseline", "rank_greedy")
    }
    strongest = next(
        r for r in b["summary"]
        if (r["q"], r["objects"], r["sigma"]) == (16, 3, 1.0)
    )
    comparison = {
        "reconstructed_source": True,
        "numpy_version": np.__version__,
        "rank_totals": rank_totals,
        "rank_matches_previous_counts":
            rank_totals == {"baseline": 167, "rank_greedy": 166},
        "strongest_pilot_matches_previous_counts":
            (strongest["selected_threshold"],
             strongest["baseline_successes"],
             strongest["modified_successes"],
             strongest["paired_wins"],
             strongest["paired_losses"]) == (0.025, 819, 877, 78, 20),
        "replication_matches_previous_counts":
            (c["baseline_successes"], c["modified_successes"],
             c["paired_wins"], c["paired_losses"]) == (2494, 2651, 221, 64),
        "note": (
            "Mismatch must be investigated, not tuned away. "
            "Timing equality is not expected. "
            "These are reconstructed experiments, not recovered originals. "
            "Outer decoding is the exhaustive zero-residual-error surrogate."
        ),
    }
    save("reconstruction_comparison.json", comparison)
    print("\nCOMPARISON WITH PREVIOUSLY REPORTED RESULTS")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    run_all()