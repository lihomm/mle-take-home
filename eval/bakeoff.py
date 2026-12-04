"""Offline evaluation of embedding models for the "Similar companies" panel.

Ground truth comes from eval/concepts.py: each description is one of 43 business activities written in English or
Malay, sometimes with a city.  We rank the DISTINCT descriptions against each other (identical texts removed), because
at the company level every activity has more than 4 identical-text twins and every model scores ~1.0 on a 4-card panel.

    uv run python -m eval.bakeoff                       # comparison table with 95% CIs + the brief's mock panel
    uv run python -m eval.bakeoff --large               # also the three larger models (~4.6 GB of downloads)
    uv run python -m eval.bakeoff --check               # regression gate for the production embedder (exit 1 if below)

Uncertainty: queries from the same activity are not independent (an activity's variants rise or fall together), so
confidence intervals come from a cluster bootstrap that resamples whole activities.
"""

import argparse
import hashlib
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.concepts import label, split_city
from eval.oracle import fold
from similar.embedding import MODEL_NAME, Embedder

FEED = Path(__file__).resolve().parent.parent / "data" / "feed.jsonl"
CHOSEN_MODEL = MODEL_NAME  # the gate tests exactly what the consumer uses
CHECK_MIN_RPREC = 0.90  # measured 0.936 for the chosen model; fail loudly on a real regression
MODELS = [
    "hashed-bow",
    "BAAI/bge-small-en-v1.5",
    CHOSEN_MODEL,
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "minishlab/potion-multilingual-128M",
]
# Larger models, each with the prompt its model card recommends for this kind of task (best of those tried).
LARGE_MODELS = {
    "google/embeddinggemma-300m": "task: sentence similarity | query: ",
    "Qwen/Qwen3-Embedding-0.6B-Q": "Instruct: Given a company's nature of business, in English or Malay, "
    "find companies in the same line of business\nQuery: ",
    "intfloat/multilingual-e5-large": "query: ",
}
MOCK_COMPANY = "SYN-001550"  # the company in the brief's mock panel
DIM = 384
METRICS = ["R-precision", "xlang_no_wrong", "city_leak@5", "ndcg@10"]
N_BOOT = 2000


def hashed_bow(texts: list[str]) -> np.ndarray:
    """Baseline: signed hashed bag of words."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        for tok in re.findall(r"\w+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            out[i, h % DIM] += 1 if (h >> 64) & 1 else -1
    return out


def embedder(name: str, prefix: str = ""):
    if name == "hashed-bow":
        return hashed_bow
    model = Embedder(name)  # the production wrapper: same cache directory and normalisation
    return lambda texts: np.array(model.embed([prefix + t for t in texts]), dtype=np.float32)


def normalise(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1, n)


def rank(sims: np.ndarray, q: int) -> np.ndarray:
    """Indices by similarity to q, highest first, ties by index, q itself excluded."""
    s = sims[q].copy()
    s[q] = -np.inf
    return np.lexsort((np.arange(len(s)), -s))[:-1]


def per_query(sims: np.ndarray, labs: list[dict]) -> dict[str, list[tuple[str, float]]]:
    """Each metric as [(query's activity, value)], so it can be averaged per query, per activity, or bootstrapped.

    - R-precision: with R other variants of the query's activity, the share of the top R that are those variants.
    - xlang_no_wrong: every result ranked above the first other-language variant of the same activity is also that
      activity (does the language barrier let a wrong business outrank the right one?).
    - city_leak@5: share of the top 5 that share the query's city but not its activity.
    - ndcg@10: gains 2 = same activity, 1 = same industry, 0 = otherwise; log2 discount; ideal over all candidates.
    """
    out: dict[str, list[tuple[str, float]]] = {m: [] for m in METRICS}
    for q, lq in enumerate(labs):
        c = lq["concept"]
        ranked = rank(sims, q)
        gains = [2 if labs[j]["concept"] == c else 1 if labs[j]["industry"] == lq["industry"] else 0 for j in ranked]
        ideal = sorted(gains, reverse=True)
        dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:10]))
        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal[:10]))
        out["ndcg@10"].append((c, dcg / idcg))
        r = gains.count(2)
        if r:
            out["R-precision"].append((c, gains[:r].count(2) / r))
        other_lang = [i for i, j in enumerate(ranked) if labs[j]["concept"] == c and labs[j]["lang"] != lq["lang"]]
        if other_lang:
            out["xlang_no_wrong"].append((c, float(all(labs[j]["concept"] == c for j in ranked[: other_lang[0]]))))
        if lq["city"]:
            leak = sum(labs[j]["city"] == lq["city"] and labs[j]["concept"] != c for j in ranked[:5]) / 5
            out["city_leak@5"].append((c, leak))
    return out


def score(vecs, labs: list[dict]) -> dict[str, float]:
    """Mean of each metric over queries. `vecs` are unit vectors (anything with `vecs @ vecs.T`)."""
    return {m: float(np.mean([v for _, v in rows])) for m, rows in per_query(vecs @ vecs.T, labs).items()}


def bootstrap(rows: list[tuple[str, float]], other: list[tuple[str, float]] | None = None, seed: int = 0):
    """Mean (or paired difference of means, `rows` - `other`) with a 95% cluster-bootstrap CI over activities."""
    by = defaultdict(list)
    for i, (c, v) in enumerate(rows):
        by[c].append(v - (other[i][1] if other else 0.0))
    clusters = list(by.values())
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(clusters), len(clusters))
        vals = [v for k in pick for v in clusters[k]]
        stats.append(np.mean(vals))
    point = float(np.mean([v for vs in clusters for v in vs]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return point, float(lo), float(hi)


def macro(rows: list[tuple[str, float]]) -> float:
    """Mean over activities of each activity's mean: every activity counts once, however many variants it has."""
    by = defaultdict(list)
    for c, v in rows:
        by[c].append(v)
    return float(np.mean([np.mean(vs) for vs in by.values()]))


def load_benchmark() -> tuple[dict, list[str], list[dict]]:
    """(final state, distinct active descriptions, their labels). Raises if any description is unlabelled."""
    state, _ = fold(FEED.read_text(encoding="utf-8").splitlines())
    texts = sorted({c.description for c in state.values() if c.status == "active" and c.description})
    labs = [label(t) for t in texts]
    unlabelled = [t for t, lab in zip(texts, labs, strict=True) if lab is None]
    if unlabelled:
        raise SystemExit(f"unlabelled descriptions: {unlabelled}")
    return state, texts, [lab for lab in labs if lab is not None]


def mock_panel(embed, state: dict) -> list[tuple[float, str, str]]:
    """Top 4 for the mock company over the full company corpus (ties by registration number)."""
    companies = sorted((reg, c.description) for reg, c in state.items() if c.status == "active" and c.description)
    texts = sorted({d for _, d in companies})
    v = normalise(embed(texts))
    idx = {t: i for i, t in enumerate(texts)}
    cv = v[[idx[d] for _, d in companies]]
    q = next(i for i, (reg, _) in enumerate(companies) if reg == MOCK_COMPANY)
    sims = cv @ cv[q]
    return [(float(sims[j]), companies[j][0], companies[j][1]) for j in rank(cv @ cv.T, q)[:4]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--large", action="store_true", help="also score the larger models in LARGE_MODELS")
    ap.add_argument(
        "--check", action="store_true", help=f"only score {CHOSEN_MODEL}; exit 1 if R-precision < {CHECK_MIN_RPREC}"
    )
    args = ap.parse_args()

    state, texts, labs = load_benchmark()
    n_act = len({lab["concept"] for lab in labs})
    print(f"{len(texts)} distinct descriptions, {n_act} business activities")

    if args.check:
        result = score(normalise(embedder(CHOSEN_MODEL)(texts)), labs)
        ok = result["R-precision"] >= CHECK_MIN_RPREC
        print(
            f"{CHOSEN_MODEL}: R-precision {result['R-precision']:.3f} (min {CHECK_MIN_RPREC}) "
            f"-> {'PASS' if ok else 'FAIL'}"
        )
        return 0 if ok else 1

    models = [(m, "") for m in args.models] + ([*LARGE_MODELS.items()] if args.large else [])
    results, panels = {}, {}
    for name, prefix in models:
        embed = embedder(name, prefix)
        embed(["warm-up"])  # load (and on first use download) the model before timing
        for variant in ("raw", "city-stripped"):
            inp = texts if variant == "raw" else [split_city(t)[0] for t in texts]
            t0 = time.perf_counter()
            vecs = normalise(embed(inp))
            results[name, variant] = (per_query(vecs @ vecs.T, labs), time.perf_counter() - t0)
        if not prefix:
            panels[name] = mock_panel(embed, state)

    base = results[CHOSEN_MODEL, "raw"][0] if (CHOSEN_MODEL, "raw") in results else None
    n = {m: len(rows) for m, rows in next(iter(results.values()))[0].items()}
    print("queries per metric: " + ", ".join(f"{m} {k}" for m, k in n.items()))
    print("[95% CI]: cluster bootstrap over activities. macro: every activity weighted equally.\n")
    head = f"{'model':<58}{'text':<14}{'R-prec [95% CI]':<22}{'macro':>7}  {'vs chosen [95% CI]':<24}"
    print(head + f"{'xlang [95% CI]':<22}{'leak@5':>8}{'ndcg@10':>9}{'embed_s':>9}")
    for (name, variant), (pq, secs) in results.items():
        rp = bootstrap(pq["R-precision"])
        xl = bootstrap(pq["xlang_no_wrong"])
        if base is not None and variant == "raw" and name != CHOSEN_MODEL:
            d = bootstrap(pq["R-precision"], base["R-precision"])
            delta = f"{d[0]:+.3f} [{d[1]:+.2f}, {d[2]:+.2f}]"
        else:
            delta = ""
        leak, ndcg = (np.mean([v for _, v in pq[m]]) for m in ("city_leak@5", "ndcg@10"))
        print(
            f"{name:<58}{variant:<14}{rp[0]:.3f} [{rp[1]:.2f}, {rp[2]:.2f}]     {macro(pq['R-precision']):>7.3f}  "
            f"{delta:<24}{xl[0]:.3f} [{xl[1]:.2f}, {xl[2]:.2f}]     {leak:>8.3f}{ndcg:>9.3f}{secs:>9.2f}"
        )

    print(f"\nTop 4 for {MOCK_COMPANY} ({state[MOCK_COMPANY].description!r}), raw text:")
    for name, panel in panels.items():
        print(f"\n  {name}")
        for sim, reg, desc in panel:
            print(f"    {sim:.3f}  {reg}  {desc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
