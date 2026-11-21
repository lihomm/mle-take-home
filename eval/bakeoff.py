"""Offline evaluation of embedding models for the "Similar companies" panel.

Ground truth comes from eval/concepts.py: each description is one of 43 business activities written in English or
Malay, sometimes with a city.  We rank the DISTINCT descriptions against each other (identical texts removed), because
at the company level every activity has more than 4 identical-text twins and every model scores ~1.0 on a 4-card panel.

    uv run python -m eval.bakeoff                       # full comparison table + the README mock panel
    uv run python -m eval.bakeoff --check               # regression gate for the chosen model (exit 1 if below)
"""

import argparse
import hashlib
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

from eval.concepts import label, split_city
from eval.oracle import fold

FEED = Path(__file__).resolve().parent.parent / "data" / "feed.jsonl"
CHOSEN_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHECK_MIN_RPREC = 0.90  # measured 0.936 for the chosen model; fail loudly on a real regression
MODELS = [
    "hashed-bow",
    "BAAI/bge-small-en-v1.5",
    CHOSEN_MODEL,
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "minishlab/potion-multilingual-128M",
]
MOCK_COMPANY = "SYN-001550"  # the company in the README mock
DIM = 384


def hashed_bow(texts: list[str]) -> np.ndarray:
    """Baseline: signed hashed bag of words."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        for tok in re.findall(r"\w+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            out[i, h % DIM] += 1 if (h >> 64) & 1 else -1
    return out


def embedder(name: str):
    if name == "hashed-bow":
        return hashed_bow
    from fastembed import TextEmbedding

    model = TextEmbedding(name)
    return lambda texts: np.array(list(model.embed(texts)), dtype=np.float32)


def normalise(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1, n)


def rank(sims: np.ndarray, q: int) -> np.ndarray:
    """Indices by similarity to q, highest first, ties by index, q itself excluded."""
    s = sims[q].copy()
    s[q] = -np.inf
    return np.lexsort((np.arange(len(s)), -s))[:-1]


def score(vecs: np.ndarray, labs: list[dict]) -> dict[str, float]:
    sims = vecs @ vecs.T
    ndcg, rprec, xlang, leak = [], [], [], []
    for q, lq in enumerate(labs):
        ranked = rank(sims, q)
        gains = [
            2 if labs[j]["concept"] == lq["concept"] else 1 if labs[j]["industry"] == lq["industry"] else 0
            for j in ranked
        ]
        ideal = sorted(gains, reverse=True)
        dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:10]))
        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal[:10]))
        ndcg.append(dcg / idcg)
        r = gains.count(2)
        if r:  # R-precision: of the top R, how many are the R same-activity variants
            rprec.append(gains[:r].count(2) / r)
        other_lang = [
            i for i, j in enumerate(ranked) if labs[j]["concept"] == lq["concept"] and labs[j]["lang"] != lq["lang"]
        ]
        if other_lang:
            # Does the language barrier let a wrong business outrank the right one? ("In the top 5" was misleading:
            # same-language variants from other cities are also correct and often fill the top 5.)
            xlang.append(all(labs[j]["concept"] == lq["concept"] for j in ranked[: other_lang[0]]))
        if lq["city"]:
            leak.append(
                sum(labs[j]["city"] == lq["city"] and labs[j]["concept"] != lq["concept"] for j in ranked[:5]) / 5
            )
    return {
        "R-precision": _mean(rprec),
        "xlang_no_wrong": _mean(xlang),
        "city_leak@5": _mean(leak),
        "ndcg@10": _mean(ndcg),
    }


def _mean(xs: list) -> float:
    return sum(xs) / len(xs)


def mock_panel(embed, state: dict) -> list[tuple[float, str, str]]:
    """Top 4 for the README mock company over the full company corpus, as the service would rank them."""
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
    ap.add_argument(
        "--check", action="store_true", help=f"only score {CHOSEN_MODEL}; exit 1 if R-precision < {CHECK_MIN_RPREC}"
    )
    args = ap.parse_args()

    state, _ = fold(FEED.read_text(encoding="utf-8").splitlines())
    texts = sorted({c.description for c in state.values() if c.status == "active" and c.description})
    maybe_labs = [label(t) for t in texts]
    unlabelled = [t for t, lab in zip(texts, maybe_labs, strict=True) if lab is None]
    if unlabelled:
        print("unlabelled descriptions:", unlabelled, file=sys.stderr)
        return 1
    labs = [lab for lab in maybe_labs if lab is not None]
    print(f"{len(texts)} distinct descriptions, {len({lab['concept'] for lab in labs})} business activities\n")

    if args.check:
        result = score(normalise(embedder(CHOSEN_MODEL)(texts)), labs)
        ok = result["R-precision"] >= CHECK_MIN_RPREC
        print(
            f"{CHOSEN_MODEL}: R-precision {result['R-precision']:.3f} (min {CHECK_MIN_RPREC}) "
            f"-> {'PASS' if ok else 'FAIL'}"
        )
        return 0 if ok else 1

    keys = ["R-precision", "xlang_no_wrong", "city_leak@5", "ndcg@10", "embed_s"]
    print(f"{'model':<62}{'text':<15}" + "".join(f"{k:>16}" for k in keys))
    panels = {}
    for name in args.models:
        embed = embedder(name)
        for variant in ("raw", "city-stripped"):
            inp = texts if variant == "raw" else [split_city(t)[0] for t in texts]
            t0 = time.perf_counter()
            vecs = normalise(embed(inp))
            r = score(vecs, labs) | {"embed_s": time.perf_counter() - t0}
            print(f"{name:<62}{variant:<15}" + "".join(f"{r[k]:>16.3f}" for k in keys))
        panels[name] = mock_panel(embed, state)

    print(f"\nTop 4 for {MOCK_COMPANY} ({state[MOCK_COMPANY].description!r}), raw text:")
    for name, panel in panels.items():
        print(f"\n  {name}")
        for sim, reg, desc in panel:
            print(f"    {sim:.3f}  {reg}  {desc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
