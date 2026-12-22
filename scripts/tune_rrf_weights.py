"""Offline weighted-RRF sweep for the Arabic legal retrieval benchmark.

This script does not modify retrieval settings or the ChromaDB collection.
It evaluates alternative Dense/BM25 weights using the same chunk-level RRF
fusion and article-level de-duplication used by the retrieval audit.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from rag.retrieve import DENSE_CANDIDATES, RRF_K, expand_query, load_retriever, tokenize

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "configs" / "evaluation_questions.json"
# Keep the current setting in the sweep, then test progressively stronger BM25.
WEIGHT_PAIRS = (
    (1.0, 1.0),
    (1.0, 1.5),
    (1.0, 2.0),
    (1.0, 2.5),
    (1.0, 3.0),
    (1.0, 4.0),
    (1.0, 5.0),
)


def article_order(
    chunk_ids: list[str], ids: list[str], metadatas: list[dict[str, Any]]
) -> list[str]:
    index_by_id = {chunk_id: i for i, chunk_id in enumerate(ids)}
    ordered: list[str] = []
    for chunk_id in chunk_ids:
        index = index_by_id.get(chunk_id)
        if index is None:
            continue
        article = str((metadatas[index] or {}).get("article_number", "Unknown"))
        if article not in ordered:
            ordered.append(article)
    return ordered


def build_channel_ranks(case: dict[str, Any], state: Any) -> tuple[dict[str, int], dict[str, int]]:
    model, collection, documents, _metadatas, ids, doc_tokens, df, avgdl = state
    query = case["question"]
    query_tokens = set(tokenize(expand_query(query)))

    embedding = model.encode(query, normalize_embeddings=True).tolist()
    dense_data = collection.query(
        query_embeddings=[embedding],
        n_results=min(DENSE_CANDIDATES, collection.count()),
        include=["metadatas"],
    )
    dense_ids = dense_data["ids"][0] if dense_data.get("ids") else []
    dense_ranks = {chunk_id: rank for rank, chunk_id in enumerate(dense_ids, 1)}

    total_docs = len(documents)
    k1, b = 1.5, 0.75
    lexical_scores: list[tuple[str, float]] = []
    for i, tokens in enumerate(doc_tokens):
        if not tokens:
            continue
        counts = Counter(tokens)
        length = len(tokens)
        score = 0.0
        for token in query_tokens:
            tf = counts.get(token, 0)
            if not tf:
                continue
            term_df = df.get(token, 0)
            idf = math.log(1 + (total_docs - term_df + 0.5) / (term_df + 0.5))
            norm = k1 * (1 - b + b * length / max(avgdl, 1))
            score += idf * tf * (k1 + 1) / (tf + norm)
        if score > 0:
            lexical_scores.append((ids[i], score))
    lexical_scores.sort(key=lambda item: item[1], reverse=True)
    lexical_ranks = {
        chunk_id: rank
        for rank, (chunk_id, _score) in enumerate(lexical_scores, 1)
    }
    return dense_ranks, lexical_ranks


def rank_articles(
    dense_ranks: dict[str, int],
    lexical_ranks: dict[str, int],
    dense_weight: float,
    lexical_weight: float,
    ids: list[str],
    metadatas: list[dict[str, Any]],
) -> list[str]:
    scores: dict[str, float] = {}
    for chunk_id, rank in dense_ranks.items():
        scores[chunk_id] = scores.get(chunk_id, 0.0) + dense_weight / (RRF_K + rank)
    for chunk_id, rank in lexical_ranks.items():
        scores[chunk_id] = scores.get(chunk_id, 0.0) + lexical_weight / (RRF_K + rank)
    ranked_ids = sorted(scores, key=scores.get, reverse=True)
    return article_order(ranked_ids, ids, metadatas)


def main() -> None:
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    arabic_cases = [case for case in cases if case.get("language") == "ar"]
    state = load_retriever()
    _model, _collection, _documents, metadatas, ids, *_rest = state

    channels = [(case, *build_channel_ranks(case, state)) for case in arabic_cases]
    reports: list[dict[str, Any]] = []

    print("\nOffline RRF weight sweep (no settings or database changes).")
    print("Metrics use article-level ranks after de-duplicating chunks.\n")
    for dense_weight, lexical_weight in WEIGHT_PAIRS:
        recalls5: list[float] = []
        recalls10: list[float] = []
        reciprocal_ranks: list[float] = []
        case_ranks: dict[str, int | None] = {}

        for case, dense_ranks, lexical_ranks in channels:
            ranked = rank_articles(
                dense_ranks, lexical_ranks, dense_weight, lexical_weight, ids, metadatas
            )
            expected = {str(number) for number in case["expected_article_numbers"]}
            relevant_rank = next(
                (rank for rank, article in enumerate(ranked, 1) if article in expected),
                None,
            )
            case_ranks[case["id"]] = relevant_rank
            recalls5.append(float(relevant_rank is not None and relevant_rank <= 5))
            recalls10.append(float(relevant_rank is not None and relevant_rank <= 10))
            reciprocal_ranks.append(
                1.0 / relevant_rank if relevant_rank is not None and relevant_rank <= 10 else 0.0
            )

        report = {
            "dense_weight": dense_weight,
            "lexical_weight": lexical_weight,
            "recall@5": sum(recalls5) / len(recalls5) if recalls5 else 0.0,
            "recall@10": sum(recalls10) / len(recalls10) if recalls10 else 0.0,
            "mrr@10": sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0,
            "case_ranks": case_ranks,
        }
        reports.append(report)
        print(
            f"Dense={dense_weight:g}, BM25={lexical_weight:g} | "
            f"R@5={report['recall@5']:.3f} | "
            f"R@10={report['recall@10']:.3f} | "
            f"MRR@10={report['mrr@10']:.3f}"
        )
        for case_id, rank in case_ranks.items():
            print(f"  {case_id}: {rank if rank is not None else '>all'}")

    best = max(reports, key=lambda row: (row["mrr@10"], row["recall@5"], row["recall@10"]))
    print("\nBest by MRR@10, then Recall@5, then Recall@10:")
    print(
        f"Dense={best['dense_weight']:g}, BM25={best['lexical_weight']:g} | "
        f"R@5={best['recall@5']:.3f} | R@10={best['recall@10']:.3f} | "
        f"MRR@10={best['mrr@10']:.3f}"
    )
    print("NOTE: this is a small provisional benchmark; do not adopt a new weight without reviewing per-case regressions.")


if __name__ == "__main__":
    main()
