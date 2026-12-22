"""Audit dense, BM25, and hybrid article ranks for the Arabic benchmark.

This is diagnostic only: it does not modify the vector store or retrieval settings.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from rag.retrieve import (
    DENSE_CANDIDATES,
    expand_query,
    fuse_rankings,
    load_retriever,
    tokenize,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "configs" / "evaluation_questions.json"


def article_order(chunk_ids: list[str], ids: list[str], metadatas: list[dict[str, Any]]) -> list[str]:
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


def rank_of(expected: set[str], ordered: list[str]) -> str:
    rank = next((i for i, article in enumerate(ordered, start=1) if article in expected), None)
    return str(rank) if rank is not None else ">candidate-limit"


def main() -> None:
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    state = load_retriever()
    model, collection, documents, metadatas, ids, doc_tokens, df, avgdl = state
    total_docs = len(documents)

    print("\nRanks are article-level after deduplicating chunks. Lower is better.\n")
    for case in cases:
        if case.get("language") != "ar":
            continue
        query = case["question"]
        expected = {str(n) for n in case["expected_article_numbers"]}
        expanded = expand_query(query)
        q_tokens = set(tokenize(expanded))

        embedding = model.encode(query, normalize_embeddings=True).tolist()
        dense_data = collection.query(
            query_embeddings=[embedding],
            n_results=min(DENSE_CANDIDATES, collection.count()),
            include=["metadatas"],
        )
        dense_ids = dense_data["ids"][0] if dense_data.get("ids") else []
        dense_ranks = {chunk_id: rank for rank, chunk_id in enumerate(dense_ids, 1)}

        k1, b = 1.5, 0.75
        lexical_scores: list[tuple[str, float]] = []
        for i, tokens in enumerate(doc_tokens):
            if not tokens:
                continue
            counts = Counter(tokens)
            length = len(tokens)
            score = 0.0
            for token in q_tokens:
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
        lexical_ids = [chunk_id for chunk_id, _ in lexical_scores]
        lexical_ranks = {chunk_id: rank for rank, chunk_id in enumerate(lexical_ids, 1)}

        fused = fuse_rankings(dense_ranks, lexical_ranks)
        hybrid_ids = sorted(fused, key=fused.get, reverse=True)

        dense_articles = article_order(dense_ids, ids, metadatas)
        lexical_articles = article_order(lexical_ids, ids, metadatas)
        hybrid_articles = article_order(hybrid_ids, ids, metadatas)

        print(f"{case['id']} | expected={','.join(sorted(expected))}")
        print(
            f"  dense={rank_of(expected, dense_articles)} "
            f"lexical={rank_of(expected, lexical_articles)} "
            f"hybrid={rank_of(expected, hybrid_articles)}"
        )
        print(f"  dense top5:   {dense_articles[:5]}")
        print(f"  lexical top5: {lexical_articles[:5]}")
        print(f"  hybrid top5:  {hybrid_articles[:5]}")


if __name__ == "__main__":
    main()
