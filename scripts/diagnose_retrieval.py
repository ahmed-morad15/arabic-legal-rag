"""Inspect dense, lexical, and fused ranks for a single legal query.

This is a read-only diagnostic: it never changes the Chroma collection.
Run from the project root with: python -m scripts.diagnose_retrieval
"""
from __future__ import annotations

import math
from collections import Counter

from rag.retrieve import (
    DENSE_CANDIDATES,
    expand_query,
    fuse_rankings,
    load_retriever,
    retrieve,
    tokenize,
)


def main() -> None:
    query = input("Enter the Arabic legal query: ").strip()
    if not query:
        print("No query supplied.")
        return

    state = load_retriever()
    model, collection, documents, metadatas, ids, doc_tokens, df, avg_len = state
    expanded = expand_query(query)
    q_tokens = set(tokenize(expanded))

    count = collection.count()
    embedding = model.encode(query, normalize_embeddings=True).tolist()
    dense_result = collection.query(
        query_embeddings=[embedding],
        n_results=min(DENSE_CANDIDATES, count),
        include=["metadatas", "distances"],
    )
    dense_ids = dense_result["ids"][0] if dense_result["ids"] else []
    dense_rank = {chunk_id: rank for rank, chunk_id in enumerate(dense_ids, 1)}

    total_docs = len(documents)
    k1, b = 1.5, 0.75
    lexical_scores: list[tuple[str, float]] = []
    for index, tokens in enumerate(doc_tokens):
        if not tokens:
            continue
        counts = Counter(tokens)
        length = len(tokens)
        score = 0.0
        for token in q_tokens:
            tf = counts.get(token, 0)
            if not tf:
                continue
            token_df = df.get(token, 0)
            idf = math.log(1 + (total_docs - token_df + 0.5) / (token_df + 0.5))
            norm = k1 * (1 - b + b * length / max(avg_len, 1))
            score += idf * tf * (k1 + 1) / (tf + norm)
        if score > 0:
            lexical_scores.append((ids[index], score))
    lexical_scores.sort(key=lambda item: item[1], reverse=True)
    lexical_rank = {chunk_id: rank for rank, (chunk_id, _) in enumerate(lexical_scores, 1)}

    fused = fuse_rankings(dense_rank, lexical_rank)
    fused_rank = {
        chunk_id: rank
        for rank, chunk_id in enumerate(sorted(fused, key=fused.get, reverse=True), 1)
    }

    target_ids = [
        ids[i] for i, metadata in enumerate(metadatas)
        if str((metadata or {}).get("article_number")) == "157"
    ]
    print("\n--- Query expansion ---")
    print(expanded)
    print("\n--- Article 157 in active collection ---")
    if not target_ids:
        print("NOT FOUND: article_number=157 does not exist in the active collection metadata.")
    for chunk_id in target_ids:
        index = ids.index(chunk_id)
        print(f"ID: {chunk_id}")
        print(f"Dense rank: {dense_rank.get(chunk_id, 'outside dense candidate set')}")
        print(f"BM25 rank: {lexical_rank.get(chunk_id, 'no lexical match')}")
        print(f"RRF rank: {fused_rank.get(chunk_id, 'not fused')}")
        print(f"Text: {documents[index][:900]}")

    print("\n--- Top 10 hybrid results ---")
    for item in retrieve(query, state, top_k=10):
        print(
            f"Article {item['article_number']} | chunk {item['chunk_index']} "
            f"| score {item['fusion_score']:.6f}"
        )
        print(item["text"][:220].replace("\n", " "))


if __name__ == "__main__":
    main()
