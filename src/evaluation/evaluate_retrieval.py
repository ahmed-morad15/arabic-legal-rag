"""Evaluate retrieval against a small, human-reviewable Arabic legal benchmark.

Expected article labels are provisional until a legal-domain reviewer validates
all question/label pairs against the authoritative source text.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag.retrieve import load_retriever, retrieve

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "configs" / "evaluation_questions.json"


def article_numbers(results: list[dict[str, Any]]) -> list[str]:
    """Return unique article numbers in ranked order."""
    return list(dict.fromkeys(str(item.get("article_number")) for item in results))


def recall_at_k(expected: set[str], retrieved: list[dict[str, Any]], k: int) -> float:
    if not expected:
        return 1.0
    found = set(article_numbers(retrieved[:k]))
    return len(expected & found) / len(expected)


def reciprocal_rank(expected: set[str], retrieved: list[dict[str, Any]], k: int) -> float:
    """Return reciprocal rank of the first relevant article within k."""
    if not expected:
        return 1.0
    for rank, number in enumerate(article_numbers(retrieved[:k]), start=1):
        if number in expected:
            return 1.0 / rank
    return 0.0


def evaluate_case(case: dict[str, Any], state: Any, ks: tuple[int, ...] = (5, 10)) -> dict[str, Any]:
    results = retrieve(case["question"], state, top_k=max(ks))
    expected = {str(number) for number in case["expected_article_numbers"]}
    row: dict[str, Any] = {
        "id": case["id"],
        "expected": sorted(expected),
        "retrieved": article_numbers(results),
    }
    for k in ks:
        row[f"recall@{k}"] = recall_at_k(expected, results, k)
    row[f"mrr@{max(ks)}"] = reciprocal_rank(expected, results, max(ks))
    row["rank"] = next(
        (rank for rank, number in enumerate(row["retrieved"], start=1) if number in expected),
        None,
    )
    return row


def main() -> None:
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    state = load_retriever()
    rows: list[dict[str, Any]] = []
    skipped = 0

    for case in cases:
        if case.get("language") != "ar":
            print(f"{case['id']}: SKIPPED (the indexed corpus is Arabic-only).")
            skipped += 1
            continue
        row = evaluate_case(case, state)
        rows.append(row)
        rank_text = str(row["rank"]) if row["rank"] is not None else "not in top 10"
        print(
            f"{row['id']}: rank={rank_text}; "
            f"R@5={row['recall@5']:.2f}; R@10={row['recall@10']:.2f}; "
            f"retrieved={row['retrieved']}"
        )

    print("\n========== AGGREGATE RETRIEVAL METRICS ==========")
    if not rows:
        print("No Arabic evaluation cases were run.")
        return
    for metric in ("recall@5", "recall@10", "mrr@10"):
        mean = sum(row[metric] for row in rows) / len(rows)
        print(f"Mean {metric}: {mean:.3f}")
    print(f"Evaluated Arabic questions: {len(rows)}")
    print(f"Skipped questions: {skipped}")
    print("NOTE: benchmark labels are provisional and require legal review against the source PDF.")


if __name__ == "__main__":
    main()
