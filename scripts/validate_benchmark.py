"""Check benchmark article labels against English headings in the source PDF."""
from __future__ import annotations

import json
import re
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "configs" / "evaluation_questions.json"
SOURCE_PDF = ROOT / "data" / "raw" / "Egyptian Civil Code.pdf"


def main() -> int:
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if not SOURCE_PDF.exists():
        raise FileNotFoundError(f"Source PDF not found: {SOURCE_PDF}")

    errors: list[str] = []
    with fitz.open(SOURCE_PDF) as document:
        for case in cases:
            page_number = case.get("source_pdf_page")
            expected = case.get("expected_article_numbers", [])
            if not isinstance(page_number, int) or not 1 <= page_number <= len(document):
                errors.append(f"{case.get('id')}: invalid source_pdf_page={page_number!r}")
                continue
            page_text = document[page_number - 1].get_text()
            for article_number in expected:
                pattern = rf"\bArticle\s+{re.escape(str(article_number))}\b"
                if not re.search(pattern, page_text, flags=re.IGNORECASE):
                    errors.append(
                        f"{case.get('id')}: Article {article_number} heading "
                        f"not found on PDF page {page_number}"
                    )
                else:
                    print(f"OK: {case.get('id')} -> Article {article_number}, PDF page {page_number}")

    if errors:
        print("\nBenchmark validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1

    print(f"\nValidated {len(cases)} benchmark cases against the source PDF headings.")
    print("This checks article headings only; it does not establish legal relevance or answer quality.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
