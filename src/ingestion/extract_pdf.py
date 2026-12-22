from __future__ import annotations

import re
from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PDF_PATH = PROJECT_ROOT / "data" / "raw" / "Egyptian Civil Code.pdf"
OUTPUT_PATH = PROJECT_ROOT / "data" / "interim" / "pdf_blocks.json"


ARABIC_DIGITS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩",
    "0123456789",
)


def normalize_digits(text: str) -> str:
    """Convert Arabic-Indic digits to Western digits."""
    return text.translate(ARABIC_DIGITS)


def normalize_whitespace(text: str) -> str:
    """Normalize repeated whitespace while preserving Arabic text."""
    return re.sub(r"\s+", " ", text).strip()


def is_arabic_text(text: str) -> bool:
    """Return True when the text contains Arabic characters."""
    return bool(re.search(r"[\u0600-\u06FF]", text))


def extract_blocks(pdf_path: Path) -> list[dict]:
    """Extract positional text blocks from every PDF page."""
    document = pymupdf.open(pdf_path)

    records: list[dict] = []

    try:
        for page_number, page in enumerate(document, start=1):
            blocks = page.get_text("blocks")

            for block_number, block in enumerate(blocks):
                x0, y0, x1, y1, text, *_ = block

                text = normalize_whitespace(text)

                if not text:
                    continue

                records.append(
                    {
                        "page": page_number,
                        "block": block_number,
                        "bbox": [
                            round(x0, 2),
                            round(y0, 2),
                            round(x1, 2),
                            round(y1, 2),
                        ],
                        "x_center": round((x0 + x1) / 2, 2),
                        "y_center": round((y0 + y1) / 2, 2),
                        "is_arabic": is_arabic_text(text),
                        "text": text,
                    }
                )
    finally:
        document.close()

    return records


def main() -> None:
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    records = extract_blocks(PDF_PATH)

    import json

    OUTPUT_PATH.write_text(
        json.dumps(
            records,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"PDF: {PDF_PATH}")
    print(f"Blocks extracted: {len(records)}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()