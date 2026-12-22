"""Normalize extracted PDF text blocks while retaining their source metadata."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
INPUT_PATH = ROOT_DIR / "data" / "interim" / "pdf_blocks.json"
OUTPUT_PATH = ROOT_DIR / "data" / "interim" / "clean_blocks.json"


def clean_text(text: str) -> str:
    """Normalize whitespace without changing the words in the extracted text."""
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", " ", text)
    return text.strip()


def clean_blocks(blocks: list[dict]) -> list[dict]:
    """Remove empty blocks, normalize text, and merge the split code heading."""
    cleaned: list[dict] = []
    for block in blocks:
        text = clean_text(block.get("text", ""))
        if not text:
            continue
        cleaned.append(
            {
                "page": block["page"],
                "block": block["block"],
                "bbox": block["bbox"],
                "x_center": block["x_center"],
                "y_center": block["y_center"],
                "is_arabic": block["is_arabic"],
                "text": text,
            }
        )

    # Merge the split Civil Code marker: "نصوص القانون" + "المدنى".
    for index in range(len(cleaned) - 1):
        if (
            cleaned[index]["text"].endswith("نصوص القانون")
            and cleaned[index + 1]["text"].strip() == "المدنى"
        ):
            cleaned[index]["text"] += " المدني"
            cleaned[index + 1]["text"] = ""

    return [block for block in cleaned if block["text"]]


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        blocks = json.load(file)
    if not isinstance(blocks, list):
        raise TypeError("pdf_blocks.json must contain a list of block objects.")

    cleaned = clean_blocks(blocks)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(cleaned, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Input blocks:   {len(blocks)}")
    print(f"Cleaned blocks: {len(cleaned)}")
    print(f"Removed blocks: {len(blocks) - len(cleaned)}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
