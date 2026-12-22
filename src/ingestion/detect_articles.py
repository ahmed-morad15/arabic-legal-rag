import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

# Project layout:
# C:\arabic-legal-rag\src\ingestion\detect_articles.py
# The project root is therefore two levels above this file.
ROOT_DIR = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT_DIR / "data" / "interim" / "clean_blocks.json"
OUTPUT_FILE = ROOT_DIR / "data" / "interim" / "articles.json"
REPORT_FILE = ROOT_DIR / "data" / "interim" / "article_report.json"


# ---------------------------------------------------------------------------
# Article marker detection
# ---------------------------------------------------------------------------

# Supports markers such as: مادة ١, ( مادة ١, مادة (١, ( مادة (١
ARABIC_ARTICLE_PATTERN = re.compile(
    r"(?<![\u0600-\u06FF])"
    r"مادة"
    r"(?:\s*[()])*"
    r"\s*"
    r"([٠-٩0-9]{1,4})"
    r"(?![٠-٩0-9])"
    r"(?:\s*[()])*"
)

# Kept for reference / debugging if English article markers need to be inspected.

REFERENCE_PREFIXES = ("المادة", "المادتين", "المواد")


# ---------------------------------------------------------------------------
# Article number normalization
# ---------------------------------------------------------------------------

def normalize_article_number(raw_number: str) -> int | None:
    """Convert digits to ASCII and reverse them for this PDF's extraction order."""
    try:
        normalized = "".join(str(unicodedata.digit(char)) for char in raw_number)
        # In this PDF, multi-digit article numbers are extracted in reverse order.
        return int(normalized[::-1])
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# File loading and document section detection
# ---------------------------------------------------------------------------

def load_blocks() -> list[dict[str, Any]]:
    """Load cleaned PDF blocks."""
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}\n"
            "Run the PDF extraction and cleaning scripts first."
        )
    with INPUT_FILE.open("r", encoding="utf-8") as file:
        blocks = json.load(file)
    if not isinstance(blocks, list):
        raise TypeError("clean_blocks.json must contain a JSON list of blocks.")
    return blocks


def find_code_start(blocks: list[dict[str, Any]]) -> int:
    """Find the start of the Civil Code itself, after the enactment law."""
    markers = ("نصوص القانون المدني", "نصوص القانون المد")
    for index, block in enumerate(blocks):
        text = block.get("text", "").strip()
        if any(marker in text for marker in markers):
            return index
    raise ValueError("Could not find the beginning of the Egyptian Civil Code.")


def find_enactment_range(
    blocks: list[dict[str, Any]], code_start: int
) -> tuple[int, int] | None:
    """Return the block range for the issuance law, excluding it from article text."""
    markers = ("القانون المدني المصري قانون",)
    for index in range(code_start):
        text = blocks[index].get("text", "").strip()
        if any(marker in text for marker in markers):
            return index, code_start
    return None


def is_in_enactment_range(
    source_index: int, enactment_range: tuple[int, int] | None
) -> bool:
    """Whether a source block belongs to the issuance-law section."""
    if enactment_range is None:
        return False
    start, end = enactment_range
    return start <= source_index < end


# ---------------------------------------------------------------------------
# Reference detection
# ---------------------------------------------------------------------------

def is_reference_marker(text: str, match: re.Match[str]) -> bool:
    """Reject occurrences that are references (e.g. المادة ٣٩٩), not article starts."""
    prefix = text[max(0, match.start() - 30) : match.start()]
    prefix = re.sub(r"\s+", " ", prefix).strip()
    return any(prefix.endswith(value) for value in REFERENCE_PREFIXES)


def is_article_start(text: str, match: re.Match[str]) -> bool:
    return not is_reference_marker(text, match)


# ---------------------------------------------------------------------------
# Marker detection
# ---------------------------------------------------------------------------

def detect_article_starts(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect Arabic Civil Code article markers, excluding issuance-law articles."""
    code_start = find_code_start(blocks)
    enactment_range = find_enactment_range(blocks, code_start)
    candidates: list[dict[str, Any]] = []

    for index, block in enumerate(blocks):
        if is_in_enactment_range(index, enactment_range):
            continue

        text = block.get("text", "")
        if not text:
            continue

        for match in ARABIC_ARTICLE_PATTERN.finditer(text):
            if not is_article_start(text, match):
                continue

            raw_number = match.group(1)
            article_number = normalize_article_number(raw_number)
            if article_number is None:
                continue

            candidates.append(
                {
                    "article_number": article_number,
                    "raw_number": raw_number,
                    "page": block.get("page"),
                    "block": block.get("block"),
                    "source_index": index,
                    "marker_position": match.start(),
                    "marker_end": match.end(),
                    "source_text": text,
                }
            )

    # Preserve source order. The document is expected to be in legal article order.
    candidates.sort(key=lambda item: (item["source_index"], item["marker_position"]))
    return candidates


# ---------------------------------------------------------------------------
# Article text cleaning
# ---------------------------------------------------------------------------

def clean_article_text(text: str) -> str:
    """Normalize extraction whitespace while preserving Arabic legal text.

    English-only lines are excluded because article segmentation is anchored on
    Arabic article markers. If an English ``Article N`` translation starts on a
    mixed Arabic/English line, only that English suffix is removed when it has
    no Arabic text; subsequent Arabic lines are retained. Repeal notices and
    Arabic headings are preserved rather than silently discarded.
    """
    if not text:
        return ""

    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line or "صدر بقصر القبة" in line:
            # This is enactment metadata that can be interleaved into Article 6
            # by PDF extraction, not a clause of the Civil Code.
            continue

        # Strip Latin-script fragments from mixed lines, but retain Arabic text
        # that appears before or after them. This avoids leaking the next English
        # translation into the preceding Arabic article while preserving Arabic
        # clauses that follow an interleaved English fragment.
        line = re.sub(r"[A-Za-z][A-Za-z0-9\s.,:;()'’/\-]*", " ", line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line:
            continue

        has_arabic = re.search(r"[\u0600-\u06FF]", line) is not None
        if not has_arabic:
            continue
        cleaned_lines.append(line)

    cleaned = "\n".join(cleaned_lines)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_arabic_text(block: dict[str, Any]) -> str:
    """Return cleaned text only for blocks classified as Arabic."""
    text = block.get("text", "").strip()
    if not text or not block.get("is_arabic", False):
        return ""
    return clean_article_text(text)


# ---------------------------------------------------------------------------
# Article segmentation
# ---------------------------------------------------------------------------

def build_article_segments(
    blocks: list[dict[str, Any]], candidates: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Build article records using the next detected marker as the end boundary."""
    if not candidates:
        return []

    code_start = find_code_start(blocks)
    enactment_range = find_enactment_range(blocks, code_start)
    articles: list[dict[str, Any]] = []

    for candidate_index, candidate in enumerate(candidates):
        start_source_index = candidate["source_index"]
        start_position = candidate["marker_position"]

        if candidate_index + 1 < len(candidates):
            next_candidate = candidates[candidate_index + 1]
            end_source_index = next_candidate["source_index"]
            end_position = next_candidate["marker_position"]
        else:
            end_source_index = len(blocks) - 1
            end_position = None

        text_parts: list[str] = []
        source_blocks: list[dict[str, Any]] = []

        # Include each block between this article marker and the next marker,
        # carefully slicing the first and last blocks and skipping issuance-law blocks.
        for block_index in range(start_source_index, end_source_index + 1):
            if is_in_enactment_range(block_index, enactment_range):
                continue

            block = blocks[block_index]
            full_text = block.get("text", "")
            if not full_text:
                continue

            if block_index == start_source_index:
                part_start = start_position
            else:
                part_start = 0

            if block_index == end_source_index and end_position is not None:
                part_end = end_position
            else:
                part_end = len(full_text)

            part = full_text[part_start:part_end].strip()
            if not part:
                continue

            if block.get("is_arabic", False):
                part = clean_article_text(part)
                if part:
                    text_parts.append(part)

            source_blocks.append(
                {"page": block.get("page"), "block": block.get("block")}
            )

        # De-duplicate adjacent repeated lines without changing the article's wording.
        text = "\n".join(text_parts).strip()
        text = re.sub(r"\n{3,}", "\n\n", text)

        if source_blocks:
            page_start = source_blocks[0]["page"]
            page_end = source_blocks[-1]["page"]
        else:
            page_start = candidate.get("page")
            page_end = candidate.get("page")

        articles.append(
            {
                "article_number": candidate["article_number"],
                "raw_number": candidate["raw_number"],
                "page_start": page_start,
                "page_end": page_end,
                "source_blocks": source_blocks,
                "block_count": len(source_blocks),
                "marker_position": candidate["marker_position"],
                "text": text,
            }
        )

    return articles


# ---------------------------------------------------------------------------
# Validation report
# ---------------------------------------------------------------------------

def find_missing_numbers(numbers: list[int]) -> list[int]:
    """Find missing numbers between the lowest and highest detected article."""
    if not numbers:
        return []
    detected = set(numbers)
    return [number for number in range(min(numbers), max(numbers) + 1) if number not in detected]


def build_report(
    blocks: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    articles: list[dict[str, Any]],
) -> dict[str, Any]:
    numbers = [article["article_number"] for article in articles]
    counts = Counter(numbers)
    duplicates = {str(number): count for number, count in counts.items() if count > 1}
    invalid_numbers = [number for number in numbers if number <= 0 or number > 2000]

    return {
        "total_input_blocks": len(blocks),
        "total_candidates": len(candidates),
        "total_articles": len(articles),
        "unique_article_numbers": len(counts),
        "duplicate_numbers": duplicates,
        "invalid_numbers": invalid_numbers,
        "missing_article_numbers": find_missing_numbers(numbers),
        "first_article_number": min(numbers) if numbers else None,
        "last_article_number": max(numbers) if numbers else None,
        "first_30_numbers": numbers[:30],
        "last_30_numbers": numbers[-30:],
    }


def save_json(data: Any, output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading cleaned blocks...")
    blocks = load_blocks()
    print(f"Total input blocks: {len(blocks)}")

    print("\nDetecting article markers...")
    candidates = detect_article_starts(blocks)
    print(f"Detected article candidates: {len(candidates)}")

    print("\nSegmenting articles...")
    articles = build_article_segments(blocks, candidates)
    print(f"Segmented articles: {len(articles)}")

    report = build_report(blocks, candidates, articles)
    save_json(articles, OUTPUT_FILE)
    save_json(report, REPORT_FILE)

    print("\n========== ARTICLE DETECTION REPORT ==========")
    print(f"Total input blocks: {report['total_input_blocks']}")
    print(f"Total candidates: {report['total_candidates']}")
    print(f"Total articles: {report['total_articles']}")
    print(f"Unique article numbers: {report['unique_article_numbers']}")
    print(f"Duplicate numbers: {report['duplicate_numbers']}")
    print(f"Invalid numbers: {report['invalid_numbers']}")
    print(f"Missing article numbers: {report['missing_article_numbers']}")
    print(f"First article number: {report['first_article_number']}")
    print(f"Last article number: {report['last_article_number']}")
    print(f"First 30 article numbers: {report['first_30_numbers']}")
    print(f"Last 30 article numbers: {report['last_30_numbers']}")
    print("\nOutput files:")
    print(OUTPUT_FILE)
    print(REPORT_FILE)


if __name__ == "__main__":
    main()
