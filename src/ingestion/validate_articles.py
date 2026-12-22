import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTICLES_PATH = PROJECT_ROOT / "data" / "interim" / "articles.json"
REPORT_PATH = PROJECT_ROOT / "data" / "interim" / "article_quality_report.json"

# These gaps were observed in the extracted corpus and associated notice text.
# Their legal status must be checked against the supplied source PDF; absence alone
# is not sufficient evidence to classify an article as repealed.
GAPS_REQUIRING_SOURCE_CONFIRMATION = [
    (54, 80),
    (389, 417),
]


def main():
    print("Loading detected articles...")

    with ARTICLES_PATH.open("r", encoding="utf-8") as file:
        articles = json.load(file)

    numbers = [
        article.get("article_number")
        for article in articles
    ]

    duplicates = {
        number: count
        for number, count in Counter(numbers).items()
        if count > 1
    }

    empty_articles = []
    short_articles = []
    suspicious_articles = []
    samples = []

    for article in articles:
        number = article.get("article_number")
        text = article.get("text", "").strip()

        if not text:
            empty_articles.append(number)
        elif len(text) < 40:
            short_articles.append({
                "article_number": number,
                "text_length": len(text),
                "text_preview": text[:200],
            })

        if (
            "القانون المدني المصري قانون" in text
            or "نصوص القانون المدني" in text
        ):
            suspicious_articles.append({
                "article_number": number,
                "page_start": article.get("page_start"),
                "text_preview": text[:250],
            })

        if number in {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 53, 81, 388, 418, 1149}:
            samples.append({
                "article_number": number,
                "page_start": article.get("page_start"),
                "page_end": article.get("page_end"),
                "block_count": article.get("block_count"),
                "text_length": len(text),
                "text_preview": text[:500],
            })

    present_numbers = {number for number in numbers if isinstance(number, int)}
    gaps_requiring_review = [
        number
        for start, end in GAPS_REQUIRING_SOURCE_CONFIRMATION
        for number in range(start, end + 1)
        if number not in present_numbers
    ]

    report = {
        "total_articles": len(articles),
        "unique_article_numbers": len(set(numbers)),
        "duplicate_numbers": duplicates,
        "empty_articles": empty_articles,
        "short_articles": short_articles,
        "suspicious_articles": suspicious_articles,
        "sample_articles": samples,
        "missing_numbers_in_ranges_requiring_source_confirmation": gaps_requiring_review,
        "gap_interpretation": (
            "Missing article numbers are not automatically classified as repealed. "
            "Verify the relevant notices and article text against the original PDF."
        ),
    }

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== ARTICLE QUALITY REPORT ==========")
    print("Total articles:", report["total_articles"])
    print("Unique numbers:", report["unique_article_numbers"])
    print("Duplicate numbers:", len(duplicates))
    print("Empty articles:", len(empty_articles))
    print("Short articles (< 40 characters):", len(short_articles))
    print("Suspicious articles:", len(suspicious_articles))
    print("Missing numbers in ranges requiring source confirmation:", len(gaps_requiring_review))

    print("\n========== ARTICLE SAMPLES ==========")
    for sample in samples:
        print(f"\nArticle {sample['article_number']}")
        print(
            f"Pages: {sample['page_start']}–{sample['page_end']} | "
            f"Blocks: {sample['block_count']} | "
            f"Characters: {sample['text_length']}"
        )
        print(sample["text_preview"])

    print("\nFull report saved to:")
    print(REPORT_PATH)


if __name__ == "__main__":
    main()