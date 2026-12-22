from pathlib import Path

import pymupdf

PDF_PATH = Path("data/raw/Egyptian Civil Code.pdf")


def inspect_page(page: pymupdf.Page) -> None:
    """Inspect word-level coordinates for a PDF page."""
    print(f"\n{'=' * 100}")
    print(f"PAGE {page.number + 1}")
    print(f"SIZE: width={page.rect.width:.2f}, height={page.rect.height:.2f}")
    print(f"{'=' * 100}")

    words = page.get_text("words")

    for index, word in enumerate(words):
        x0, y0, x1, y1, text, block_no, line_no, word_no = word

        if y0 > 250:
            continue

        text = text.strip()

        if not text:
            continue

        x_center = (x0 + x1) / 2

        print(
            f"\nWORD {index}"
            f"\n  bbox: ({x0:.2f}, {y0:.2f}, {x1:.2f}, {y1:.2f})"
            f"\n  x_center: {x_center:.2f}"
            f"\n  block: {block_no}"
            f"\n  line: {line_no}"
            f"\n  word: {word_no}"
            f"\n  text: {text}"
        )

def main() -> None:
    """Inspect the first page at word level."""
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    document = pymupdf.open(PDF_PATH)

    print(f"PDF: {PDF_PATH}")
    print(f"TOTAL PAGES: {len(document)}")

    inspect_page(document[0])

    document.close()


if __name__ == "__main__":
    main()