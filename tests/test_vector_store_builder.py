import json

import pytest

from rag.build_vector_store import canonicalize_article_heading, load_articles, split_text


def test_split_text_handles_empty_and_short_text():
    assert split_text("   ") == []
    assert split_text("نص قانوني قصير") == ["نص قانوني قصير"]


def test_split_text_uses_valid_overlap_and_makes_progress():
    text = " ".join(f"word{i}" for i in range(100))
    chunks = split_text(text, chunk_size=80, overlap=15)
    assert len(chunks) > 1
    assert all(0 < len(chunk) <= 80 for chunk in chunks)
    assert chunks[0] != chunks[1]


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (10, 10), (10, 11), (10, -1)],
)
def test_split_text_rejects_invalid_chunk_settings(chunk_size, overlap):
    with pytest.raises(ValueError):
        split_text("some text", chunk_size=chunk_size, overlap=overlap)


def test_load_articles_validates_duplicate_numbers(tmp_path):
    source = tmp_path / "articles.json"
    source.write_text(
        json.dumps([
            {"article_number": 1, "text": "نص المادة الأولى"},
            {"article_number": 1, "text": "نص مكرر"},
        ], ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate article number"):
        load_articles(source)


def test_load_articles_validates_empty_text(tmp_path):
    source = tmp_path / "articles.json"
    source.write_text(
        json.dumps([{"article_number": 1, "text": "  "}], ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="empty text"):
        load_articles(source)


def test_load_articles_accepts_current_extracted_corpus():
    articles = load_articles()
    assert len(articles) == 1093
    assert len({str(item["article_number"]) for item in articles}) == len(articles)


def test_canonicalize_article_heading_handles_reversed_parenthesized_header():
    text = "مادة ) (٣٥\nنص المادة"
    assert canonicalize_article_heading(text, "53") == "مادة ٥٣\nنص المادة"


def test_canonicalize_article_heading_preserves_body_on_header_line():
    text = "مادة ٩٤١١ للشركاء الذين اقتسموا عقاراً"
    assert canonicalize_article_heading(text, "1149") == "مادة ١١٤٩ للشركاء الذين اقتسموا عقاراً"


def test_canonicalize_article_heading_does_not_change_unrecognized_first_line():
    text = "هذا نص قانوني\nمادة ٧٥١"
    assert canonicalize_article_heading(text, "157") == text


def test_ingestion_cleaner_preserves_arabic_after_english_fragment():
    from ingestion.detect_articles import clean_article_text

    cleaned = clean_article_text("نص عربي Article 89 English translation\nنص عربي لاحق")
    assert "نص عربي" in cleaned
    assert "نص عربي لاحق" in cleaned
    assert "Article 89" not in cleaned
    assert "English translation" not in cleaned


def test_ingestion_cleaner_preserves_arabic_repeal_notice():
    from ingestion.detect_articles import clean_article_text

    notice = "المواد من ٣٨٩ إلى ٤١٧ ملغاة"
    assert notice in clean_article_text(notice)
