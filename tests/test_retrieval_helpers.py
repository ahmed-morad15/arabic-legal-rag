
from rag.retrieve import (
    LEXICAL_RRF_WEIGHT,
    RRF_K,
    build_retrieval_queries,
    expand_query,
    fuse_rankings,
    is_general_contract_rescission_query,
    normalize_arabic,
    tokenize,
)


def test_arabic_normalization_removes_diacritics_and_normalizes_letters():
    assert normalize_arabic("إِلَىٰ") == "الي"


def test_tokenize_handles_arabic_and_english():
    tokens = tokenize("فسخ العقد Contract termination")
    assert "فسخ" in tokens
    assert "contract" in tokens
    assert "termination" in tokens


def test_empty_query_tokens_are_empty():
    assert tokenize(" !!! ") == []


def test_tokenize_normalizes_arabic_indic_digits():
    assert tokenize("المادة ١٥٧") == ["الماده", "157"]


def test_expand_arabic_legal_query_adds_reciprocal_contract_terms():
    expanded = normalize_arabic(expand_query(
        "ما الذي يجوز للدائن فعله إذا لم ينفذ الطرف الآخر التزامه في عقد ملزم للجانبين؟"
    ))
    assert "المتعاقد الاخر" in expanded
    assert "لم يوف" in expanded
    assert "العقود الملزمه للجانبين" in expanded


def test_expand_english_query_adds_arabic_search_terms():
    expanded = normalize_arabic(expand_query(
        "What remedies may be available when a party fails to perform an obligation under a bilateral contract?"
    ))
    assert "العقود الملزمه للجانبين" in expanded
    assert "فسخ العقد" in expanded
    assert "التنفيذ" not in expanded or "تنفيذ العقد" in expanded


def test_weighted_rrf_prioritizes_strong_legal_lexical_match():
    dense_ranks = {"semantic_only": 1}
    lexical_ranks = {"article_157": 2}

    scores = fuse_rankings(dense_ranks, lexical_ranks)

    assert scores["article_157"] == LEXICAL_RRF_WEIGHT / (RRF_K + 2)
    assert scores["article_157"] > scores["semantic_only"]


def test_weighted_rrf_rewards_documents_found_by_both_retrievers():
    scores = fuse_rankings(
        {"shared": 3, "dense_only": 1},
        {"shared": 4, "lexical_only": 2},
    )

    assert scores["shared"] > scores["dense_only"]
    assert scores["shared"] > scores["lexical_only"]


def test_recall_at_k_uses_only_top_k_results():
    from evaluation.evaluate_retrieval import recall_at_k

    results = [
        {"article_number": "772"},
        {"article_number": "161"},
        {"article_number": "157"},
    ]
    assert recall_at_k({"157"}, results, 2) == 0.0
    assert recall_at_k({"157"}, results, 3) == 1.0


def test_reciprocal_rank_returns_inverse_rank_of_first_relevant_article():
    from evaluation.evaluate_retrieval import reciprocal_rank

    results = [
        {"article_number": "772"},
        {"article_number": "157"},
        {"article_number": "161"},
    ]
    assert reciprocal_rank({"157"}, results, 3) == 0.5
    assert reciprocal_rank({"157"}, results, 1) == 0.0


def test_recall_handles_multiple_relevant_articles_and_duplicate_chunks():
    from evaluation.evaluate_retrieval import recall_at_k

    results = [
        {"article_number": "157"},
        {"article_number": "157"},
        {"article_number": "161"},
    ]
    assert recall_at_k({"157", "161"}, results, 3) == 1.0


def test_comparative_question_is_split_into_focused_legal_searches():
    queries = build_retrieval_queries(
        "ما الفرق بين حق المتعاقد في فسخ العقد وحقه في الامتناع عن تنفيذ التزامه؟"
    )
    assert len(queries) == 3
    assert any("بعد اعذار المدين" in query for query in queries)
    assert any("الالتزامات المتقابلة مستحقة الوفاء" in query for query in queries)


def test_non_comparative_question_keeps_single_search_query():
    query = "ما شروط تنفيذ الالتزام؟"
    assert build_retrieval_queries(query) == [query]


def test_comparative_contract_remedy_query_is_detected():
    from rag.retrieve import is_comparative_contract_remedy_query

    assert is_comparative_contract_remedy_query(
        "ما الفرق بين حق المتعاقد في فسخ العقد وحقه في الامتناع عن تنفيذ التزامه؟"
    )
    assert not is_comparative_contract_remedy_query("ما شروط فسخ عقد العمل؟")


def test_general_contract_remedy_evidence_uses_operating_text_not_rank_or_similar_words():
    from rag.retrieve import find_general_contract_remedy_evidence

    documents = [
        "مادة ١٥٧ في العقود الملزمة للجانبين إذا لم يوف أحد المتعاقدين جاز للمتعاقد الآخر بعد إعذاره أن يطالب بتنفيذ العقد أو بفسخه.",
        "مادة ١٦١ في العقود الملزمة للجانبين إذا كانت الالتزامات المتقابلة مستحقة الوفاء جاز لكل متعاقد أن يمتنع عن تنفيذ التزامه.",
        "مادة ٧٤٦ إذا لم يقم المدين بالتزامه جاز للمستحق طلب فسخ العقد. الفصل الثالث عقد التأمين.",
        "مادة ٦٩٥ إذا فسخ عقد العمل بتعسف استحق العامل تعويضاً.",
    ]
    metadatas = [
        {"article_number": "157", "chunk_index": 0, "page_start": 18, "page_end": 18},
        {"article_number": "161", "chunk_index": 0, "page_start": 18, "page_end": 19},
        {"article_number": "746", "chunk_index": 0, "page_start": 105, "page_end": 105},
        {"article_number": "695", "chunk_index": 0, "page_start": 97, "page_end": 98},
    ]
    state = (None, None, documents, metadatas, [], [], {}, 0.0)
    evidence = find_general_contract_remedy_evidence(state)

    assert evidence["rescission"]["article_number"] == "157"
    assert evidence["withholding"]["article_number"] == "161"
    assert set(evidence) == {"rescission", "withholding"}


def test_retrieve_for_answer_pins_both_governing_articles_ahead_of_higher_ranked_special_contracts(monkeypatch):
    import rag.retrieve as retrieval

    documents = [
        "في العقود الملزمة للجانبين جاز بعد إعذار المدين أن يطالب بتنفيذ العقد أو بفسخه.",
        "في العقود الملزمة للجانبين جاز لكل متعاقد أن يمتنع عن تنفيذ التزامه.",
    ]
    metadatas = [
        {"article_number": "157", "chunk_index": 0, "page_start": 18, "page_end": 18},
        {"article_number": "161", "chunk_index": 0, "page_start": 18, "page_end": 19},
    ]
    state = (None, None, documents, metadatas, [], [], {}, 0.0)
    monkeypatch.setattr(
        retrieval,
        "retrieve",
        lambda *args, **kwargs: [
            {"article_number": "746", "text": "تأمين", "fusion_score": 0.9},
            {"article_number": "695", "text": "عمل", "fusion_score": 0.8},
        ],
    )

    results = retrieval.retrieve_for_answer(
        "ما الفرق بين فسخ العقد والامتناع عن تنفيذ الالتزام؟",
        state,
        top_k=2,
    )

    assert [item["article_number"] for item in results] == ["157", "161"]


def test_general_contract_nonperformance_question_is_detected():
    from rag.retrieve import is_general_contract_nonperformance_query

    assert is_general_contract_nonperformance_query(
        "ما الذي يجوز للدائن فعله إذا لم ينفذ الطرف الآخر التزامه في عقد ملزم للجانبين؟"
    )
    assert not is_general_contract_nonperformance_query("ما شروط فسخ عقد العمل؟")
    assert not is_general_contract_nonperformance_query(
        "ما الفرق بين فسخ العقد والامتناع عن تنفيذ الالتزام؟"
    )


def test_retrieve_for_answer_pins_general_remedy_articles(monkeypatch):
    import rag.retrieve as retrieval

    documents = [
        "في العقود الملزمة للجانبين بعد إعذار المدين أن يطالب بتنفيذ العقد أو بفسخه.",
        "في العقود الملزمة للجانبين إذا كانت الالتزامات المتقابلة مستحقة الوفاء جاز أن يمتنع عن تنفيذ التزامه.",
    ]
    metadatas = [
        {"article_number": "157", "chunk_index": 0, "page_start": 18, "page_end": 18},
        {"article_number": "161", "chunk_index": 0, "page_start": 18, "page_end": 19},
    ]
    state = (None, None, documents, metadatas, [], [], {}, 0.0)
    monkeypatch.setattr(
        retrieval,
        "retrieve",
        lambda *args, **kwargs: [
            {"article_number": "746", "text": "تأمين", "fusion_score": 0.9},
            {"article_number": "695", "text": "عمل", "fusion_score": 0.8},
        ],
    )

    results = retrieval.retrieve_for_answer(
        "ما الذي يجوز للدائن فعله إذا لم ينفذ الطرف الآخر التزامه في عقد ملزم للجانبين؟",
        state,
        top_k=2,
    )
    assert [item["article_number"] for item in results] == ["157", "161"]


def test_bilateral_contract_impossibility_question_is_detected():
    from rag.retrieve import is_bilateral_contract_impossibility_query

    assert is_bilateral_contract_impossibility_query(
        "ماذا يحدث إذا أصبح تنفيذ الالتزام مستحيلاً في عقد ملزم للجانبين؟"
    )
    assert not is_bilateral_contract_impossibility_query(
        "ما شروط فسخ عقد العمل؟"
    )


def test_general_contract_rescission_query_is_detected():
    assert is_general_contract_rescission_query(
        "ما شروط فسخ العقد وفقًا للقانون المدني المصري؟"
    )

    assert is_general_contract_rescission_query(
        "ما شروط الفسخ؟"
    )

    assert not is_general_contract_rescission_query(
        "ما شروط فسخ عقد العمل؟"
    )

    assert not is_general_contract_rescission_query(
        "ما الفرق بين فسخ العقد والامتناع عن التنفيذ؟"
    )
