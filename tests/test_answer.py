
from rag.answer import (
    build_context,
    build_general_contract_rescission_answer,
    validate_citations,
)


def test_build_context_includes_article_and_page():
    context = build_context([
        {"article_number": 157, "text": "نص تجريبي", "page_start": 18, "page_end": 18}
    ])
    assert "المادة رقم 157" in context
    assert "صفحة PDF: 18" in context
    assert "نص تجريبي" in context


def test_validate_citations_accepts_only_retrieved_article():
    results = [{"article_number": 157, "text": "نص المادة"}]
    answer = "وفقاً للنص [المادة رقم 157]"
    assert validate_citations(answer, results) == answer


def test_validate_citations_rejects_unknown_article():
    results = [{"article_number": 157, "text": "نص المادة"}]
    answer = validate_citations("الحكم وفق [المادة رقم 999]", results)
    assert "غير موجودة ضمن المصادر المسترجعة" in answer


def test_validate_citations_rejects_empty_answer():
    assert validate_citations("", []) == "تعذر إنشاء إجابة."


def test_validate_citations_accepts_arabic_indic_digits():
    results = [{"article_number": 157, "text": "نص المادة"}]
    assert "غير موجودة" not in validate_citations("[المادة رقم ١٥٧]", results)


def test_validate_citations_accepts_english_article_format():
    results = [{"article_number": 157, "text": "Article text"}]
    assert validate_citations("Under [Article 157], ...", results) == "Under [Article 157], ..."


def test_validate_citations_rejects_unknown_english_article():
    results = [{"article_number": 157, "text": "Article text"}]
    answer = validate_citations("Under [Article 999], ...", results)
    assert "غير موجودة ضمن المصادر المسترجعة" in answer


def test_validate_citations_replaces_mixed_answer_and_abstention_with_abstention():
    fallback = "المصادر المسترجعة لا تكفي لتقديم إجابة موثوقة عن هذا السؤال."
    answer = f"وفقاً للمادة [المادة رقم 157] يجوز طلب الفسخ. {fallback}"
    assert validate_citations(answer, [{"article_number": 157, "text": "نص المادة"}]) == fallback


def test_build_contract_remedy_comparison_answer_uses_both_general_provisions():
    from rag.answer import build_contract_remedy_comparison_answer

    answer = build_contract_remedy_comparison_answer([
        {
            "article_number": "157",
            "text": "في العقود الملزمة للجانبين جاز للمتعاقد بعد إعذار المدين أن يطالب بتنفيذ العقد أو بفسخه.",
        },
        {
            "article_number": "161",
            "text": "في العقود الملزمة للجانبين جاز لكل متعاقد أن يمتنع عن تنفيذ التزامه.",
        },
        {
            "article_number": "746",
            "text": "إذا لم يقم المدين بالتزامه جاز طلب فسخ العقد. الفصل الثالث عقد التأمين.",
        },
    ])

    assert answer is not None
    assert "[المادة رقم 157]" in answer
    assert "[المادة رقم 161]" in answer
    assert "[المادة رقم 746]" not in answer


def test_build_contract_remedy_comparison_answer_abstains_without_both_evidence():
    from rag.answer import build_contract_remedy_comparison_answer

    answer = build_contract_remedy_comparison_answer([
        {
            "article_number": "161",
            "text": "في العقود الملزمة للجانبين جاز لكل متعاقد أن يمتنع عن تنفيذ التزامه.",
        }
    ])
    assert answer is None


def test_generate_comparison_answer_does_not_require_groq_api_key(monkeypatch):
    import rag.answer as answer_module

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(
        answer_module,
        "retrieve_for_answer",
        lambda *args, **kwargs: [
            {
                "article_number": "157",
                "text": "في العقود الملزمة للجانبين جاز للمتعاقد بعد إعذار المدين أن يطالب بتنفيذ العقد أو بفسخه.",
            },
            {
                "article_number": "161",
                "text": "في العقود الملزمة للجانبين جاز لكل متعاقد أن يمتنع عن تنفيذ التزامه.",
            },
        ],
    )

    result = answer_module.generate_answer(
        "ما الفرق بين فسخ العقد والامتناع عن تنفيذ الالتزام؟",
        state=(None, None, [], [], [], [], {}, 0.0),
    )
    assert "[المادة رقم 157]" in result
    assert "[المادة رقم 161]" in result


def test_general_contract_remedy_answer_uses_only_supported_general_provisions():
    from rag.answer import build_general_contract_remedy_answer

    results = [
        {
            "article_number": "157",
            "text": "في العقود الملزمة للجانبين إذا لم يوف أحد المتعاقدين بالتزامه جاز للمتعاقد الآخر بعد إعذاره المدين أن يطالب بتنفيذ العقد أو بفسخه مع التعويض في الحالتين إن كان له مقتض. ويجوز للقاضي أن يمنح المدين أجلاً كما يجوز له رفض الفسخ إذا كان ما لم يوف به قليل الأهمية.",
        },
        {
            "article_number": "161",
            "text": "في العقود الملزمة للجانبين إذا كانت الالتزامات المتقابلة مستحقة الوفاء جاز لكل من المتعاقدين أن يمتنع عن تنفيذ التزامه إذا لم يقم المتعاقد الآخر بتنفيذ ما التزم به.",
        },
        {
            "article_number": "159",
            "text": "في العقود الملزمة للجانبين إذا انقضى التزام بسبب استحالة تنفيذه انقضت معه الالتزامات المقابلة له وينفسخ العقد من تلقاء نفسه.",
        },
        {
            "article_number": "209",
            "text": "في الالتزام بعمل إذا لم يقم المدين بتنفيذ التزامه جاز للدائن أن يطلب ترخيصاً من القضاء في تنفيذ الالتزام على نفقة المدين.",
        },
        {
            "article_number": "746",
            "text": "إذا لم يقم المدين بالتزامه جاز للمستحق طلب فسخ العقد. الفصل الثالث عقد التأمين.",
        },
    ]

    answer = build_general_contract_remedy_answer(
        results,
        "ما الذي يجوز للدائن فعله إذا لم ينفذ الطرف الآخر التزامه في عقد ملزم للجانبين؟",
    )

    assert answer is not None
    assert "[المادة رقم 157]" in answer
    assert "[المادة رقم 161]" in answer
    assert "[المادة رقم 159]" not in answer
    assert "[المادة رقم 209]" not in answer
    assert "[المادة رقم 746]" not in answer
    assert "بعد إعذار المدين" in answer
    assert "مستحقة الوفاء" in answer


def test_general_contract_remedy_answer_adds_impossibility_only_when_asked():
    from rag.answer import build_general_contract_remedy_answer

    results = [
        {
            "article_number": "157",
            "text": "في العقود الملزمة للجانبين بعد إعذاره المدين أن يطالب بتنفيذ العقد أو بفسخه.",
        },
        {
            "article_number": "161",
            "text": "في العقود الملزمة للجانبين إذا كانت الالتزامات المتقابلة مستحقة الوفاء جاز أن يمتنع عن تنفيذ التزامه.",
        },
        {
            "article_number": "159",
            "text": "في العقود الملزمة للجانبين إذا انقضى التزام بسبب استحالة تنفيذه انقضت معه الالتزامات المقابلة له وينفسخ العقد من تلقاء نفسه.",
        },
    ]

    answer = build_general_contract_remedy_answer(
        results,
        "ما أثر استحالة تنفيذ الالتزام في العقد الملزم للجانبين؟",
    )
    assert answer is not None
    assert "[المادة رقم 159]" in answer
    assert "من تلقاء نفسه" in answer


def test_general_contract_remedy_answer_abstains_if_a_governing_provision_is_missing():
    from rag.answer import build_general_contract_remedy_answer

    answer = build_general_contract_remedy_answer(
        [{
            "article_number": "157",
            "text": "في العقود الملزمة للجانبين بعد إعذار المدين أن يطالب بتنفيذ العقد أو بفسخه.",
        }],
        "ما الذي يجوز للدائن فعله إذا لم ينفذ الطرف الآخر التزامه في عقد ملزم للجانبين؟",
    )
    assert answer is None


def test_generate_general_contract_remedy_answer_does_not_require_groq_api_key(monkeypatch):
    import rag.answer as answer_module

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(
        answer_module,
        "retrieve_for_answer",
        lambda *args, **kwargs: [
            {
                "article_number": "157",
                "text": "في العقود الملزمة للجانبين إذا لم يوف أحد المتعاقدين بالتزامه جاز للمتعاقد الآخر بعد إعذاره المدين أن يطالب بتنفيذ العقد أو بفسخه.",
            },
            {
                "article_number": "161",
                "text": "في العقود الملزمة للجانبين إذا كانت الالتزامات المتقابلة مستحقة الوفاء جاز لكل من المتعاقدين أن يمتنع عن تنفيذ التزامه.",
            },
        ],
    )

    result = answer_module.generate_answer(
        "ما الذي يجوز للدائن فعله إذا لم ينفذ الطرف الآخر التزامه في عقد ملزم للجانبين؟",
        state=(None, None, [], [], [], [], {}, 0.0),
    )
    assert "[المادة رقم 157]" in result
    assert "[المادة رقم 161]" in result
    assert "[المادة رقم 209]" not in result


def _state_with_articles(articles):
    documents = [item["text"] for item in articles]
    metadatas = [
        {
            "article_number": item["article_number"],
            "chunk_index": index,
            "page_start": 18,
            "page_end": 19,
        }
        for index, item in enumerate(articles)
    ]
    return (None, None, documents, metadatas, [], [], {}, 0.0)


def test_bilateral_impossibility_answer_uses_article_159_without_ocr_quote():
    from rag.answer import build_bilateral_impossibility_answer

    state = _state_with_articles([
        {
            "article_number": "159",
            "text": (
                "في العقود الملزمة للجانبين إذا النقض التزام بسبب استحالة تنفيذه "
                "انقضت معه الالتزامات المقابلة له وينفسخ العقد من تلقاء نفسه."
            ),
        }
    ])
    grounded = build_bilateral_impossibility_answer(state)
    assert grounded is not None
    answer, evidence = grounded
    assert "[المادة رقم 159]" in answer
    assert "المادة 220" in answer
    assert "إذا النقض التزام" not in answer
    assert [item["article_number"] for item in evidence] == ["159"]


def test_bilateral_impossibility_answer_abstains_when_article_text_is_incomplete():
    from rag.answer import build_bilateral_impossibility_answer

    state = _state_with_articles([
        {
            "article_number": "159",
            "text": "في العقود الملزمة للجانبين إذا استحال التنفيذ.",
        }
    ])
    assert build_bilateral_impossibility_answer(state) is None


def test_tort_liability_answer_uses_articles_163_to_165_only():
    from rag.answer import build_tort_liability_answer

    state = _state_with_articles([
        {
            "article_number": "163",
            "text": "كل خطأ سبب ضررا للغير يلزم من ارتكبه بالتعويض.",
        },
        {
            "article_number": "164",
            "text": (
                "يكون الشخص مسئولا عن أعماله غير المشروعة متى صدرت منه وهو مميز. "
                "إذا وقع الضرر من شخص غير مميز ولم يكن هناك من هو مسئول عنه "
                "جاز للقاضي أن يلزم من وقع منه الضرر بتعويض عادل."
            ),
        },
        {
            "article_number": "165",
            "text": (
                "إذا أثبت الشخص أن الضرر نشأ عن سبب أجنبي لا يد له فيه كحادث مفاجئ "
                "أو قوة قاهرة أو خطأ من المضرور أو خطأ من الغير كان غير ملزم بتعويض هذا الضرر "
                "ما لم يوجد نص أو اتفاق على غير ذلك."
            ),
        },
        {
            "article_number": "990",
            "text": "أحكام انتفاع خاصة لا تتعلق بالقاعدة العامة للفعل الضار.",
        },
    ])
    grounded = build_tort_liability_answer(state)
    assert grounded is not None
    answer, evidence = grounded
    assert "[المادة رقم 163]" in answer
    assert "[المادة رقم 164]" in answer
    assert "[المادة رقم 165]" in answer
    assert "[المادة رقم 990]" not in answer
    assert len(evidence) == 3


def test_tort_liability_answer_abstains_if_any_core_article_is_missing():
    from rag.answer import build_tort_liability_answer

    state = _state_with_articles([
        {"article_number": "163", "text": "كل خطأ سبب ضررا للغير يلزم من ارتكبه بالتعويض."},
        {"article_number": "164", "text": "يكون الشخص مسئولا عن أعماله غير المشروعة متى صدرت منه وهو مميز."},
    ])
    assert build_tort_liability_answer(state) is None


def test_generate_tort_answer_uses_deterministic_articles_without_groq(monkeypatch):
    import rag.answer as answer_module

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    state = _state_with_articles([
        {"article_number": "163", "text": "كل خطأ سبب ضررا للغير يلزم من ارتكبه بالتعويض."},
        {"article_number": "164", "text": "يكون الشخص مسئولا عن أعماله غير المشروعة متى صدرت منه وهو مميز."},
        {"article_number": "165", "text": "إذا أثبت الشخص أن الضرر نشأ عن سبب أجنبي لا يد له فيه كان غير ملزم بتعويض هذا الضرر ما لم يوجد نص أو اتفاق على غير ذلك."},
    ])
    monkeypatch.setattr(answer_module, "retrieve_for_answer", lambda *args, **kwargs: [])
    result = answer_module.generate_answer("ما شروط مسؤولية الشخص عن الفعل الضار؟", state=state)
    assert "[المادة رقم 163]" in result
    assert "[المادة رقم 164]" in result
    assert "[المادة رقم 165]" in result


def test_generate_impossibility_answer_uses_article_159_without_groq(monkeypatch):
    import rag.answer as answer_module

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    state = _state_with_articles([
        {
            "article_number": "159",
            "text": (
                "في العقود الملزمة للجانبين إذا انقضى التزام بسبب استحالة تنفيذه "
                "انقضت معه الالتزامات المقابلة له وينفسخ العقد من تلقاء نفسه."
            ),
        }
    ])
    monkeypatch.setattr(answer_module, "retrieve_for_answer", lambda *args, **kwargs: [])
    result = answer_module.generate_answer(
        "ماذا يحدث إذا أصبح تنفيذ الالتزام مستحيلاً في عقد ملزم للجانبين؟",
        state=state,
    )
    assert "[المادة رقم 159]" in result
    assert "[المادة رقم 220]" not in result


def test_general_contract_rescission_answer_uses_article_157_only():
    results = [
        {
            "article_number": "157",
            "text": (
                "في العقود الملزمة للجانبين إذا لم يوف أحد "
                "المتعاقدين بالتزامه جاز للمتعاقد الآخر بعد "
                "إعذار المدين أن يطالب بتنفيذ العقد أو بفسخه "
                "مع التعويض في الحالتين إذا كان له مقتض. "
                "ويجوز للقاضي أن يمنح المدين أجلا إذا اقتضت "
                "الظروف ذلك كما يجوز له أن يرفض الفسخ إذا كان "
                "ما لم يوف به المدين قليل الأهمية بالنسبة "
                "إلى الالتزام في جملته."
            ),
        },
        {
            "article_number": "746",
            "text": "نص خاص بعقد التأمين.",
        },
    ]

    answer = build_general_contract_rescission_answer(results)

    assert answer is not None
    assert "[المادة رقم 157]" in answer
    assert "إعذار المدين" in answer
    assert "يمنح المدين أجلاً" in answer
    assert "قليل الأهمية" in answer
    assert "746" not in answer


def test_general_contract_rescission_answer_abstains_without_complete_evidence():
    results = [
        {
            "article_number": "157",
            "text": (
                "في العقود الملزمة للجانبين يجوز للمتعاقد "
                "الآخر أن يطالب بتنفيذ العقد أو بفسخه "
                "بعد إعذار المدين."
            ),
        }
    ]

    assert build_general_contract_rescission_answer(results) is None

def test_contract_compensation_general_answer_uses_articles_215_and_218():
    from rag.answer import build_contract_compensation_answer

    state = _state_with_articles([
        {
            "article_number": "215",
            "text": (
                "إذا استحال على المدين أن ينف الالتزام عينا حكم عليه "
                "بالتعويض لعدم الوفاء بالتزامه ما لم يثبت أن استحالة "
                "التنفيذ قد نشأت عن سبب أجنبي لا يد له فيه. "
                "ويكون الحكم كذلك إذا تأخر المدين في تنفيذ التزامه."
            ),
        },
        {
            "article_number": "218",
            "text": (
                "لا يستحق التعويض إلا بعد إعذار المدين، "
                "ما لم ينص على غير ذلك."
            ),
        },
    ])

    grounded = build_contract_compensation_answer(
        state,
        "متى يستحق الدائن التعويض عن عدم تنفيذ الالتزام؟",
    )

    assert grounded is not None
    answer, evidence = grounded

    assert "[المادة رقم 215]" in answer
    assert "[المادة رقم 218]" in answer
    assert {item["article_number"] for item in evidence} == {"215", "218"}


def test_contract_compensation_without_notice_uses_article_218_only():
    from rag.answer import build_contract_compensation_answer

    state = _state_with_articles([
        {
            "article_number": "215",
            "text": (
                "إذا استحال على المدين تنفيذ الالتزام عينا "
                "حكم عليه بالتعويض."
            ),
        },
        {
            "article_number": "218",
            "text": (
                "لا يستحق التعويض إلا بعد إعذار المدين، "
                "ما لم ينص على غير ذلك."
            ),
        },
    ])

    grounded = build_contract_compensation_answer(
        state,
        "هل يستحق التعويض دون إعذار المدين؟",
    )

    assert grounded is not None
    answer, evidence = grounded

    assert "[المادة رقم 218]" in answer
    assert "[المادة رقم 215]" not in answer
    assert len(evidence) == 1
    assert evidence[0]["article_number"] == "218"


def test_contract_compensation_impossibility_uses_article_215_only():
    from rag.answer import build_contract_compensation_answer

    state = _state_with_articles([
        {
            "article_number": "215",
            "text": (
                "إذا استحال على المدين أن ينف الالتزام عينا حكم عليه "
                "بالتعويض لعدم الوفاء بالتزامه ما لم يثبت أن استحالة "
                "التنفيذ قد نشأت عن سبب أجنبي لا يد له فيه. "
                "ويكون الحكم كذلك إذا تأخر المدين في تنفيذ التزامه."
            ),
        },
        {
            "article_number": "218",
            "text": (
                "لا يستحق التعويض إلا بعد إعذار المدين، "
                "ما لم ينص على غير ذلك."
            ),
        },
    ])

    grounded = build_contract_compensation_answer(
        state,
        "متى يكون المدين مسؤولًا عن تعويض الدائن عند استحالة التنفيذ؟",
    )

    assert grounded is not None
    answer, evidence = grounded

    assert "[المادة رقم 215]" in answer
    assert "[المادة رقم 218]" not in answer
    assert len(evidence) == 1
    assert evidence[0]["article_number"] == "215"


def test_generate_compensation_with_bilateral_contract_uses_articles_215_and_218(
    monkeypatch,
):
    import rag.answer as answer_module

    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    state = _state_with_articles([
        {
            "article_number": "215",
            "text": (
                "إذا استحال على المدين أن ينف الالتزام عينا حكم عليه "
                "بالتعويض لعدم الوفاء بالتزامه ما لم يثبت أن استحالة "
                "التنفيذ قد نشأت عن سبب أجنبي لا يد له فيه. "
                "ويكون الحكم كذلك إذا تأخر المدين في تنفيذ التزامه."
            ),
        },
        {
            "article_number": "218",
            "text": (
                "لا يستحق التعويض إلا بعد إعذار المدين، "
                "ما لم ينص على غير ذلك."
            ),
        },
        {
            "article_number": "159",
            "text": (
                "في العقود الملزمة للجانبين إذا انقضى التزام "
                "بسبب استحالة تنفيذه انقضت معه الالتزامات "
                "المقابلة له وينفسخ العقد من تلقاء نفسه."
            ),
        },
    ])

    monkeypatch.setattr(
        answer_module,
        "retrieve_for_answer",
        lambda *args, **kwargs: [],
    )

    result = answer_module.generate_answer(
        "هل يستحق الدائن تعويضًا عند استحالة التنفيذ في عقد ملزم للجانبين؟",
        state=state,
    )

    assert "[المادة رقم 215]" in result
    assert "[المادة رقم 218]" in result
    assert "[المادة رقم 159]" not in result


def test_generate_bilateral_impossibility_still_uses_article_159(
    monkeypatch,
):
    import rag.answer as answer_module

    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    state = _state_with_articles([
        {
            "article_number": "159",
            "text": (
                "في العقود الملزمة للجانبين إذا انقضى التزام "
                "بسبب استحالة تنفيذه انقضت معه الالتزامات "
                "المقابلة له وينفسخ العقد من تلقاء نفسه."
            ),
        },
    ])

    monkeypatch.setattr(
        answer_module,
        "retrieve_for_answer",
        lambda *args, **kwargs: [],
    )

    result = answer_module.generate_answer(
        "ما أثر استحالة التنفيذ في عقد ملزم للجانبين؟",
        state=state,
    )

    assert "[المادة رقم 159]" in result
    assert "[المادة رقم 215]" not in result


def test_inheritance_detectors_classify_queries_correctly():
    from rag.answer import (
        is_article17_inheritance_law_query,
        is_general_inheritance_query,
    )

    article17_questions = [
        (
            "\u0645\u0627 \u0627\u0644\u0642\u0627\u0646\u0648\u0646 "
            "\u0627\u0644\u0648\u0627\u062c\u0628 \u0627\u0644\u062a\u0637\u0628\u064a\u0642 "
            "\u0639\u0644\u0649 \u0627\u0644\u0645\u064a\u0631\u0627\u062b "
            "\u0648\u0641\u0642\u0627 \u0644\u0644\u0645\u0627\u062f\u0629 17\u061f"
        ),
        (
            "\u0645\u0627 \u0627\u0644\u0642\u0627\u0646\u0648\u0646 "
            "\u0627\u0644\u0648\u0627\u062c\u0628 \u0644\u0644\u0645\u064a\u0631\u0627\u062b "
            "\u0648\u0641\u0642\u0627 \u0644\u0644\u0645\u0627\u062f\u0629 17\u061f"
        ),
        (
            "\u0645\u0627 \u0627\u0644\u0642\u0627\u0646\u0648\u0646 "
            "\u0627\u0644\u0645\u0637\u0628\u0642 \u0639\u0644\u0649 "
            "\u0627\u0644\u0645\u064a\u0631\u0627\u062b\u061f"
        ),
    ]

    general_questions = [
        (
            "\u0645\u0627 \u0623\u062d\u0643\u0627\u0645 "
            "\u0627\u0644\u0645\u064a\u0631\u0627\u062b "
            "\u0641\u064a \u0627\u0644\u0642\u0627\u0646\u0648\u0646 "
            "\u0627\u0644\u0645\u062f\u0646\u064a\u061f"
        ),
        (
            "\u0645\u0627 \u0623\u0646\u0635\u0628\u0629 "
            "\u0627\u0644\u0648\u0631\u062b\u0629 "
            "\u0641\u064a \u0627\u0644\u0645\u064a\u0631\u0627\u062b\u061f"
        ),
    ]

    excluded_questions = [
        (
            "\u0645\u0627 \u0623\u062d\u0643\u0627\u0645 "
            "\u0627\u0644\u0642\u0633\u0645\u0629 "
            "\u0627\u0644\u0645\u0636\u0627\u0641\u0629 "
            "\u0625\u0644\u0649 \u0645\u0627 "
            "\u0628\u0639\u062f \u0627\u0644\u0645\u0648\u062a\u061f"
        ),
        (
            "\u0645\u0627 \u0623\u062d\u0643\u0627\u0645 "
            "\u0627\u0644\u0648\u0635\u064a\u0629\u061f"
        ),
        (
            "\u0645\u0627 \u0646\u0635 "
            "\u0627\u0644\u0645\u0627\u062f\u0629 17\u061f"
        ),
    ]

    for question in article17_questions:
        assert is_article17_inheritance_law_query(question)
        assert not is_general_inheritance_query(question)

    for question in general_questions:
        assert not is_article17_inheritance_law_query(question)
        assert is_general_inheritance_query(question)

    for question in excluded_questions:
        assert not is_article17_inheritance_law_query(question)
        assert not is_general_inheritance_query(question)


def test_build_article17_inheritance_answer_uses_article_17_only():
    from rag.answer import build_article17_inheritance_answer

    state = _state_with_articles([
        {
            "article_number": "17",
            "text": (
                "\u0645\u0627\u062f\u0629 17 "
                "\u064a\u0633\u0631\u064a \u0639\u0644\u0649 "
                "\u0627\u0644\u0645\u064a\u0631\u0627\u062b "
                "\u0642\u0627\u0646\u0648\u0646 \u0627\u0644\u0645\u0648\u0631\u062b "
                "\u0648\u0642\u062a \u0645\u0648\u062a\u0647 "
                "\u0648\u0645\u0639 \u0630\u0644\u0643 "
                "\u064a\u0633\u0631\u064a \u0639\u0644\u0649 "
                "\u0634\u0643\u0644 \u0627\u0644\u0648\u0635\u064a\u0629 "
                "\u0642\u0627\u0646\u0648\u0646 \u0627\u0644\u0645\u0648\u0635\u064a "
                "\u0648\u0642\u062a \u0627\u0644\u0627\u064a\u0635\u0627\u0621 "
                "\u0627\u0648 \u0642\u0627\u0646\u0648\u0646 "
                "\u0627\u0644\u0628\u0644\u062f \u0627\u0644\u0630\u064a "
                "\u062a\u0645\u062a \u0641\u064a\u0647 "
                "\u0627\u0644\u0648\u0635\u064a\u0629"
            ),
        },
        {
            "article_number": "910",
            "text": "Unrelated article text",
        },
    ])

    grounded = build_article17_inheritance_answer(state)

    assert grounded is not None
    answer, evidence = grounded

    assert (
        "[\u0627\u0644\u0645\u0627\u062f\u0629 "
        "\u0631\u0642\u0645 17]" in answer
    )
    assert "910" not in answer
    assert [item["article_number"] for item in evidence] == ["17"]


def test_build_general_inheritance_answer_uses_supported_articles():
    from rag.answer import build_general_inheritance_answer

    state = _state_with_articles([
        {
            "article_number": "17",
            "text": (
                "\u0645\u0627\u062f\u0629 17 "
                "\u064a\u0633\u0631\u064a \u0639\u0644\u0649 "
                "\u0627\u0644\u0645\u064a\u0631\u0627\u062b "
                "\u0642\u0627\u0646\u0648\u0646 \u0627\u0644\u0645\u0648\u0631\u062b "
                "\u0648\u0642\u062a \u0645\u0648\u062a\u0647"
            ),
        },
        {
            "article_number": "910",
            "text": (
                "\u0645\u0627\u062f\u0629 910 "
                "\u0627\u0630\u0627 \u0644\u0645 \u062a\u0634\u0645\u0644 "
                "\u0627\u0644\u0642\u0633\u0645\u0629 \u062c\u0645\u064a\u0639 "
                "\u0627\u0645\u0648\u0627\u0644 \u0627\u0644\u0645\u0648\u0631\u062b "
                "\u0648\u0642\u062a \u0648\u0641\u0627\u062a\u0647 "
                "\u0641\u0627\u0646 \u0627\u0644\u0627\u0645\u0648\u0627\u0644 "
                "\u0627\u0644\u062a\u064a \u0644\u0645 \u062a\u062f\u062e\u0644 "
                "\u0641\u064a \u0627\u0644\u0642\u0633\u0645\u0629 "
                "\u062a\u0624\u0648\u0644 \u0634\u0627\u0626\u0639\u0629 "
                "\u0627\u0644\u0649 \u0627\u0644\u0648\u0631\u062b\u0629 "
                "\u0637\u0628\u0642\u0627 \u0644\u0642\u0648\u0627\u0639\u062f "
                "\u0627\u0644\u0645\u064a\u0631\u0627\u062b"
            ),
        },
    ])

    grounded = build_general_inheritance_answer(state)

    assert grounded is not None
    answer, evidence = grounded

    assert (
        "[\u0627\u0644\u0645\u0627\u062f\u0629 "
        "\u0631\u0642\u0645 17]" in answer
    )
    assert (
        "[\u0627\u0644\u0645\u0627\u062f\u0629 "
        "\u0631\u0642\u0645 910]" in answer
    )
    assert "17" in {item["article_number"] for item in evidence}
    assert "910" in {item["article_number"] for item in evidence}
    assert (
        "\u0644\u0627 \u062a\u0643\u0641\u064a "
        "\u0647\u0630\u0647 \u0627\u0644\u0646\u0635\u0648\u0635" in answer
        or
        "\u0644\u0627 \u062a\u0639\u0631\u0636 \u0648\u062d\u062f\u0647\u0627" in answer
    )


def test_generate_article17_inheritance_answer_does_not_require_groq(
    monkeypatch,
):
    import rag.answer as answer_module

    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    state = _state_with_articles([
        {
            "article_number": "17",
            "text": (
                "\u0645\u0627\u062f\u0629 17 "
                "\u064a\u0633\u0631\u064a \u0639\u0644\u0649 "
                "\u0627\u0644\u0645\u064a\u0631\u0627\u062b "
                "\u0642\u0627\u0646\u0648\u0646 \u0627\u0644\u0645\u0648\u0631\u062b "
                "\u0648\u0642\u062a \u0645\u0648\u062a\u0647 "
                "\u0648\u064a\u0633\u0631\u064a \u0639\u0644\u0649 "
                "\u0634\u0643\u0644 \u0627\u0644\u0648\u0635\u064a\u0629 "
                "\u0642\u0627\u0646\u0648\u0646 \u0627\u0644\u0645\u0648\u0635\u064a "
                "\u0648\u0642\u062a \u0627\u0644\u0627\u064a\u0635\u0627\u0621"
            ),
        },
    ])

    monkeypatch.setattr(
        answer_module,
        "retrieve_for_answer",
        lambda *args, **kwargs: [],
    )

    question = (
        "\u0645\u0627 \u0627\u0644\u0642\u0627\u0646\u0648\u0646 "
        "\u0627\u0644\u0648\u0627\u062c\u0628 \u0627\u0644\u062a\u0637\u0628\u064a\u0642 "
        "\u0639\u0644\u0649 \u0627\u0644\u0645\u064a\u0631\u0627\u062b "
        "\u0648\u0641\u0642\u0627 \u0644\u0644\u0645\u0627\u062f\u0629 17\u061f"
    )

    result = answer_module.generate_answer(question, state=state)

    assert (
        "[\u0627\u0644\u0645\u0627\u062f\u0629 "
        "\u0631\u0642\u0645 17]" in result
    )
    assert "\u0642\u0627\u0646\u0648\u0646 \u0627\u0644\u0645\u0648\u0631\u062b" in result
    assert "GROQ" not in result.upper()


def test_generate_general_inheritance_answer_does_not_require_groq(
    monkeypatch,
):
    import rag.answer as answer_module

    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    state = _state_with_articles([
        {
            "article_number": "17",
            "text": (
                "\u0645\u0627\u062f\u0629 17 "
                "\u064a\u0633\u0631\u064a \u0639\u0644\u0649 "
                "\u0627\u0644\u0645\u064a\u0631\u0627\u062b "
                "\u0642\u0627\u0646\u0648\u0646 \u0627\u0644\u0645\u0648\u0631\u062b "
                "\u0648\u0642\u062a \u0645\u0648\u062a\u0647"
            ),
        },
        {
            "article_number": "910",
            "text": (
                "\u0645\u0627\u062f\u0629 910 "
                "\u0627\u0630\u0627 \u0644\u0645 \u062a\u0634\u0645\u0644 "
                "\u0627\u0644\u0642\u0633\u0645\u0629 \u062c\u0645\u064a\u0639 "
                "\u0627\u0645\u0648\u0627\u0644 \u0627\u0644\u0645\u0648\u0631\u062b "
                "\u0648\u0642\u062a \u0648\u0641\u0627\u062a\u0647 "
                "\u0641\u0627\u0646 \u0627\u0644\u0627\u0645\u0648\u0627\u0644 "
                "\u0627\u0644\u062a\u064a \u0644\u0645 \u062a\u062f\u062e\u0644 "
                "\u0641\u064a \u0627\u0644\u0642\u0633\u0645\u0629 "
                "\u062a\u0624\u0648\u0644 \u0634\u0627\u0626\u0639\u0629 "
                "\u0627\u0644\u0649 \u0627\u0644\u0648\u0631\u062b\u0629 "
                "\u0637\u0628\u0642\u0627 \u0644\u0642\u0648\u0627\u0639\u062f "
                "\u0627\u0644\u0645\u064a\u0631\u0627\u062b"
            ),
        },
    ])

    monkeypatch.setattr(
        answer_module,
        "retrieve_for_answer",
        lambda *args, **kwargs: [],
    )

    question = (
        "\u0645\u0627 \u0623\u062d\u0643\u0627\u0645 "
        "\u0627\u0644\u0645\u064a\u0631\u0627\u062b "
        "\u0641\u064a \u0627\u0644\u0642\u0627\u0646\u0648\u0646 "
        "\u0627\u0644\u0645\u062f\u0646\u064a\u061f"
    )

    result = answer_module.generate_answer(question, state=state)

    assert (
        "[\u0627\u0644\u0645\u0627\u062f\u0629 "
        "\u0631\u0642\u0645 17]" in result
    )
    assert (
        "[\u0627\u0644\u0645\u0627\u062f\u0629 "
        "\u0631\u0642\u0645 910]" in result
    )
    assert (
        "\u0644\u0627 \u062a\u0643\u0641\u064a "
        "\u0647\u0630\u0647 \u0627\u0644\u0646\u0635\u0648\u0635" in result
    )

def test_posthumous_division_query_detection():
    from rag.answer import is_posthumous_division_query

    assert is_posthumous_division_query(
        "ما أحكام القسمة المضافة إلى ما بعد الموت؟"
    )

    assert is_posthumous_division_query(
        "ما أحكام القسمة بعد الموت؟"
    )

    assert not is_posthumous_division_query(
        "ما أحكام القسمة في القانون المدني؟"
    )

    assert not is_posthumous_division_query(
        "ماذا يحدث للأموال التي لم تشملها القسمة؟"
    )

    assert not is_posthumous_division_query(
        "ما أحكام الميراث في القانون المدني المصري؟"
    )

def test_undivided_inheritance_assets_answer_uses_article_910():
    from rag.answer import (
        build_undivided_inheritance_assets_answer,
        is_undivided_inheritance_assets_query,
    )

    question = "ماذا يحدث للأموال التي لم تشملها القسمة؟"

    assert is_undivided_inheritance_assets_query(question)

    state = _state_with_articles([
        {
            "article_number": "910",
            "text": (
                "مادة ٩١٠ إذا لم تشمل القسمة جميع أموال المورث وقت وفاته "
                "فإن الأموال التي لم تدخل في القسمة تؤول شائعة إلى الورثة "
                "طبقًا لقواعد الميراث."
            ),
        }
    ])

    answer = build_undivided_inheritance_assets_answer(state)

    assert "[المادة رقم 910]" in answer
    assert "تؤول شائعةً إلى الورثة" in answer
    assert "طبقًا لقواعد الميراث" in answer
    assert "تُتَّرَك" not in answer