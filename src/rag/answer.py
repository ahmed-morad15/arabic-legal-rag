
"""Grounded answer generation for the Egyptian Civil Code RAG prototype."""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except ImportError:
    pass

from rag.retrieve import (
    is_bilateral_contract_impossibility_query,
    is_comparative_contract_remedy_query,
    is_general_contract_nonperformance_query,
    is_general_contract_rescission_query,
    load_retriever,
    normalize_arabic,
    retrieve_for_answer,
)

ROOT_DIR = Path(__file__).resolve().parents[2]


SYSTEM_PROMPT = """
أنت مساعد بحث قانوني متخصص في الإجابة عن الأسئلة المتعلقة بالقانون المدني المصري،
وتعتمد حصرياً على النصوص القانونية المسترجعة والمعروضة لك.

القواعد الأساسية:

1. الاعتماد على المصادر:
- استخدم النصوص المعروضة في قسم المصادر فقط.
- لا تعتمد على معلوماتك السابقة أو معرفتك العامة بالقانون.
- لا تخترع مواد أو أحكاماً أو شروطاً أو استثناءات غير موجودة في المصادر.
- لا تعتبر مجرد تشابه ألفاظ السؤال مع نص مادة دليلاً على أن المادة تنظم الموضوع نفسه.

2. فهم السؤال:
- حدد المسألة القانونية التي يسأل عنها المستخدم قبل صياغة الإجابة.
- ميّز بين القواعد العامة والأحكام الخاصة بكل عقد أو تصرف قانوني.
- إذا كان السؤال عن أكثر من مسألة، عالج كل مسألة على حدة.
- إذا كان السؤال مقارناً، وضّح حكم كل طرف أو حق بصورة مستقلة.
- لا تخلط بين شروط تطبيق الحكم وآثاره والاستثناءات الواردة عليه.
- إذا كانت المادة مقسمة إلى فقرات أو بنود مرقمة، فحدد الفقرة التي تتناول المسألة التي يسأل عنها المستخدم.
- لا تنقل حكماً من فقرة إلى أخرى لمجرد ورودهما في المادة نفسها.
- لا تخلط بين الأحكام التي تنظم موضوع التصرف والأحكام التي تنظم شكله.
- عند وجود أكثر من قاعدة في المادة، اذكر القاعدة المرتبطة بالسؤال فقط، إلا إذا كان فهمها يتطلب توضيح قاعدة أخرى.
- لا تكرر الحكم نفسه بصيغتين مختلفتين.


3. استخدام الأدلة والاستشهاد:
- اربط كل حكم قانوني بالمادة التي يسنده نصها فعلاً.
- لا تستشهد بمادة لمجرد أنها ظهرت ضمن المصادر؛ يجب أن يكون نصها مرتبطاً بالنتيجة المذكورة.
- استخدم في الإجابة العربية الصيغة التالية: [المادة رقم X].
- لا تذكر رقم مادة غير موجود في المصادر المعروضة.
- إذا تضمنت الإجابة أكثر من حكم، فضع الاستشهاد بجوار الحكم الذي يدعمه.

4. التعامل مع نقص المصادر:
- إذا كانت المصادر لا تتضمن ما يكفي للإجابة عن المسألة، أخرج العبارة التالية وحدها:
"المصادر المسترجعة لا تكفي لتقديم إجابة موثوقة عن هذا السؤال."
- لا تستكمل النصوص الناقصة أو المشوهة اعتماداً على الذاكرة.
- لا تستنتج حكماً قانونياً لا تدعمه المصادر بوضوح.

5. جودة الإجابة:
- أجب باللغة نفسها التي كُتب بها السؤال.
- ابدأ بالإجابة المباشرة عن المطلوب، ثم وضّح الأساس القانوني.
- استخدم لغة قانونية عربية سليمة ودقيقة.
- حافظ على المصطلحات القانونية الواردة في النصوص، ولا تستبدلها بتعبيرات قد تغيّر معناها.
- راجع الإملاء والهمزات وصحة المصطلحات القانونية قبل إخراج الإجابة.
- لا تكرر المعنى نفسه ولا تضف مقدمات إنشائية.
- استخدم نقاطاً أو ترقيمًا عندما يساعد ذلك على توضيح أكثر من حكم.
- لا تدّعِ أن الإجابة استشارة قانونية نهائية.

أخرج الإجابة النهائية فقط، دون شرح لطريقة البحث أو ذكر خطوات التفكير.
""".strip()


ARABIC_CITATION_RE = re.compile(r"\[\s*المادة\s+رقم\s+([0-9٠-٩]+)\s*\]")
ENGLISH_CITATION_RE = re.compile(
    r"\[\s*Article(?:\s+No\.?)?\s+([0-9٠-٩]+)\s*\]",
    re.IGNORECASE,
)
DIGITS_TO_ASCII = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


@lru_cache(maxsize=1)
def get_retriever_state():
    """Load embedding model and vector store once per process."""
    return load_retriever()


def build_context(results: list[dict]) -> str:
    passages: list[str] = []
    for item in results:
        text = str(item.get("text", "")).strip()
        article = item.get("article_number")
        if not text or article is None:
            continue

        page_start, page_end = item.get("page_start"), item.get("page_end")
        page = "غير محددة" if page_start is None else str(page_start)

        if page_end is not None and page_end != page_start:
            page += f"-{page_end}"

        passages.append(f"[المادة رقم {article} | صفحة PDF: {page}]\n{text}")

    return "\n\n---\n\n".join(passages)


def build_contract_remedy_comparison_answer(results: list[dict]) -> str | None:
    """Build the comparison only when both governing source texts are present."""
    rescission = None
    withholding = None

    for item in results:
        text = normalize_arabic(str(item.get("text", "")))

        if "العقود الملزمه للجانبين" not in text:
            continue

        if "يطالب بتنفيذ العقد او بفسخه" in text:
            rescission = item

        if "يمتنع عن تنفيذ التزامه" in text:
            withholding = item

    if rescission is None or withholding is None:
        return None

    rescission_number = rescission.get("article_number")
    withholding_number = withholding.get("article_number")

    if rescission_number is None or withholding_number is None:
        return None

    return (
        "الفرق بين الحقين هو طبيعة الأثر القانوني لكل منهما:\n\n"
        "**أولاً: طلب فسخ العقد**\n"
        "إذا أخل أحد المتعاقدين بالتزامه في عقد ملزم للجانبين، يجوز للمتعاقد الآخر، "
        "بعد إعذار المدين، أن يطلب تنفيذ العقد أو فسخه، مع التعويض في الحالتين إذا كان له مقتضٍ. "
        "ويجوز للقاضي منح المدين أجلاً أو رفض الفسخ إذا كان الجزء غير المنفذ قليل الأهمية "
        f"بالنسبة إلى الالتزام في مجموعه. [المادة رقم {rescission_number}]\n\n"
        "**ثانياً: الامتناع عن تنفيذ الالتزام المقابل**\n"
        "يجوز لكل متعاقد أن يمتنع عن تنفيذ التزامه عندما تكون الالتزامات المتقابلة مستحقة الوفاء "
        "ولا ينفذ المتعاقد الآخر ما التزم به. هذا الحق يقرر الامتناع عن تنفيذ الالتزام المقابل، "
        "ولا يتضمن بذاته طلب فسخ العقد. "
        f"[المادة رقم {withholding_number}]\n\n"
        "**الخلاصة:** الفسخ يستهدف إنهاء العقد وفق شروط المادة الأولى، أما الامتناع عن التنفيذ "
        "فهو وسيلة للتمسك بعدم تنفيذ الالتزام المقابل ما دام الطرف الآخر لم ينفذ التزامه."
    )



def build_general_contract_rescission_answer(results: list[dict]) -> str | None:
    """Build an Article 157 answer only when its operative wording is present."""
    for item in results:
        if str(item.get("article_number")) != "157":
            continue

        text = normalize_arabic(str(item.get("text", "")))

        required_groups = (
            (
                "العقود الملزمه للجانبين",
            ),
            (
                "اذا لم يوف احد المتعاقدين بالتزامه",
            ),
            (
                "يطالب بتنفيذ العقد او بفسخه",
            ),
            (
                "مع التعويض في الحالتين",
                "مع التعويض في الهالتين",
            ),
            (
                "يجوز للقاضي ان يمنح المدين اجلا",
                "يجوز للقاضي ان يمنح المدين اجال",
            ),
            (
                "يجوز له ان يرفض الفسخ",
            ),
            (
                "قليل الاهميه",
                "قليل االهميه",
            ),
        )

        has_all_required_evidence = all(
            any(phrase in text for phrase in alternatives)
            for alternatives in required_groups
        )

        has_notice_phrase = any(
            phrase in text
            for phrase in (
                "بعد اعذاره المدين",
                "بعد اعذار المدين",
            )
        )

        if not has_all_required_evidence or not has_notice_phrase:
            continue

        judge_terms_present = any(
            phrase in text
            for phrase in (
                "للقاضي ان يمنح المدين اجلا",
                "للقاضي ان يمنح المدين اجال",
            )
        )

        low_importance_present = any(
            phrase in text
            for phrase in (
                "قليل الاهميه",
                "قليل االهميه",
            )
        )
        answer = (
            "إذا كان المقصود فسخ العقد الملزم للجانبين بسبب عدم تنفيذ أحد "
            "المتعاقدين لالتزامه، فالمادة 157 تقرر ما يلي:\n\n"
            "1. أن يكون العقد ملزمًا للجانبين.\n"
            "2. أن يخل أحد المتعاقدين بالتزامه.\n"
            "3. إعذار المدين قبل مطالبة الطرف الآخر بالفسخ.\n"
            "4. يجوز للمتعاقد الآخر أن يطلب تنفيذ العقد أو فسخه، مع التعويض "
            "في الحالتين إذا كان له مقتضٍ.\n"
        )

        if judge_terms_present or low_importance_present:
            answer += "\n"

            if judge_terms_present:
                answer += (
                    "وللقاضي أن يمنح المدين أجلاً إذا اقتضت الظروف ذلك."
                )

            if low_importance_present:
                if judge_terms_present:
                    answer += " كما يجوز له أن يرفض الفسخ "
                else:
                    answer += "ويجوز للقاضي أن يرفض الفسخ "

                answer += (
                    "إذا كان ما لم يوف به المدين قليل الأهمية "
                    "بالنسبة إلى الالتزام في جملته."
                )

        answer += "\n\n[المادة رقم 157]"
        return answer

    return None



def build_general_contract_remedy_answer(
    results: list[dict], question: str
) -> str | None:
    """Answer broad bilateral-contract non-performance from verified provisions."""
    rescission = None
    withholding = None
    impossibility = None

    for item in results:
        text = normalize_arabic(str(item.get("text", "")))

        if "العقود الملزمه للجانبين" not in text:
            continue

        if (
            "يطالب بتنفيذ العقد او بفسخه" in text
            and "بعد اعذاره المدين" in text
        ):
            rescission = item

        if "مستحقه الوفاء" in text and "يمتنع عن تنفيذ التزامه" in text:
            withholding = item

        if (
            "استحاله تنفيذه" in text
            and "انقضت معه" in text
            and "المقابله" in text
            and "ينفسخ العقد من تلقاء نفسه" in text
        ):
            impossibility = item

    if rescission is None or withholding is None:
        return None

    rescission_number = rescission.get("article_number")
    withholding_number = withholding.get("article_number")

    if rescission_number is None or withholding_number is None:
        return None

    answer = (
        "في العقود الملزمة للجانبين، يقرر القانون مسارين أساسيين عند عدم تنفيذ أحد المتعاقدين التزامه:\n\n"
        "**أولاً: المطالبة بتنفيذ العقد أو فسخه**\n"
        "يجوز للمتعاقد الآخر، بعد إعذار المدين، أن يطلب تنفيذ العقد أو فسخه، مع التعويض في الحالتين إذا كان له مقتضٍ. "
        "وللقاضي أن يمنح المدين أجلاً إذا اقتضت الظروف، كما يجوز له رفض الفسخ إذا كان الجزء غير المنفذ قليل الأهمية بالنسبة إلى الالتزام في مجموعه. "
        f"[المادة رقم {rescission_number}]\n\n"
        "**ثانياً: الامتناع عن تنفيذ الالتزام المقابل**\n"
        "إذا كانت الالتزامات المتقابلة مستحقة الوفاء ولم ينفذ أحد المتعاقدين التزامه، جاز للمتعاقد الآخر أن يمتنع عن تنفيذ التزامه المقابل. "
        f"[المادة رقم {withholding_number}]"
    )

    if "استحاله" in normalize_arabic(question):
        if impossibility is None or impossibility.get("article_number") is None:
            return None

        answer += (
            "\n\n**أما عند استحالة التنفيذ**\n"
            "إذا انقضى الالتزام بسبب استحالة تنفيذه، انقضت معه الالتزامات المقابلة وانفسخ العقد من تلقاء نفسه. "
            f"[المادة رقم {impossibility['article_number']}]"
        )

    return answer


def _collect_article_evidence(state, article_number: str) -> dict | None:
    """Combine all loaded chunks for one metadata-identified article."""
    if not state or len(state) < 4:
        return None

    documents, metadatas = state[2], state[3]
    chunks = []

    for document, metadata in zip(documents, metadatas, strict=False):
        metadata = metadata or {}

        if str(metadata.get("article_number")) == str(article_number):
            chunks.append((metadata.get("chunk_index", 0), document, metadata))

    if not chunks:
        return None

    chunks.sort(key=lambda item: item[0])

    page_starts = [item[2].get("page_start") for item in chunks]
    page_ends = [item[2].get("page_end") for item in chunks]

    valid_starts = [
        value for value in page_starts if isinstance(value, (int, float))
    ]
    valid_ends = [
        value for value in page_ends if isinstance(value, (int, float))
    ]

    return {
        "article_number": str(article_number),
        "chunk_index": 0,
        "text": "\n".join(str(item[1]) for item in chunks),
        "page_start": (
            min(valid_starts)
            if valid_starts
            else chunks[0][2].get("page_start")
        ),
        "page_end": (
            max(valid_ends)
            if valid_ends
            else chunks[0][2].get("page_end")
        ),
        "evidence_source": "article_metadata_lookup",
    }

def build_posthumous_division_answer(state) -> str:
    """Build a grounded answer using Articles 909 and 912 only."""
    article_909 = _collect_article_evidence(state, "909")
    article_912 = _collect_article_evidence(state, "912")

    abstention = "المصادر المسترجعة لا تكفي لتقديم إجابة موثوقة عن هذا السؤال."

    if not article_909 or not article_912:
        return abstention

    text_909 = normalize_arabic(article_909["text"])
    text_912 = normalize_arabic(article_912["text"])

    required_909 = (
        "القسمه المضافه",
        "بعد الموت",
        "الرجوع",
        "بوفاه الموصي",
    )

    required_912 = (
        "القسمه المضافه",
        "بعد الموت",
        "احكام القسمه",
    )

    if not all(term in text_909 for term in required_909):
        return abstention

    if not all(term in text_912 for term in required_912):
        return abstention

    return (
        "تنظم المادتان 909 و912 القسمة المضافة إلى ما بعد الموت، "
        "وتقرران ما يلي:\n\n"
        "1. **الرجوع في القسمة:** يجوز الرجوع في القسمة المضافة إلى "
        "ما بعد الموت، وتصبح لازمة بوفاة الموصي. [المادة رقم 909]\n\n"
        "2. **الأحكام التي تسري عليها:** تسري على هذه القسمة أحكام "
        "القسمة العامة، باستثناء الأحكام المتعلقة بالغبن. [المادة رقم 912]"
    )

def is_article17_inheritance_law_query(question: str) -> bool:
    """Detect questions specifically asking about inheritance under Article 17."""
    normalized = normalize_arabic(question).translate(DIGITS_TO_ASCII)

    asks_about_inheritance = "ميراث" in normalized
    mentions_article17 = "ماده 17" in normalized

    asks_about_applicable_law = any(
        phrase in normalized
        for phrase in (
            "القانون الواجب",
            "القانون المطبق",
            "القانون الذي يسري",
            "قانون المورث",
        )
    )

    return (
        asks_about_inheritance
        and (mentions_article17 or asks_about_applicable_law)
    )


def is_general_inheritance_query(question: str) -> bool:
    """Detect broad inheritance questions, not focused division or will questions."""
    normalized = normalize_arabic(question)

    broad_terms = (
        "احكام الميراث",
        "احكام المواريث",
        "انصبه الميراث",
        "انصبه الورثه",
        "توزيع الميراث",
        "توزيع التركه",
        "حساب الميراث",
        "الميراث في القانون المدني",
    )

    return any(term in normalized for term in broad_terms)

def is_undivided_inheritance_assets_query(question: str) -> bool:
    """Detect questions about assets excluded from a division."""
    normalized = normalize_arabic(question)

    return "لم تشملها القسمه" in normalized

def is_posthumous_division_query(question: str) -> bool:
    """Detect questions specifically about division made by disposition mortis causa."""
    normalized = normalize_arabic(question).translate(DIGITS_TO_ASCII)

    has_division = "قسمه" in normalized
    has_posthumous_reference = any(
        phrase in normalized
        for phrase in (
            "المضافه الي ما بعد الموت",
            "المضافه لما بعد الموت",
            "بعد الموت",
        )
    )

    return has_division and has_posthumous_reference

def build_article17_inheritance_answer(state) -> tuple[str, list[dict]] | None:
    """Answer the applicable law for inheritance under Article 17."""
    evidence = _collect_article_evidence(state, "17")

    if evidence is None:
        return None

    text = normalize_arabic(evidence["text"])

    required = (
        "يسري علي الميراث",
        "قانون المورث",
        "وقت موته",
    )

    if not all(term in text for term in required):
        return None

    answer = (
        "وفقًا للمادة 17، يسري على الميراث قانون المورث وقت وفاته. "
        "وهذا الحكم يختلف عن حكم شكل الوصية؛ إذ يجوز أن يسري على شكلها "
        "قانون الموصي وقت الإيصاء أو قانون البلد الذي تمت فيه الوصية. "
        "[المادة رقم 17]"
    )

    return answer, [evidence]


def build_general_inheritance_answer(state) -> tuple[str, list[dict]] | None:
    """Summarize the available inheritance-related provisions without overstating them."""
    article_numbers = ("17", "910", "912", "915")
    evidence = {
        number: _collect_article_evidence(state, number)
        for number in article_numbers
    }

    article17 = evidence["17"]

    if article17 is None:
        return None

    normalized = {
        number: normalize_arabic(item["text"])
        for number, item in evidence.items()
        if item is not None
    }

    if not all(
        term in normalized["17"]
        for term in ("يسري علي الميراث", "قانون المورث", "وقت موته")
    ):
        return None

    answer_parts = [
        "تتناول النصوص المتاحة في القانون المدني المصري مسائل متعلقة بالميراث والوصية والقسمة، لكنها لا تعرض وحدها تفصيلًا كاملًا لأنصبة الورثة أو طريقة حساب التركة.",
        "1. **القانون الواجب التطبيق:** يسري على الميراث قانون المورث وقت وفاته. [المادة رقم 17]",
    ]

    if "910" in normalized and all(
        term in normalized["910"]
        for term in ("اموال المورث", "تؤول شائعه", "الورثه")
    ):
        answer_parts.append(
            "2. **الأموال التي لم تشملها القسمة:** تؤول شائعةً إلى الورثة طبقًا لقواعد الميراث. [المادة رقم 910]"
        )

    if "912" in normalized and all(
        term in normalized["912"]
        for term in ("القسمه المضافه", "احكام القسمه عامه", "احكام الغبن")
    ):
        answer_parts.append(
            "3. **القسمة المضافة إلى ما بعد الموت:** تسري عليها أحكام القسمة العامة، عدا أحكام الغبن. [المادة رقم 912]"
        )

    if "915" in normalized and all(
        term in normalized["915"]
        for term in ("تسري علي الوصيه", "احكام الشريعه الاسلاميه")
    ):
        answer_parts.append(
            "4. **الوصية:** تسري عليها أحكام الشريعة الإسلامية والقوانين الصادرة في شأنها. [المادة رقم 915]"
        )

    answer_parts.append(
        "لذلك، لا تكفي هذه النصوص وحدها لحساب نصيب وارث معين أو تحديد أنصبة جميع الورثة؛ فهذا يتطلب الرجوع إلى القواعد القانونية المختصة بالميراث."
    )

    used_evidence = [
        evidence[number]
        for number in article_numbers
        if evidence[number] is not None
        and f"[المادة رقم {number}]" in "\n".join(answer_parts)
    ]

    return "\n\n".join(answer_parts), used_evidence


def build_undivided_inheritance_assets_answer(state) -> str:
    """Build a grounded answer about assets excluded from division using Article 910."""
    article_910 = _collect_article_evidence(state, "910")

    abstention = "المصادر المسترجعة لا تكفي لتقديم إجابة موثوقة عن هذا السؤال."

    if not article_910:
        return abstention

    normalized = normalize_arabic(article_910["text"])

    required_terms = (
    "اذا لم تشمل القسمه جميع اموال المورث",
    "لم تدخل في القسمه",
    "تؤول شائعه الي الورثه",
    "قواعد الميراث",
    )

    if not all(term in normalized for term in required_terms):
        return abstention

    return (
    "إذا لم تشمل القسمة جميع أموال المورث وقت وفاته، "
    "فإن الأموال التي لم تدخل في القسمة تؤول شائعةً إلى الورثة "
    "طبقًا لقواعد الميراث. [المادة رقم 910]"
    )

def build_bilateral_impossibility_answer(state) -> tuple[str, list[dict]] | None:
    """Build a concise answer from Article 159 without quoting corrupted OCR."""
    evidence = _collect_article_evidence(state, "159")

    if evidence is None:
        return None

    text = normalize_arabic(evidence["text"])

    required = tuple(
        normalize_arabic(term)
        for term in (
            "استحالة تنفيذه",
            "انقضت معه",
            "المقابلة له",
            "ينفسخ العقد من تلقاء نفسه",
        )
    )

    if not all(term in text for term in required):
        return None

    answer = (
        "إذا أصبح تنفيذ أحد الالتزامات في عقد ملزم للجانبين مستحيلاً، "
        "فإن الالتزام ينقضي، وتنقضي معه الالتزامات المقابلة، وينفسخ العقد "
        "من تلقاء نفسه وفقاً للمادة 159. [المادة رقم 159]\n\n"
        "هذا الحكم خاص بأثر استحالة التنفيذ في العقود الملزمة للجانبين؛ "
        "ولا ينبغي الخلط بينه وبين المادة 220، التي تتناول حالات عدم ضرورة إعذار المدين."
    )

    return answer, [evidence]


def is_tort_liability_query(question: str) -> bool:
    normalized = normalize_arabic(question)

    has_tort_liability = any(
        term in normalized
        for term in (
            "الفعل الضار",
            "المسؤوليه التقصيريه",
            "المسئوليه التقصيريه",
        )
    )

    has_contractual_liability = any(
        term in normalized
        for term in (
            "المسؤوليه العقديه",
            "المسئوليه العقديه",
        )
    )

    # Comparative or combined liability questions must go through RAG + LLM.
    if has_tort_liability and has_contractual_liability:
        return False

    return has_tort_liability


def build_tort_liability_answer(state) -> tuple[str, list[dict]] | None:
    """Answer the general tort-liability question from Articles 163-165 only."""
    evidence = {
        number: _collect_article_evidence(state, number)
        for number in ("163", "164", "165")
    }

    if any(item is None for item in evidence.values()):
        return None

    normalized = {
        number: normalize_arabic(item["text"])
        for number, item in evidence.items()
    }

    if not all(
        normalize_arabic(phrase) in normalized["163"]
        for phrase in (
            "كل خطأ",
            "سبب ضرراً للغير",
            "يلزم من ارتكبه بالتعويض",
        )
    ):
        return None

    if not all(
        normalize_arabic(phrase) in normalized["164"]
        for phrase in (
            "عن أعماله غير المشروعة",
            "وهو مميز",
        )
    ):
        return None

    if not all(
        normalize_arabic(phrase) in normalized["165"]
        for phrase in (
            "سبب أجنبي",
            "غير ملزم بتعويض هذا الضرر",
        )
    ):
        return None

    answer = (
        "الأصل في المسؤولية عن الفعل الضار أن تقوم على ثلاثة عناصر مترابطة:\n\n"
        "1. **الخطأ:** أن يصدر من الشخص خطأ.\n"
        "2. **الضرر:** أن يترتب على الخطأ ضرر للغير.\n"
        "3. **علاقة السببية:** أن يكون الخطأ هو الذي سبب الضرر. "
        "وهذه هي القاعدة الواردة في المادة 163، التي تلزم مرتكب الخطأ بالتعويض. "
        "[المادة رقم 163]\n\n"
        "**شرط التمييز:** تقرر المادة 164 مسؤولية الشخص عن أعماله غير المشروعة متى صدرت منه وهو مميز. "
        "وإذا وقع الضرر من شخص غير مميز ولم يوجد مسؤول عنه، أو تعذر الحصول على تعويض من المسؤول، "
        "جاز للقاضي أن يحكم بتعويض عادل مع مراعاة مركز الخصوم. [المادة رقم 164]\n\n"
        "**السبب الأجنبي:** إذا أثبت الشخص أن الضرر نشأ عن سبب أجنبي لا يد له فيه، "
        "مثل القوة القاهرة أو خطأ المضرور أو الغير، فلا يكون ملزماً بالتعويض، "
        "ما لم يوجد نص أو اتفاق يقضي بغير ذلك. [المادة رقم 165]\n\n"
        "إذن، لا يكفي مجرد وقوع ضرر؛ بل يجب أن يسند النص الضرر إلى خطأ، "
        "مع مراعاة شرط التمييز وأثر السبب الأجنبي وفق المواد المشار إليها."
    )

    return answer, list(evidence.values())


def is_contract_compensation_query(question: str) -> bool:
    """Detect compensation questions about contractual non-performance."""
    normalized = normalize_arabic(question)

    compensation_terms = (
        "التعويض",
        "تعويض",
        "التعويضات",
    )

    obligation_terms = (
    "عدم تنفيذ",
    "عدم الوفاء",
    "تنفيذ الالتزام",
    "الوفاء بالالتزام",
    "التزامه",
    "المدين",
    "الدائن",
    "تاخر",
    "التاخير",
    "استحاله التنفيذ",
    "مستحيل",
    "استحال",
    )

    has_compensation = any(
        term in normalized for term in compensation_terms
    )

    has_obligation_context = any(
        term in normalized for term in obligation_terms
    )

    return has_compensation and has_obligation_context




def build_contract_compensation_answer(
    state,
    question: str | None = None,
) -> tuple[str, list[dict]] | None:
    """
    Build a grounded answer about contractual compensation
    using Articles 215 and 218.

    The answer scope depends on the question:
    - No notice: Article 218.
    - Impossibility: Article 215.
    - General compensation: Articles 215 and 218.
    """
    normalized_question = normalize_arabic(question or "")

    asks_about_notice = any(
        term in normalized_question
        for term in (
            "دون اعذار",
            "بدون اعذار",
            "قبل اعذار",
            "بغير اعذار",
            "عدم اعذار",
            "لا يشترط اعذار",
        )
    )

    asks_about_impossibility = any(
        term in normalized_question
        for term in (
            "استحاله التنفيذ",
            "استحال",
            "مستحيل",
            "غير ممكن",
        )
    )

    # Focused answer: Article 218.
    if asks_about_notice:
        article_218 = _collect_article_evidence(state, "218")

        if article_218 is None:
            return None

        text_218 = normalize_arabic(article_218["text"])

        has_notice_rule = any(phrase in text_218 for phrase in (
                "ال يستحق التعويض اال بعد اعذار المدين",
                "لا يستحق التعويض الا بعد اعذار المدين",
            )
        )

        has_exception = (
            "ما لم ينص علي غير ذلك" in text_218
            or "ما لم ينص على غير ذلك" in text_218
        )

        if not has_notice_rule or not has_exception:
            return None

        answer = (
            "الأصل أن التعويض لا يستحق إلا بعد إعذار المدين، "
            "ما لم ينص على غير ذلك. "
            "[المادة رقم 218]\n\n"
            "**الخلاصة:** إعذار المدين هو الأصل لاستحقاق التعويض، "
            "مع مراعاة الاستثناء الوارد في نص المادة."
        )

        return answer, [article_218]

    # Focused answer: Article 215.
        # Focused answer: Article 215.
    if asks_about_impossibility:
        article_215 = _collect_article_evidence(state, "215")

        if article_215 is None:
            return None

        text_215 = normalize_arabic(article_215["text"])

        has_impossibility = (
            "استحاله التنفيذ" in text_215
            or "استحال علي المدين" in text_215
        )
        has_compensation = "التعويض" in text_215
        has_foreign_cause = "سبب اجنبي" in text_215

        if not all(
            (has_impossibility, has_compensation, has_foreign_cause)
        ):
            return None

        answer = (
            "إذا استحال على المدين تنفيذ الالتزام عينًا، "
            "حُكم عليه بالتعويض عن عدم الوفاء بالتزامه، "
            "ما لم يثبت أن استحالة التنفيذ نشأت عن سبب أجنبي "
            "لا يد له فيه. "
            "[المادة رقم 215]"
        )

        evidence = [article_215]

        # In bilateral-contract questions, also explain
        # the general notice rule when its source is available.
        bilateral_contract_context = any(
            term in normalized_question
            for term in (
                "عقد ملزم للجانبين",
                "العقد الملزم للجانبين",
                "العقود الملزمه للجانبين",
            )
        )

        if bilateral_contract_context:
            article_218 = _collect_article_evidence(state, "218")

            if article_218 is None:
                return None

            text_218 = normalize_arabic(article_218["text"])

            has_notice_rule = any(
                phrase in text_218
                for phrase in (
                    "ال يستحق التعويض اال بعد اعذار المدين",
                    "لا يستحق التعويض الا بعد اعذار المدين",
                )
            )

            has_exception = (
                "ما لم ينص علي غير ذلك" in text_218
                or "ما لم ينص على غير ذلك" in text_218
            )

            if not has_notice_rule or not has_exception:
                return None

            answer += (
                "\n\nوبالنسبة إلى استحقاق التعويض، فالأصل "
                "أنه لا يستحق إلا بعد إعذار المدين، "
                "ما لم ينص على غير ذلك. "
                "[المادة رقم 218]"
            )

            evidence.append(article_218)

        return answer, evidence

    # General answer: Articles 215 and 218.
    article_215 = _collect_article_evidence(state, "215")
    article_218 = _collect_article_evidence(state, "218")

    if article_215 is None or article_218 is None:
        return None

    text_215 = normalize_arabic(article_215["text"])
    text_218 = normalize_arabic(article_218["text"])

    has_impossibility = (
        "استحاله التنفيذ" in text_215
        or "استحال علي المدين" in text_215
    )
    has_compensation = "التعويض" in text_215
    has_foreign_cause = "سبب اجنبي" in text_215
    has_delay = (
        "تاخر المدين" in text_215
        or "تاخر في تنفيذ التزامه" in text_215
    )
    has_notice_rule = any(phrase in text_218 for phrase in (
        "ال يستحق التعويض اال بعد اعذار المدين",
        "لا يستحق التعويض الا بعد اعذار المدين",
    )
    )
    has_exception = (
        "ما لم ينص علي غير ذلك" in text_218
        or "ما لم ينص على غير ذلك" in text_218
    )

    if not all(
        (
            has_impossibility,
            has_compensation,
            has_foreign_cause,
            has_delay,
            has_notice_rule,
            has_exception,
        )
    ):
        return None

    answer = (
        "وفقًا للقواعد العامة الواردة في القانون المدني المصري، "
        "يرتبط استحقاق التعويض عن عدم تنفيذ الالتزام بأكثر من قاعدة:\n\n"
        "**أولًا: استحالة التنفيذ أو التأخير**\n"
        "إذا استحال على المدين تنفيذ الالتزام عينًا، "
        "حُكم عليه بالتعويض عن عدم الوفاء، ما لم يثبت أن "
        "استحالة التنفيذ نشأت عن سبب أجنبي لا يد له فيه. "
        "ويسري حكم التعويض كذلك عند تأخر المدين في تنفيذ التزامه. "
        "[المادة رقم 215]\n\n"
        "**ثانيًا: إعذار المدين**\n"
        "الأصل أن التعويض لا يستحق إلا بعد إعذار المدين، "
        "ما لم ينص على غير ذلك. "
        "[المادة رقم 218]\n\n"
        "**الخلاصة:** يجب مراعاة سبب استحالة التنفيذ أو التأخير، "
        "وقاعدة إعذار المدين والاستثناء الوارد في المادة 218."
    )

    return answer, [article_215, article_218]




def validate_citations(answer: str, results: list[dict]) -> str:
    """Reject unknown citations and contradictory answer-plus-abstention output."""
    if not answer or not answer.strip():
        return "تعذر إنشاء إجابة."

    abstention = "المصادر المسترجعة لا تكفي لتقديم إجابة موثوقة عن هذا السؤال."

    if abstention in answer and len(answer.strip()) > len(abstention) + 15:
        return abstention

    allowed = {
        str(item.get("article_number")).translate(DIGITS_TO_ASCII)
        for item in results
        if item.get("article_number") is not None
    }

    cited = {
        number.translate(DIGITS_TO_ASCII)
        for pattern in (ARABIC_CITATION_RE, ENGLISH_CITATION_RE)
        for number in pattern.findall(answer)
    }

    if cited - allowed:
        return (
            "تعذر اعتماد الإجابة لأن النموذج ذكر أرقام مواد غير موجودة ضمن المصادر المسترجعة. "
            "يرجى إعادة البحث أو مراجعة النص القانوني الأصلي."
        )

    return answer.strip()


def generate_answer(question: str, state=None, top_k: int = 8) -> str:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("السؤال لا يمكن أن يكون فارغاً.")

    state = state if state is not None else get_retriever_state()

    results = retrieve_for_answer(
        question,
        state,
        top_k=top_k,
        candidate_k=50,
    )

    if is_undivided_inheritance_assets_query(question):
        return build_undivided_inheritance_assets_answer(state)

    if is_posthumous_division_query(question):
        return build_posthumous_division_answer(state)

    if is_article17_inheritance_law_query(question):
        grounded = build_article17_inheritance_answer(state)

        if grounded is not None:
            answer, evidence = grounded
            return validate_citations(answer, evidence)

        return "المصادر المسترجعة لا تكفي لتقديم إجابة موثوقة عن هذا السؤال."

    if is_general_inheritance_query(question):
        grounded = build_general_inheritance_answer(state)

        if grounded is not None:
            answer, evidence = grounded
            return validate_citations(answer, evidence)

        return "المصادر المسترجعة لا تكفي لتقديم إجابة موثوقة عن هذا السؤال."

    if is_comparative_contract_remedy_query(question):
        grounded_answer = build_contract_remedy_comparison_answer(results)

        if grounded_answer is not None:
            return validate_citations(grounded_answer, results)

        return "المصادر المسترجعة لا تكفي لتقديم إجابة موثوقة عن هذا السؤال."

    # Contractual compensation must be checked before
    # bilateral-contract impossibility.
    if is_contract_compensation_query(question):
        grounded = build_contract_compensation_answer(state, question)

        if grounded is not None:
            answer, evidence = grounded
            return validate_citations(answer, evidence)

        return "المصادر المسترجعة لا تكفي لتقديم إجابة موثوقة عن هذا السؤال."

    if is_bilateral_contract_impossibility_query(question):
        grounded = build_bilateral_impossibility_answer(state)

        if grounded is not None:
            answer, evidence = grounded
            return validate_citations(answer, evidence)

        return "المصادر المسترجعة لا تكفي لتقديم إجابة موثوقة عن هذا السؤال."

    if is_tort_liability_query(question):
        grounded = build_tort_liability_answer(state)

        if grounded is not None:
            answer, evidence = grounded
            return validate_citations(answer, evidence)

        return "المصادر المسترجعة لا تكفي لتقديم إجابة موثوقة عن هذا السؤال."

    if is_general_contract_rescission_query(question):
        grounded_answer = build_general_contract_rescission_answer(results)

        if grounded_answer is not None:
            return validate_citations(grounded_answer, results)

        return "المصادر المسترجعة لا تكفي لتقديم إجابة موثوقة عن هذا السؤال."

    if is_general_contract_nonperformance_query(question):
        grounded_answer = build_general_contract_remedy_answer(
            results,
            question,
        )

        if grounded_answer is not None:
            return validate_citations(grounded_answer, results)

        return "المصادر المسترجعة لا تكفي لتقديم إجابة موثوقة عن هذا السؤال."

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()

    if not api_key:
        raise RuntimeError(
            "مفتاح Groq غير مضبوط. انسخ .env.example إلى .env وأضف المفتاح محلياً."
        )

    if not results:
        return (
            "لم يتم العثور على نصوص قانونية مسترجعة مناسبة. "
            "لا يمكن تقديم إجابة موثوقة من النتائج الحالية."
        )

    context = build_context(results)

    if not context:
        return "المصادر المسترجعة لا تحتوي على نصوص قابلة للاستخدام."

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: install openai from requirements.txt."
        ) from exc

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )

    response = client.chat.completions.create(
        model=model_name,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"السؤال:\n{question}\n\nالمصادر:\n{context}\n\n"
                    "أجب من المصادر فقط. اربط كل نتيجة بالمادة التي يسندها نصها. "
                    "إذا لم تكفِ المصادر، أخرج جملة الاعتذار المحددة وحدها ولا تضف إجابة جزئية."
                ),
            },
        ],
    )

    answer = response.choices[0].message.content or ""

    return validate_citations(answer, results)


def main() -> None:
    from openai import APIError

    print("Egyptian Civil Code — Legal RAG\nاكتب exit للخروج")

    state = get_retriever_state()
    print(f"تم تحميل قاعدة البيانات: {state[1].count()} chunks")

    while True:
        try:
            question = input("\nاكتب سؤالك القانوني: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nتم إنهاء الجلسة.")
            break

        if question.lower() in {"exit", "quit"}:
            break

        if question:
            try:
                print("\n" + generate_answer(question, state))
            except (APIError, RuntimeError, ValueError, OSError) as exc:
                print(f"تعذر إكمال الطلب ({type(exc).__name__}): {exc}")


if __name__ == "__main__":
    main()
