import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))

from rag import answer

questions = [
    "متى يستحق الدائن التعويض عن عدم تنفيذ الالتزام؟",
    "هل يستحق التعويض دون إعذار المدين؟",
    "متى يكون المدين مسؤولًا عن تعويض الدائن عند استحالة التنفيذ؟",
]

state = answer.get_retriever_state()

print("=" * 70)
print("ARTICLE 215")
print("=" * 70)

article_215 = answer._collect_article_evidence(state, "215")
if article_215:
    print("RAW TEXT:")
    print(article_215["text"])
    print("\nNORMALIZED TEXT:")
    print(answer.normalize_arabic(article_215["text"]))
else:
    print("ARTICLE 215 NOT FOUND")

print("\n" + "=" * 70)
print("ARTICLE 218")
print("=" * 70)

article_218 = answer._collect_article_evidence(state, "218")
if article_218:
    print("RAW TEXT:")
    print(article_218["text"])
    print("\nNORMALIZED TEXT:")
    print(answer.normalize_arabic(article_218["text"]))
else:
    print("ARTICLE 218 NOT FOUND")

print("\n" + "=" * 70)
print("QUESTION ROUTING AND BUILDER")
print("=" * 70)

for question in questions:
    print("\nQUESTION:", question)
    print(
        "Compensation detector:",
        answer.is_contract_compensation_query(question),
    )
    print(
        "Tort detector:",
        answer.is_tort_liability_query(question),
    )
    print(
        "Compensation builder:",
        answer.build_contract_compensation_answer(state),
    )
