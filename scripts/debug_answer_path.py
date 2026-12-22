import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from rag import answer, retrieve

question = "ما شروط فسخ العقد وفقًا للقانون المدني المصري؟"

print("=" * 70)
print("IMPORTED FILES")
print("=" * 70)
print("RETRIEVE:", retrieve.__file__)
print("ANSWER:", answer.__file__)

state = answer.get_retriever_state()

print("\n" + "=" * 70)
print("1. QUERY DETECTION")
print("=" * 70)
print(
    "is_general_contract_rescission_query:",
    retrieve.is_general_contract_rescission_query(question),
)

print("\n" + "=" * 70)
print("2. DIRECT ARTICLE EVIDENCE")
print("=" * 70)
evidence = retrieve.find_general_contract_remedy_evidence(state)
print("Evidence:", evidence)

print("\n" + "=" * 70)
print("3. ANSWER RETRIEVAL")
print("=" * 70)
results = retrieve.retrieve_for_answer(
    question,
    state,
    top_k=8,
    candidate_k=50,
)

for index, item in enumerate(results, start=1):
    print(f"\n--- Result {index} ---")
    print("Article:", item.get("article_number"))
    print("Evidence source:", item.get("evidence_source"))
    print("Text:", item.get("text", "")[:1000])

print("\n" + "=" * 70)
print("4. ARTICLE 157 ANSWER BUILDER")
print("=" * 70)
print(answer.build_general_contract_rescission_answer(results))

print("\n" + "=" * 70)
print("5. FINAL ANSWER")
print("=" * 70)
print(answer.generate_answer(question, state))
