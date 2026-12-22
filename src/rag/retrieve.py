import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DB_DIR = ROOT_DIR / "data" / "processed" / "chroma_db"
ACTIVE_COLLECTION_FILE = DB_DIR / "active_collection.json"

COLLECTION_NAME = "egyptian_civil_code"
MODEL_NAME = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

RRF_K = 60
DENSE_CANDIDATES = 100
DENSE_RRF_WEIGHT = 1.0
LEXICAL_RRF_WEIGHT = 5.0

# Conservative query expansion for recurring Egyptian Civil Code terminology.
# These are search terms only; source documents are never modified.
ARABIC_QUERY_EXPANSIONS = {
    "لم ينفذ": ("لم يوف", "عدم تنفيذ", "عدم الوفاء"),
    "لم ينفذ التزامه": ("لم يوف بالتزامه", "عدم الوفاء بالالتزام"),
    "الطرف الاخر": ("المتعاقد الاخر", "احد المتعاقدين"),
    "عقد ملزم للجانبين": ("العقود الملزمه للجانبين", "العقود التبادليه"),
    "فسخ العقد": ("فسخه", "فسخ", "تنفيذ العقد", "بعد اعذار المدين"),
    "الامتناع عن تنفيذ": ("يمتنع عن تنفيذ التزامه", "الالتزامات المتقابلة مستحقة الوفاء"),
    "الامتناع عن التنفيذ": ("يمتنع عن تنفيذ التزامه", "الالتزامات المتقابلة مستحقة الوفاء"),
    #"الفرق بين": ("فسخ العقد", "الامتناع عن تنفيذ الالتزام"),
    "التعويض": ("تعويض",),
}

ENGLISH_QUERY_EXPANSIONS = {
    "bilateral contract": "العقود الملزمة للجانبين",
    "reciprocal contract": "العقود الملزمة للجانبين",
    "fails to perform": "لم يوف بالتزامه عدم تنفيذ الالتزام",
    "failure to perform": "عدم الوفاء بالالتزام",
    "non performance": "عدم تنفيذ الالتزام",
    "remedies": "تنفيذ العقد فسخ العقد التعويض",
    "obligation": "الالتزام",
    "obligations": "الالتزامات",
    "contract": "العقد",
}


def normalize_arabic(text):
    text = text.lower()
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    text = (
        text.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
    )
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return normalize_arabic(text).split()


def expand_query(query):
    """Add conservative Arabic legal synonyms for lexical matching and bilingual terms.

    The original query remains unchanged for dense retrieval and answer generation.
    """
    normalized = normalize_arabic(query)
    additions = []

    for phrase, synonyms in ARABIC_QUERY_EXPANSIONS.items():
        if normalize_arabic(phrase) in normalized:
            additions.extend(synonyms)

    if not re.search(r"[\u0600-\u06FF]", query):
        english = normalized
        for phrase, arabic_terms in ENGLISH_QUERY_EXPANSIONS.items():
            if normalize_arabic(phrase) in english:
                additions.append(arabic_terms)

    return " ".join([query, *additions])


def fuse_rankings(dense_ranks, lexical_ranks):
    """Fuse dense and lexical ranks, giving lexical evidence extra weight.

    The corpus is Arabic-only and legal wording is often highly specific, so
    exact lexical matches should not be overwhelmed by semantically adjacent
    but legally different articles.
    """
    fused_scores = {}

    for chunk_id, rank in dense_ranks.items():
        fused_scores[chunk_id] = (
            fused_scores.get(chunk_id, 0.0)
            + DENSE_RRF_WEIGHT / (RRF_K + rank)
        )

    for chunk_id, rank in lexical_ranks.items():
        fused_scores[chunk_id] = (
            fused_scores.get(chunk_id, 0.0)
            + LEXICAL_RRF_WEIGHT / (RRF_K + rank)
        )

    return fused_scores



def build_retrieval_queries(query):
    """Create focused retrieval variants for known comparative legal questions."""
    normalized = normalize_arabic(query)
    queries = [query]

    comparative = any(
        term in normalized
        for term in ("الفرق بين", "قارن", "مقارنه", "ما الفرق")
    )

    contractual_liability = any(
        term in normalized
        for term in (
            "المسؤوليه العقديه",
            "المسئوليه العقديه",
        )
    )

    tort_liability = any(
        term in normalized
        for term in (
            "المسؤوليه التقصيريه",
            "المسئوليه التقصيريه",
            "الفعل الضار",
        )
    )

    if comparative and contractual_liability and tort_liability:
        queries.extend([
            "كل خطأ سبب ضررا للغير يلزم من ارتكبه بالتعويض",
            "المسؤولية عن الأعمال غير المشروعة والسبب الأجنبي",
            "العقد شريعة المتعاقدين ويجب تنفيذ العقد بحسن نية",
            "التعويض عن عدم الوفاء بالالتزام العقدي أو التأخر في تنفيذه",
            "إعذار المدين واستحقاق التعويض عن عدم تنفيذ الالتزام",
        ])

    rescission = any(
        term in normalized for term in ("فسخ", "الفسخ")
    )
    withholding = any(
        term in normalized
        for term in ("الامتناع", "يمتنع", "الامتناع عن التنفيذ")
    )

    if comparative and rescission and withholding:
        queries.extend([
            f"{query} فسخ العقد بعد اعذار المدين المطالبة بتنفيذ العقد التعويض",
            f"{query} الامتناع عن تنفيذ الالتزام الالتزامات المتقابلة مستحقة الوفاء",
        ])

    unique = []
    seen = set()

    for item in queries:
        key = normalize_arabic(item)
        if key and key not in seen:
            seen.add(key)
            unique.append(item)

    return unique


def is_comparative_contract_remedy_query(query):
    """Identify Arabic questions comparing rescission with withholding performance."""
    normalized = normalize_arabic(query)
    comparative = any(
        term in normalized
        for term in ("الفرق بين", "ما الفرق", "قارن", "مقارنه")
    )
    rescission = any(term in normalized for term in ("فسخ", "الفسخ"))
    withholding = any(
        term in normalized for term in ("الامتناع", "يمتنع", "الامتناع عن التنفيذ")
    )
    contract_context = any(
        term in normalized
        for term in ("العقد", "عقد", "التزام", "المتعاقد")
    )
    return comparative and rescission and withholding and contract_context


def is_general_contract_rescission_query(query):
    """Detect general questions about rescission for non-performance under Article 157.

    This deliberately targets the general Civil Code rule and excludes named
    special-contract contexts, comparative questions, and employment contracts.
    """
    normalized = normalize_arabic(query)

    if is_comparative_contract_remedy_query(query):
        return False

    special_contract_terms = (
        "عقد العمل",
        "عقد الايجار",
        "عقد التامين",
        "عقد البيع",
        "عقد المقاوله",
        "عقد الوكاله",
        "عقد الشركه",
    )
    if any(term in normalized for term in special_contract_terms):
        return False

    rescission_terms = (
        "شروط فسخ العقد",
        "شروط الفسخ",
        "متى يجوز فسخ العقد",
        "فسخ العقد وفقا للقانون المدني",
        "فسخ العقد في القانون المدني",
        "فسخ العقد طبقا للقانون المدني",
        "ما شروط فسخ العقد",
        "ما هي شروط فسخ العقد",
    )
    return any(term in normalized for term in rescission_terms)


def is_bilateral_contract_impossibility_query(query):
    """Detect impossibility questions expressly about bilateral contracts."""
    normalized = normalize_arabic(query)
    bilateral_contract = any(
        term in normalized
        for term in (
            "عقد ملزم للجانبين",
            "العقود الملزمه للجانبين",
            "الالتزامات المتقابله",
        )
    )
    impossibility = any(
        term in normalized
        for term in ("استحاله", "مستحيل", "غير ممكن")
    )
    return bilateral_contract and impossibility


def is_general_contract_nonperformance_query(query):
    """Detect broad non-performance questions about bilateral contracts."""
    normalized = normalize_arabic(query)
    bilateral_contract = any(
        term in normalized
        for term in ("عقد ملزم للجانبين", "العقود الملزمه للجانبين")
    )
    nonperformance = any(
        term in normalized
        for term in (
            "لم ينفذ",
            "عدم تنفيذ",
            "لم يوف",
            "عدم الوفاء",
            "اخل بالتزام",
            "اخلال بالتزام",
        )
    )
    return (
        bilateral_contract
        and nonperformance
        and not is_comparative_contract_remedy_query(query)
    )


def _combine_article_chunks(article, chunks):
    first_metadata = chunks[0][2]
    page_starts = [item[2].get("page_start") for item in chunks]
    page_ends = [item[2].get("page_end") for item in chunks]
    valid_starts = [page for page in page_starts if isinstance(page, (int, float))]
    valid_ends = [page for page in page_ends if isinstance(page, (int, float))]
    return {
        "article_number": article,
        "chunk_index": 0,
        "text": "\n".join(item[1] for item in chunks),
        "page_start": min(valid_starts) if valid_starts else first_metadata.get("page_start"),
        "page_end": max(valid_ends) if valid_ends else first_metadata.get("page_end"),
        "fusion_score": 0.0,
        "evidence_source": "verified_general_contract_wording",
    }


def find_general_contract_remedy_evidence(state):
    """Find general bilateral-contract provisions by operative wording, not rank."""
    documents, metadatas = state[2], state[3]
    grouped = defaultdict(list)
    for document, metadata in zip(documents, metadatas, strict=False):
        metadata = metadata or {}
        article = metadata.get("article_number")
        if article is not None:
            grouped[str(article)].append((metadata.get("chunk_index", 0), document, metadata))

    evidence = {}
    for article, chunks in grouped.items():
        chunks.sort(key=lambda item: item[0])
        normalized = normalize_arabic(" ".join(item[1] for item in chunks))
        if "العقود الملزمه للجانبين" not in normalized:
            continue
        if "يطالب بتنفيذ العقد او بفسخه" in normalized:
            evidence["rescission"] = _combine_article_chunks(article, chunks)
        if "يمتنع عن تنفيذ التزامه" in normalized:
            evidence["withholding"] = _combine_article_chunks(article, chunks)
        if (
            "استحاله تنفيذه" in normalized
            and "انقضت معه" in normalized
            and "المقابله" in normalized
            and "ينفسخ العقد من تلقاء نفسه" in normalized
        ):
            evidence["impossibility"] = _combine_article_chunks(article, chunks)
    return evidence


def retrieve_for_answer(query, state, top_k=8, candidate_k=50):
    """Retrieve and fuse focused query variants, then deduplicate by article."""
    queries = build_retrieval_queries(query)
    article_scores = {}
    article_best = {}

    for search_query in queries:
        candidates = retrieve(search_query, state, top_k=candidate_k)
        for rank, item in enumerate(candidates, start=1):
            article = item.get("article_number")
            if article is None:
                continue
            key = str(article)
            article_scores[key] = article_scores.get(key, 0.0) + 1.0 / (60 + rank)
            previous = article_best.get(key)
            if previous is None or item.get("fusion_score", 0.0) > previous.get("fusion_score", 0.0):
                article_best[key] = item

    ranked_articles = sorted(article_scores, key=article_scores.get, reverse=True)
    results = []

    comparative_query = is_comparative_contract_remedy_query(query)
    rescission_query = is_general_contract_rescission_query(query)
    general_remedy_query = is_general_contract_nonperformance_query(query)

    if comparative_query or rescission_query or general_remedy_query:
        evidence = find_general_contract_remedy_evidence(state)
        if rescission_query:
            evidence_keys = ["rescission"]
        else:
            evidence_keys = ["rescission", "withholding"]

        if "استحاله" in normalize_arabic(query):
            evidence_keys.append("impossibility")

        for evidence_key in evidence_keys:
            item = evidence.get(evidence_key)
            if item is not None:
                item = dict(item)
                item["answer_retrieval_score"] = 1.0
                results.append(item)

    included = {str(item.get("article_number")) for item in results}
    for article in ranked_articles:
        if article in included:
            continue
        item = dict(article_best[article])
        item["answer_retrieval_score"] = article_scores[article]
        results.append(item)
        included.add(article)
        if len(results) >= top_k:
            break
    return results[:top_k]


def load_retriever():
    if not DB_DIR.exists():
        raise FileNotFoundError(f"Vector database not found: {DB_DIR}")

    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Retrieval dependencies are missing. Install requirements.txt first."
        ) from exc

    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection_name = COLLECTION_NAME
    if ACTIVE_COLLECTION_FILE.exists():
        try:
            active_config = json.loads(ACTIVE_COLLECTION_FILE.read_text(encoding="utf-8"))
            configured_name = active_config.get("collection_name")
            if isinstance(configured_name, str) and configured_name.strip():
                collection_name = configured_name.strip()
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Cannot read active vector collection pointer: {ACTIVE_COLLECTION_FILE}"
            ) from exc

    try:
        collection = client.get_collection(name=collection_name)
    except Exception as exc:
        raise RuntimeError(
            f"Active vector collection '{collection_name}' is missing. Rebuild the vector store."
        ) from exc

    stored = collection.get(include=["documents", "metadatas"])
    documents = stored["documents"] or []
    metadatas = stored["metadatas"] or []
    ids = stored["ids"] or []

    if not documents:
        raise ValueError(f"Collection '{collection_name}' contains no documents.")

    document_tokens = [tokenize(document) for document in documents]
    document_frequency = Counter()
    for tokens in document_tokens:
        document_frequency.update(set(tokens))

    total_token_count = sum(len(tokens) for tokens in document_tokens)
    average_document_length = (
        total_token_count / len(document_tokens) if document_tokens else 0.0
    )

    print(f"Loaded {len(documents)} chunks from collection '{collection_name}'.")
    return (
        model,
        collection,
        documents,
        metadatas,
        ids,
        document_tokens,
        document_frequency,
        average_document_length,
    )


def retrieve(query, state, top_k=5):
    (
        model,
        collection,
        documents,
        metadatas,
        ids,
        document_tokens,
        document_frequency,
        average_document_length,
    ) = state

    if not isinstance(query, str) or not query.strip() or top_k <= 0:
        return []

    collection_count = collection.count()
    if collection_count == 0:
        return []

    expanded_query = expand_query(query)
    query_tokens = set(tokenize(expanded_query))
    if not query_tokens:
        return []

    query_embedding = model.encode(query, normalize_embeddings=True).tolist()
    dense = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(DENSE_CANDIDATES, collection_count),
        include=["metadatas", "distances"],
    )
    dense_ids = dense["ids"][0] if dense["ids"] else []
    dense_ranks = {
        chunk_id: rank for rank, chunk_id in enumerate(dense_ids, start=1)
    }

    total_docs = len(documents)
    k1 = 1.5
    b = 0.75
    lexical_scores = []

    for index, tokens in enumerate(document_tokens):
        if not tokens:
            continue
        term_counts = Counter(tokens)
        doc_length = len(tokens)
        score = 0.0
        for token in query_tokens:
            tf = term_counts.get(token, 0)
            if tf == 0:
                continue
            df = document_frequency.get(token, 0)
            idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
            length_normalization = (
                k1 * (1 - b + b * doc_length / max(average_document_length, 1))
            )
            denominator = tf + length_normalization
            score += idf * tf * (k1 + 1) / denominator
        if score > 0:
            lexical_scores.append((ids[index], score))

    lexical_scores.sort(key=lambda item: item[1], reverse=True)
    lexical_ranks = {
        chunk_id: rank
        for rank, (chunk_id, _) in enumerate(lexical_scores, start=1)
    }
    fused_scores = fuse_rankings(dense_ranks, lexical_ranks)

    id_to_index = {chunk_id: index for index, chunk_id in enumerate(ids)}
    ranked_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)[:top_k]
    results = []

    for chunk_id in ranked_ids:
        index = id_to_index.get(chunk_id)
        if index is None:
            continue
        metadata = metadatas[index] or {}
        results.append({
            "article_number": metadata.get("article_number", "Unknown"),
            "chunk_index": metadata.get("chunk_index", 0),
            "text": documents[index],
            "fusion_score": fused_scores[chunk_id],
            "page_start": metadata.get("page_start"),
            "page_end": metadata.get("page_end"),
        })
    return results


def main():
    print("Loading retriever...")
    state = load_retriever()
    collection = state[1]
    print(f"Collection contains {collection.count()} chunks.")
    print("Hybrid retrieval is ready.")

    while True:
        try:
            query = input("\nاكتب سؤالك عن القانون (أو exit للخروج): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting...")
            break
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        results = retrieve(query, state, top_k=50)
        print("\n========== HYBRID RETRIEVAL RESULTS ==========")
        print(f"Query: {query}")
        print(f"Results: {len(results)}")
        for rank, result in enumerate(results, start=1):
            print(f"\n--- Result {rank} ---")
            print(f"Article number: {result['article_number']}")
            print(f"Chunk: {result['chunk_index']}")
            print(f"Fusion score: {result['fusion_score']:.5f}")
            if result["page_start"] is not None:
                print(f"Page start: {result['page_start']}")
            if result["page_end"] is not None:
                print(f"Page end: {result['page_end']}")
            print(f"Text:\n{result['text']}")


if __name__ == "__main__":
    main()
