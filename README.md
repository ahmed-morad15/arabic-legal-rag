# Arabic Legal RAG — Egyptian Civil Code

An Arabic-first retrieval-augmented generation (RAG) application for searching the supplied Egyptian Civil Code PDF. Users can submit Arabic or English questions, but the currently indexed corpus contains Arabic text only. Answers are generated using retrieved legal passages and include article references where supported.

This project is a research and information tool, **not legal advice**.

## Current status and limitations

- PDF extraction, text cleaning, and article segmentation scripts are available under `src/ingestion/`.
- The vector-store builder reads `data/interim/articles.json` and rejects duplicate article numbers, invalid numbers, and empty article text before indexing.
- Article-label normalization handles recognized first-line labels, including reversed or mis-parenthesized extracted labels, without changing the remaining article body.
- Ingestion preserves Arabic legal clauses, repeal notices, and structural headings. It also removes Latin-script fragments from mixed lines to reduce English translation text leaking into Arabic articles. OCR errors may still remain.
- The current extracted corpus contains 1,093 unique, non-empty article records with no duplicate article numbers.
- The absent article-number ranges (54–80 and 389–417) correspond to repealed provisions not included in the supplied source version; they are not automatically treated as extraction failures.
- The retrieval benchmark currently contains 12 Arabic questions. Expected article headings were cross-checked against the supplied bilingual PDF pages recorded in `configs/evaluation_questions.json`. The benchmark is still small, and question-to-article relevance should receive legal-domain review before making quality claims.
- Citation validation supports Arabic `[المادة رقم X]` and English `[Article X]` citations. It rejects article numbers that are absent from the retrieved results, but cannot independently prove that every cited passage legally supports every statement.
- The vector database is generated locally and is not committed to source control. Build it before starting the API or command-line application.

## Requirements

- Python 3.11 or 3.12.
- Node.js 22.x and npm for the frontend application.
- A Groq API key for answer generation.
- Retrieval-only evaluation does not require a Groq API key.
- Internet access on first run to download the multilingual embedding model.
- The source PDF must be available at `data/raw/Egyptian Civil Code.pdf`.

## Setup (Windows PowerShell)

Run these commands from the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Open `.env` and set your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

`GROQ_MODEL` is optional and defaults to `openai/gpt-oss-20b`.

Never commit or share `.env` or API keys.

## Data pipeline

Run the following commands from the project root, in order:

```powershell
python -m ingestion.extract_pdf
python -m ingestion.clean_blocks
python -m ingestion.detect_articles
python -m ingestion.validate_articles
python -m rag.build_vector_store
```

The pipeline performs the following steps:

1. Extracts text blocks and page information from the source PDF.
2. Cleans the extracted blocks.
3. Detects article boundaries and creates article records.
4. Validates article records and generates quality reports.
5. Builds the local ChromaDB vector store.

Review the generated extraction and article quality reports. OCR-sensitive legal text should be checked against the supplied PDF, particularly before treating the corpus as an authoritative legal source.

The vector-store builder creates a new versioned collection, verifies its indexed chunk count, and updates `data/processed/chroma_db/active_collection.json` only after a successful build. Previous collections are preserved if a build fails, so an unsuccessful build does not replace the active collection.

Keep the original PDF and generated source JSON files backed up.

## Run the command-line application

After building the vector store and configuring `.env`, run:

```powershell
python -m rag.answer
```

Enter a legal question when prompted. Type `exit` or `quit` to close the application.

## Run the API

Start the API from the project root:

```powershell
uvicorn api.main:app --app-dir src --host 127.0.0.1 --port 8000
```

Available endpoints:

- Health: `GET http://127.0.0.1:8000/health`
- Readiness: `GET http://127.0.0.1:8000/ready`
- Ask a question: `POST http://127.0.0.1:8000/ask`

Example request body:

```json
{
  "question": "ما شروط فسخ العقد عند عدم تنفيذ أحد المتعاقدين لالتزامه؟"
}
```

Interactive API documentation:

`http://127.0.0.1:8000/docs`

The API requires a successfully built vector database. Answer generation also requires a valid Groq API key.

## Run the Frontend

The frontend is a React and TypeScript application located in the `frontend/` directory.

Requirements:

- Node.js 22.x.
- npm.

Install dependencies:

```powershell
cd frontend
npm install
```

Start the development server:

```powershell
npm run dev
```

Open the application:

`http://localhost:8080`

The frontend uses the following default API URL:

`http://127.0.0.1:8000`

Make sure the backend API is running before submitting questions.

### Connection status

- The frontend checks the API connection once when the application loads.
- Users can manually check the connection using the connection-check button.
- Automatic periodic connection polling is disabled.
- The connection status indicates whether the API is reachable and ready to process requests.

## Tests and evaluation

Run the article validation, benchmark validation, automated tests, and lint checks:

```powershell
python -m ingestion.validate_articles
python scripts/validate_benchmark.py
pytest -q
ruff check src tests scripts
```

The current test suite covers the RAG components, retrieval helpers, API endpoints, and vector-store building.

After building the vector store, run retrieval evaluation:

```powershell
python -m evaluation.evaluate_retrieval
python -m scripts.audit_retrieval_channels
```

The current evaluation reports:

- Recall@5
- Recall@10
- MRR@10

The 12-question Arabic evaluation set is an initial baseline, not a production-grade benchmark. Further evaluation should include questions from different legal chapters, multi-article questions, unanswerable questions, paraphrases, and OCR-sensitive cases.

Retrieval labels are provisional until their expected article numbers and relevant passages have been reviewed by a legal-domain expert.

## Language support

- The supplied source PDF contains Arabic and English text.
- The currently indexed corpus contains Arabic text only.
- Arabic questions are supported by the current retrieval pipeline.
- English questions receive limited Arabic lexical expansion for common legal terms. This does not provide full English-language retrieval.
- English-only evaluation cases are reported as `SKIPPED` until verified English text and corresponding relevance labels are indexed.
- Skipped evaluation cases must not be interpreted as successful retrieval.
- Arabic query expansion changes search terms only; it does not modify the legal source text stored in the vector database.

## Reproducibility and data versioning

The source PDF is tracked with DVC. Its pointer file is committed to Git, while the actual PDF is stored in a separate DVC remote.

DVC pointer:

`data/raw/Egyptian Civil Code.pdf.dvc`

### Install DVC

Install the project with the data dependencies:

```powershell
python -m pip install -e ".[data]"
```

### Retrieve the source PDF

After cloning the repository, configure access to the project's DVC remote, then run:

```powershell
dvc pull
```

This downloads the versioned source PDF into `data/raw/`.

The project uses a Google Drive DVC remote. Access to the remote requires appropriate authentication and permissions. Do not commit OAuth credentials, tokens, or local DVC configuration files.

### Update versioned data

After changing the source PDF:

```powershell
dvc add "data/raw/Egyptian Civil Code.pdf"
dvc push
```

Commit the updated DVC pointer file to Git along with the related code or documentation changes.

The generated ChromaDB directory is not tracked by Git or DVC and must be rebuilt locally using the data pipeline.

### Files excluded from source control

Do not commit:

- API keys or `.env` files.
- OAuth client secrets or access tokens.
- `.dvc/config.local`.
- Python virtual environments and caches.
- Generated ChromaDB files.
- Other local or temporary artifacts.

Keep the source PDF checksum and provenance information, and document any manual corrections to extracted legal text.

## Production-readiness checklist

The following items are additional work to consider before exposing the application publicly:

- [ ] Complete legal-domain review of extracted text and article references, especially OCR-sensitive passages.
- [x] Cross-check the 12 benchmark article headings against the supplied PDF pages listed in `configs/evaluation_questions.json`.
- [ ] Expand retrieval and answer evaluation beyond the initial 12 questions.
- [ ] Measure answer faithfulness, abstention quality, and citation correctness using reviewed evaluation data.
- [ ] Establish an abstention threshold based on measured validation results; do not infer confidence from RRF scores alone.
- [ ] Add request limits and appropriate API authentication/rate limiting before public deployment.
- [ ] Review structured logging and operational monitoring for deployment.
- [ ] Add frontend error handling and connection-state monitoring for deployment.
- [ ] Configure the frontend API URL through environment variables before deployment.
- [x] Configure and test a DVC remote; the source PDF was successfully pushed to Google Drive.
- [ ] Run the project in a clean Python 3.11/3.12 environment and document the results.

## Retrieval evaluation notes

- The current indexed source is Arabic text.
- English query expansion is limited and does not replace indexing the English source text.
- English-only evaluation cases are skipped until a verified bilingual corpus and English relevance labels are available.
- Arabic query expansion changes retrieval terms only; it does not alter the source text stored in ChromaDB.
- Retrieval labels are provisional until expected article numbers and relevant passages are checked against the supplied PDF.
- The supplied PDF labels the relevant provision on page 18 as Arabic المادة ١٥٧ and English Article 157. PDF text extraction may display Arabic digits in reversed order because of text direction, so article headings should be checked against the PDF and article context when auditing extraction results.