# Multi-document investigation system (NLP exam, WS2026)

Analyses SEC filings, Wikipedia articles and PDFs about Tesla, Ford, General Motors, Rivian and Lucid. It links evidence across sources, separates real contradictions from period, entity and unit differences, and abstains when the corpus cannot answer.

## Setup (Windows, Python 3.13)

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python -m spacy download en_core_web_sm

## Run the app

    streamlit run app\app.py

Tabs: Ask (full pipeline), Compare retrieval (BM25 / dense / hybrid / router side by side), Upload (add a PDF, indexes update incrementally), Corpus (documents, metadata, extracted relations).

## Pipeline commands

| Step | Command |
|---|---|
| Download | python src/download_sec.py ; python src/download_wiki.py |
| Build corpus (incremental) | python -m src.ingestion.build_corpus |
| Chunk | python -m src.ingestion.chunker |
| Indexes (built on first search) | python -m src.retrieval.bm25 "query" ; python -m src.retrieval.dense "query" |
| Relations | python -m src.nlu.ner extract |
| One question | python -m src.nlu.investigate "your question" |
| Retrieval evaluation | python -m src.eval.run_retrieval --split dev (--split test --final runs the locked test set once) |
| Verifier evaluation | python -m src.eval.eval_verifier --split dev |
| NLI fine-tune | python -m src.nlu.finetune |
| Document classifier | python -m src.nlu.doc_classifier |
| Resource experiments | python -m src.eval.optimise |

## Layout

- src/ingestion: parsing, classifier, near-duplicates, chunking, periods
- src/retrieval: BM25 (from scratch), dense (FAISS), hybrid RRF, router, engine
- src/nlu: NER and relations, NLI fine-tune, document classifier, investigator (decomposition, contradiction check, verifier)
- src/eval: question set tools, retrieval and verifier evaluation, experiments
- evaluation/queries.jsonl: 74 questions with gold evidence; evaluation/results/: all result files; evaluation/experiments.md: experiment log
- data/raw and data/processed: the corpus (provenance in data/raw/manifest*.csv and pdf_sources.csv)

## Results (test split, 50 answerable questions, run once)

| Mode | recall@5 | recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| BM25 | 0.46 | 0.52 | 0.403 | 0.426 |
| Dense | 0.37 | 0.39 | 0.288 | 0.306 |
| Hybrid | 0.51 | 0.57 | 0.431 | 0.450 |
| Router | 0.55 | 0.65 | 0.483 | 0.506 |

Verifier on test: abstention F1 0.909 (5 of 6 unanswerable questions caught), accuracy 0.982 against 0.893 for always answering. NLI fine-tune: 0.827 to 0.993 on synthetic held-out pairs.

## Known limitations

- 65 of 67 answerable evaluation answers were checked by the student against the source text in one pass (no second annotator); the 7 unanswerable questions were not checked this way.
- NER and relation extraction were not evaluated against hand labels.
- The verifier's "supported" label was correct for only 22 of 41 answerable test questions.
- Dev numbers are optimistic (router fixes were found on dev questions).
- Chunk-size and context-length experiments were not run.

See the technical report for details and AI_USAGE.md for the AI declaration.


## Rebuilding the search indexes
The index files (*.faiss, *.pkl, *.npz) are not in the zip because of their size. The documents and chunks are included. To rebuild the indexes before running the app, run in this order:

    python -m src.ingestion.chunker
    python -m src.retrieval.bm25 warmup
    python -m src.retrieval.dense warmup

The BM25 step takes a few minutes. The dense step encodes all chunks and took about 35 minutes on our machine. Then start the app with: streamlit run app\app.py

## Architecture
Domain: financial intelligence. Pipeline: raw data (HTML, JSON, PDF) -> ingestion (parse, metadata, duplicates, chunks) -> indexes (BM25 from scratch, dense MiniLM + FAISS) -> router (company, period, type filters) -> search (BM25, dense, hybrid) -> investigation (question split, NLI contradiction check) -> verifier (supported, inference, conflicting evidence, missing information, uncertain) -> Streamlit app. There is no generative model; answers are evidence with a checked status. Details are in Technical_report section 16.
