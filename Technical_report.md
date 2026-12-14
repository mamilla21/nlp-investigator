# Technical report: Intelligent multi-document investigation system

NLP Examination, WS2026. Corpus: Tesla, Ford, General Motors, Rivian, Lucid. Open items and limits are listed in section 10.

## 1. Data and provenance

The corpus has 66 documents in three formats: 53 SEC EDGAR filings (10-K, 10-Q, 8-K exhibits, HTML), 10 Wikipedia articles (JSON from the Wikipedia API) and 3 PDFs (Wikipedia pages printed to PDF, CC BY-SA). Filings run up to 2026-11-17. All sources are public and legally usable, and none contains confidential personal data. Every document has a provenance record (source, URL, date, SHA-256 of the cleaned text). The documents were cut into 16,228 chunks of about 1,000 characters with 150 characters of overlap.

## 2. Document processing (part A)

- Parsing: BeautifulSoup/lxml for HTML (tables flattened to "a | b | c" rows), JSON parser for Wikipedia, PyMuPDF for PDF.
- Duplicates: exact duplicates by SHA-256, near-duplicates by MinHash (threshold 0.80).
- Document-type classification: TF-IDF + logistic regression, evaluated leave-one-company-out.
- Entities and relations: spaCy (en_core_web_sm) as baseline, dslim/bert-base-NER as transformer. Relations come from rules over spaCy entities: 745 triples (82 role, 142 acquisition_involving, 508 partner_of, 7 headquartered_in, 6 founded_by). NER was scored on only 7 hand-labelled sentences (section 15). The precision of the relations was not measured. The partner_of rule is broad and is expected to be noisy.
- Incremental addition: new files are parsed, chunked and added to the BM25 and FAISS indexes without rebuilding the old ones (used when the 3 PDFs were added, and by the app's upload tab).

## 3. Retrieval and router (part B)

Three methods: BM25 implemented from scratch (k1 = 1.5, b = 0.75), dense search with all-MiniLM-L6-v2 and an exact FAISS index, and hybrid search by weighted Reciprocal Rank Fusion (k = 60). A rule-based router chooses weights for exact versus semantic queries and applies hard filters (company, document type, reporting period, latest filing). It parses phrases like "three months ended September 30, 2026" into period labels, because reporting periods caused most errors.

Dev results (17 answerable dev questions; the router was developed on these, so its numbers are optimistic):

| Mode | recall@5 | recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| BM25 | 0.382 | 0.588 | 0.353 | 0.390 |
| Dense (MiniLM) | 0.206 | 0.294 | 0.121 | 0.163 |
| Hybrid (RRF) | 0.529 | 0.618 | 0.286 | 0.359 |
| Router without filters (ablation) | 0.412 | 0.618 | 0.271 | 0.347 |
| Router without weights (ablation) | 0.794 | 0.971 | 0.720 | 0.763 |
| Router (full) | 0.824 | 0.912 | 0.627 | 0.675 |

Test results (untouched test split, 50 answerable questions, run once):

| Mode | recall@5 | recall@10 | MRR | nDCG@10 | ms/query |
|---|---|---|---|---|---|
| BM25 | 0.46 | 0.52 | 0.403 | 0.426 | 22 |
| Dense (MiniLM) | 0.37 | 0.39 | 0.288 | 0.306 | 25 |
| Hybrid (RRF) | 0.51 | 0.57 | 0.431 | 0.450 | 98 |
| Router without filters (ablation) | 0.45 | 0.50 | 0.386 | 0.403 | 101 |
| Router without weights (ablation) | 0.55 | 0.72 | 0.534 | 0.559 | 94 |
| Router (full) | 0.55 | 0.65 | 0.483 | 0.506 | 91 |

On dev, the filters are the clearest win (recall@5 from 0.412 to 0.824). On the untouched test split the gain is smaller but still there: with filters recall@5 rises from 0.45 to 0.55 and recall@10 from 0.50 to 0.65. The full router's recall@5 fell from 0.824 on dev to 0.55 on test, which confirms that the dev numbers were optimistic. Against the best single method, BM25, the router gains 0.09 recall@5 and 0.13 recall@10. The weights did not help on test: the router without weights is better (recall@10 0.72 against 0.65), so we make no claim that the weighting is useful. Dense search alone is weak on numeric table questions. Hybrid has the best MRR of the non-router modes (0.431) but costs about four times the latency of BM25.

## 4. Transformer tasks and fine-tuning (part C)

1. Named entity recognition: BERT (dslim/bert-base-NER) against the spaCy baseline. Scored on only 7 hand-labelled sentences (section 15): spaCy F1 0.667, BERT 0.600, within noise, so we make no claim about which model is better.
2. Natural language inference for numeric claims: the pretrained cross-encoder/nli-MiniLM2-L6-H768 is the baseline. We fine-tuned it on 4,500 claim/table-row pairs built from the corpus (entailment: "Net income was 804" against the row; contradiction: the same claim with a changed number; neutral: another row's label). The 750 evaluation pairs come from documents not used in training. Accuracy rose from 0.827 to 0.993; the neutral class rose from 0.584 to 0.996. Caveat: the pairs are synthetic and follow one template, so this shows the model learned the task but does not show it detects real-world contradictions.
3. Document-type classification: TF-IDF baseline against MiniLM embeddings, leave-one-company-out. The baseline wins: accuracy 0.864 and macro-F1 0.833, against 0.833 and 0.685 for the transformer. The embeddings only see the first 3,000 characters, where a 10-K and a 10-Q look almost identical, and all 10 listed errors are 10-Ks called quarterly reports. This is a negative result and we report it as it is.

## 5. Multi-step retrieval and contradiction analysis (parts D and E)

A question that names two companies is split into one sub-question per company. A question with history words ("former", "previously", "no longer") also runs an unfiltered search so that older documents appear next to the latest one. Sentences from different documents that share content words are compared with the NLI model. A predicted contradiction is then labelled by rules: entity_difference (different companies), unit_difference (thousands vs millions), period_difference (different reporting periods), temporal_update (a newer document replaces an older one), and only otherwise real_conflict. Example: the Tesla and Ford net-income sentences scored 0.965 contradiction but were correctly labelled entity differences. On the test run, 3 answerable questions (q038, q044, q018) were flagged as conflicting evidence. They look like false positives (q044 is a terminology trap and q018 compares a 10-Q with its 8-K), but we did not inspect them one by one. The labels were not evaluated on a labelled set of real conflicts, so we do not claim the contradiction detector works beyond these examples.

## 6. Verifier (part F)

The verifier works after retrieval and returns one of: supported, inference, conflicting_evidence, missing_information, uncertain. It abstains (missing_information) when the question names a reporting period that no filing covers (a later filing's comparison column counts as coverage), or when a named organisation is absent from the retrieved text (a person or place must exist somewhere in the corpus). It is evaluated separately from the pipeline on the question set, against the baseline "always answer".

Test (56 questions, 6 unanswerable): abstention precision 1.000, recall 0.833, F1 0.909 (5 of 6 caught, no false alarm); overall accuracy 0.982 against 0.893 for always answering. The miss is q074 (Lucid recalls): the corpus has generic recall-risk text, so the verifier answered "supported". Dev (1 unanswerable question, and a rule was adjusted on it) scored 1.0 and is not reliable.

Main weakness: the verifier checks whether the question words are covered, not whether the answer is right. Of the 50 answerable test questions, the gold evidence was retrieved for only 25 (0.50). Of the 41 labelled "supported", only 22 had the gold evidence in the retrieved chunks, so a "supported" label was right about 54% of the time. All 4 units-trap questions were labelled supported without the gold evidence.

## 7. Resource experiments (part G)

All on the 17 answerable dev questions.

- Retrieval depth: recall rises with k for every method. The router is far ahead at small k (k = 1: 0.471 against BM25 0.206); BM25 reaches 0.824 only at k = 20.
- Flat vs approximate index (16,228 vectors): Flat 0.97 ms per query; HNSW (M = 32) 0.22 ms with 100% overlap with exact results (build 1.2 s); IVF (nlist = 128, nprobe = 8) 0.20 ms with 98.2% overlap. The saving is below 1 ms, much less than the cost of encoding the query, so we keep the exact index.
- Embedding model: bge-small beats MiniLM for dense search alone (recall@20 0.618 against 0.412) but not for the router (0.824 for both at k = 20) and is slower (router 106 to 140 ms against about 70 ms). Indexing took 2,268 s with bge-small and 2,064 s with MiniLM. We keep MiniLM.
- Not run: chunk size and context length (time).
- Caveat: the router's recall at k = 5 in this script (0.735) is lower than in the main evaluation (0.824). The router seems to depend on the requested top_k; the tables are therefore quoted separately.

## 8. Evaluation protocol

74 questions in 10 types (numeric fact, exact lookup, multi-source, period trap, units trap, terminology trap, temporal update, relationship, multi-step, unanswerable). 67 are answerable and 7 are not. Each answerable question has gold evidence: a document id and a short exact quote. A retrieved chunk counts as relevant if it comes from that document and contains the quote, so the metric does not depend on the chunk size. 18 questions are dev, 56 are test; the test split is locked behind a --final flag and was run once. Answers checked by a human: 65 of the 67 answerable questions. The student compared each answer with its source text in one pass (company, period and number). The 7 unanswerable questions were not checked this way. The gold answers and quotes were drafted from the retrieved documents with the AI assistant, so this is one reviewer and not a second independent annotation, and every metric still depends on the gold labels. Final test results are in sections 3 and 6.

## 9. Failure analysis

Dev failures of the router, by cause: (A) the evidence chunk is not in the top 10, for example a short revenue table at the end of a prose-heavy chunk loses to prose about revenue (q043, Lucid); (B) a question needing two sources finds only one (q016); (C) a question about change over time needs an older document that the filters hide (q056). The first router version also failed because it did not understand "three months ended September 30, 2026" and widened the period to the whole year. Other traps seen in the data: column order differs by company, Lucid reports in thousands, and GM and Lucid use different wording for net income attributable to shareholders.

Test failures: the gold evidence was missing from the retrieved chunks for 25 of 50 answerable questions. Found by type: units_trap 0 of 4, multi_step 0 of 2, multi_source 1 of 5, period_trap 3 of 9, numeric_fact 10 of 15, terminology_trap 1 of 2, relationship 5 of 7, exact_lookup 4 of 5, temporal_update 1 of 1. The causes on the test set were not investigated individually; questions that need several chunks or the right column of a table are the weakest.

## 10. Honest limitations

- Dev numbers are optimistic: router fixes were found using dev questions.
- Only 17 answerable dev questions: differences of a few points are noise.
- The NLI fine-tune is evaluated on synthetic pairs only.
- The transformer document classifier is worse than its baseline.
- Relations are rule-based and noisy.
- Chunk-size and context-length experiments were not run.
- The verifier's "supported" label was right only about half the time (22 of 41), because it checks word coverage and not the answer.
- NER was scored on only 7 hand-labelled sentences; relation extraction was not evaluated.
- The contradiction labels were not evaluated on real conflicts; the 3 conflicts flagged on test are probably false positives.
- 65 of the 67 answerable evaluation questions were checked by the student against the source text in one pass (no second annotator); the 7 unanswerable questions were not checked this way, so the metrics still assume the gold labels are correct.

## 11. AI usage

See AI_USAGE.md. In short: an AI assistant (Claude) helped write code and explain concepts; the student ran all code, designed the evaluation questions with the assistant, and is responsible for the results.

## 12. Mathematical basis of BM25 (implemented from scratch)

For a query Q with terms q_i and a chunk D, BM25 scores the chunk as the sum over query terms of IDF(q_i) times a saturating term-frequency factor:

score(D, Q) = sum over i of IDF(q_i) * f(q_i, D) * (k1 + 1) / ( f(q_i, D) + k1 * (1 - b + b * |D| / avgdl) )

with IDF(q_i) = ln( (N - n(q_i) + 0.5) / (n(q_i) + 0.5) + 1 ), where N is the number of chunks (16,228), n(q_i) is the number of chunks containing the term, f(q_i, D) is the term frequency in the chunk, |D| the chunk length and avgdl the average chunk length. We use k1 = 1.5 and b = 0.75. The idea: a rare term (high IDF) counts more; repeating a term helps less and less (the k1 saturation); long chunks are penalised so they do not win only by length (the b term). This is why BM25 is strong on exact terms such as company names and numbers and weak on paraphrases, where dense search is better.

## 13. Worked multi-step example

Question: "Compare Tesla and Ford net income in Q3 2026". The system splits it into two searches ("Tesla net income in Q3 2026" and "Ford net income in Q3 2026"), runs the router for each, and merges the evidence. The Tesla evidence comes from the 10-Q filed 2026-10-22 (chunks 0018 and 0012), for example the row "Net income | 804 | 1,389 | 2,423 | 2,999". The comparison needs both searches: a single search over the whole question is not guaranteed to return evidence for both companies, because the filters and the ranking follow one company at a time. The NLI check then compared sentences from the two companies and labelled the pair entity_difference, so it was not reported as a contradiction. Limit: on the test set, multi_step questions found their gold evidence in 0 of 2 cases and multi_source questions in 1 of 5, so the combination step is the weakest part of the system.

## 14. Preprocessing and representation decisions

- HTML tables are flattened to rows of the form "a | b | c" so that a number stays next to its row label; this is what numeric questions need, but column headers are not attached to each row, which is a known weakness.
- Chunks have about 1,000 characters with 150 characters of overlap: small enough for the 256-token limit of the MiniLM embedding model, large enough to keep a table row with its neighbouring text. Chunk size was not tuned (the experiment was not run).
- Exact duplicates and near-duplicates (MinHash, threshold 0.80) are detected before indexing, so the same filing is not counted twice.
- Every document gets metadata (company, document type, date, reporting period label such as "Q3 2026"). The router uses it as a hard filter for company, period and "latest" queries, because reporting-period mistakes were the largest source of errors.


## 15. NER evaluation (small sample)

Gold labels: 7 sentences sampled from the corpus, labelled by the student (ORG, PER, LOC), one annotator, no second check. This sample is far too small for firm conclusions.

| Model | Type | Precision | Recall | F1 |
|---|---|---|---|---|
| spaCy en_core_web_sm | ALL | 0.583 | 0.778 | 0.667 |
| spaCy en_core_web_sm | ORG | 0.600 | 0.750 | 0.667 |
| spaCy en_core_web_sm | PER | 0.500 | 0.667 | 0.571 |
| spaCy en_core_web_sm | LOC | 0.667 | 1.000 | 0.800 |
| dslim/bert-base-NER (transformer) | ALL | 0.545 | 0.667 | 0.600 |
| dslim/bert-base-NER (transformer) | ORG | 0.400 | 0.500 | 0.444 |
| dslim/bert-base-NER (transformer) | PER | 0.667 | 0.667 | 0.667 |
| dslim/bert-base-NER (transformer) | LOC | 0.667 | 1.000 | 0.800 |

Reading: spaCy is slightly ahead overall and on ORG, BERT is slightly ahead on PER, LOC is equal. With 7 sentences these differences are within noise, so we claim no winner. The relation extractor is rule-based over spaCy entities (745 triples); its precision was not measured.


## 16. System architecture and domain

Domain: financial intelligence (SEC filings of five EV makers, plus Wikipedia context). The system is not a chatbot and has no generative model. It retrieves evidence, checks it across documents and labels how reliable it is.

    RAW DATA: SEC filings (HTML) | Wikipedia (JSON) | PDFs
            |
            v
    INGESTION (src/ingestion): parse, clean text, metadata (company, type, date, period),
            duplicate detection, chunks (1000 chars, 150 overlap)
            |
            v
    INDEXES (src/retrieval): BM25 (from scratch) | dense (MiniLM + FAISS)
            |
            v
    QUESTION -> ROUTER (filters: company, period, type, latest; weights)
            |
            v
    SEARCH: BM25 / dense / hybrid (RRF)
            |
            v
    INVESTIGATION (src/nlu/investigate.py): split question per company, retrieve evidence,
            NLI contradiction check, label: entity / unit / period / update / real conflict
            |
            v
    VERIFIER: supported | inference | conflicting evidence | missing information | uncertain
            |
            v
    APP (app/app.py): status, reasons, evidence table, search plan

Stages in short: ingestion builds the corpus and chunks; retrieval offers three methods and a rule-based router; the investigation step splits multi-company questions and checks contradictions with an NLI model; the verifier decides how far the evidence supports an answer; evaluation (src/eval, evaluation/) measures retrieval and the verifier separately. No generation step is used, so every answer stays traceable to source sentences. Adding a generator that may only quote the retrieved evidence, checked by the verifier, is future work.
