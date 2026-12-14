# AI usage declaration

## Tools used
- Claude (Anthropic), used as a chat assistant and coding assistant throughout the project.
- No AI model was used inside the submitted system to write answers. The system itself uses only encoder models (MiniLM embeddings, dslim/bert-base-NER, a MiniLM NLI cross-encoder) and rules.

## What the AI helped with
- Planning the architecture: ingestion, retrieval, router, verifier, evaluation.
- Writing the Python code (parsers, chunker, BM25, hybrid fusion, router, NER and relation rules, investigation pipeline, verifier, fine-tuning script, evaluation scripts, Streamlit app).
- Explaining concepts (BM25, Reciprocal Rank Fusion, NLI, FAISS index types) and drafting the report text.
- Drafting the 74 evaluation questions and their gold quotes from retrieved documents.

## Significant prompts (summarised)
- "Build a pipeline that parses SEC filings, Wikipedia JSON and PDFs into a corpus with provenance."
- "Implement BM25 from scratch and a hybrid search with Reciprocal Rank Fusion."
- "Add a router that filters by company, reporting period, document type and latest filing."
- "Fine-tune an NLI model on claim and table-row pairs and compare it with the pretrained baseline."
- "Write a verifier with five statuses and evaluate it separately from the pipeline."
- "Write an evaluation set with gold evidence and run the test split only once."

## Generated solutions and my modifications
- The student ran all code, fixed environment and path errors, and chose the final settings.
- Router rules were changed several times after failures on the development questions (for example, parsing "three months ended September 30, 2026" into a period label). Because of this, development results are optimistic and the test results are the ones to trust.
- The verifier rule for a missing reporting period was changed after one development question failed. The development score for the verifier is therefore not reliable.
- The three PDFs were produced by the student by printing Wikipedia pages to PDF.

## Verification of AI-generated content
- All reported numbers come from scripts the student ran; none are copied from AI statements.
- The test split was locked behind a flag and run once.
- Gold answers and quotes were drafted with the AI from the retrieved documents. The student then checked 65 of the 67 answerable questions against the source text in one pass. There was no second annotator, and the 7 unanswerable questions were not checked this way.
- NER was scored on only 7 sentences labelled by the student; relation precision was not measured.
- Weak or negative results (document classifier, verifier precision of "supported", multi-step retrieval) are reported as they are.
- The student is responsible for all content in this submission.
