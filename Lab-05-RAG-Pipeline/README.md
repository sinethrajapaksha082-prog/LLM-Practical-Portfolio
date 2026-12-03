# Lab 05 — Retrieval-augmented generation

## Objective
Build document-grounded question answering, compare retrieval strategies and recognise limitations of retrieval and generated answers.

## Architecture
```mermaid
flowchart LR
 A[Approved PDF or text] --> B[Extract and chunk]
 B --> C[TF-IDF or Ollama embeddings / Chroma]
 B --> D[BM25 lexical retrieval]
 Q[Question] --> C
 Q --> D
 C --> E[Rank fusion]
 D --> E
 E --> F[Top evidence with source and page]
 F --> G[Optional Ollama answer]
 G --> H[Answer and citations]
```

## Implementation and setup
```sh
pip install -r requirements.txt
python evaluate.py
python rag_pipeline.py "When does the library close?"
streamlit run app.py
# Install Ollama separately and start the service first:
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
python ollama_rag.py "When does the library close?" --dense-only
python ollama_rag.py "When does the library close?"
```
The local implementation supports PDF/text extraction, TF-IDF baseline, BM25 plus TF-IDF reciprocal rank fusion, source/page metadata, and optional Ollama generation. The separate Ollama/Chroma extension compares dense-only and dense-plus-BM25 retrieval. The Streamlit app supports multiple PDF uploads. The example assumes the hybrid-retrieval group direction, not the actual assigned group. It does not yet implement a learned reranker.

## Results and evidence
`results/evaluation.json` records eight questions against a fictional university handbook with reference answers and evidence sections. Both offline methods returned Recall@5 = 1.0 and MRR = 1.0. There was no measurable quality improvement on this simple benchmark. Per-query measured latency is in the JSON file. This is a retrieval-only test, not an evaluation of Llama, Chroma or generated-answer correctness. The local environment could not launch Ollama/Streamlit, and the real group corpus was unavailable.

## Observations and learning outcomes
The simple corpus makes retrieval too easy. Use longer approved handbooks, paraphrases, multi-hop and unanswerable cases; measure Recall@5, MRR, answer correctness, abstention and latency. Compare both dense and hybrid approaches with a fixed dataset and add reranking if required. Prompting a generator to cite evidence reduces but cannot eliminate hallucinations. Scanned PDFs require OCR; this implementation extracts selectable text only.

Sources: https://ollama.com ; https://docs.langchain.com ; https://docs.trychroma.com ; supplied Lab 5 sheet.

## Extended implementation and verified local results
The revised `enhanced.py` implements a lexical query-coverage reranker after reciprocal rank fusion. It also provides a dense Chroma/Ollama branch with BM25 fusion and reranking. The new Streamlit UI exposes these four retrieval options. `evaluate_enhanced.py` compares local baseline and hybrid retrieval on **two fictional PDFs, eight answerable questions and three unanswerable questions**, including source-page metadata, reference substring matching, abstention, MRR and latency. Both local methods scored 1.0 for Recall@5, MRR, reference match and abstention. This small easy benchmark does not establish an improvement; reference substring matching is not full human answer-quality assessment. See `results/pdf_evaluation.json` and `.log` for individual results. PDF files were generated from the bundled fictional handbook, not official university documents.

Run `python evaluate_enhanced.py` locally. Run `python evaluate_enhanced.py --live` only after installing requirements and starting Ollama with both required models; that test remains unexecuted. From the repository root, install `requirements-local.txt` and run `python -m uvicorn local_demo:app --host 127.0.0.1 --port 8000`; open http://127.0.0.1:8000 for the tested local extractive API demo. `python test_local_demo.py` checks the real API including multi-PDF upload and abstention. Browser navigation was blocked in the development environment; no screenshot is claimed. Full dense/LLM, Streamlit and actual group corpus tests still require the student's configured environment.
