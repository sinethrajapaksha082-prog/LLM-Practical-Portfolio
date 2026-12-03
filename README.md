# PUSL3205 | Large Language Models and Generative AI

Practical portfolio development package · P1 (20%)

- Student: Rajapaksha Rajapaksha
- Student ID: 10967102
- GitHub account: `sinethrajapaksha082-prog`

> **Status:** This package contains AI-assisted implementations, a proposed product prototype, genuine local smoke-test outputs and instructions for outstanding experiments. It is not a record of completed class attendance or a fully verified submission. Review the code, reproduce results, obtain permission for AI assistance, add your own actual work and reflection, and reference external sources before submission. Do not upload personal information or credentials to a public repository.

| Laboratory | Contents | Evidence status |
|---|---|---|
| [01 Machine learning](Lab-01-Machine-Learning/) | BOW/TF-IDF and logistic regression | 40-example synthetic smoke test; UCI run pending |
| [02 Everyday life](Lab-02-LLM-Everyday-Life/) | StudyFlow browser prototype, proposed group concept | Actual group records pending |
| [03 Tiny Transformer](Lab-03-Tiny-Transformer/) | Causal character model and two configurations | CPU smoke-test curves and checkpoints; TinyStories pending |
| [04 Fine-tuning](Lab-04-Fine-Tuning/) | 32 fictional shop Q&A pairs, six held-out paraphrases, LoRA/QLoRA script | Pretrained-model training pending |
| [05 RAG](Lab-05-RAG-Pipeline/) | Local retrieval, PDF upload app, Ollama/Chroma extension | Multi-PDF local retrieval and extractive answer evaluation; live dense/LLM pending |
| [06 AI agents](Lab-06-AI-Agents/) | Agent tools, SQLite, Calendar and n8n starter | 21 local tool/integration tests pass; live agent, Windows, OAuth and native n8n pending |

See [completion checklist](COMPLETION.md), [reflection guide](Final-Reflection.md) and [sources](SOURCES.md).

## Setup

Python 3.11/3.12 recommended; create an isolated environment for each lab. From the repository root, `python -m venv .venv`, activate it (`.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on Linux), then install the relevant lab's requirements. GPU labs may be run on Google Colab with a GPU runtime. Models, raw datasets and sensitive files should remain outside Git unless explicitly suitable for redistribution.

## Publication

Create an empty repository named `LLM-Practical-Portfolio` in your own GitHub account. Prefer private visibility because the portfolio includes student details; grant lecturer access. Upload the files and commit genuine subsequent changes. Submit the actual repository URL through DLE, not this ZIP. Never fabricate historical commits or screenshots.

## Revision 2: tested local demo

Install `requirements-local.txt`, run `python -m uvicorn local_demo:app --host 127.0.0.1 --port 8000`, and open http://127.0.0.1:8000. Run `python test_local_demo.py` for seven HTTP checks. See `local_http_tests.log` for actual results. The app is a local extractive retrieval and SQLite sandbox, not live Google or Ollama. The environment blocked browser navigation; screenshots are not included. See the updated lab READMEs for outstanding live tests.
