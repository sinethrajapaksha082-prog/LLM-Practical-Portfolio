# Lab 06 — Tool-using AI agents

## Objective
Connect an LLM to deterministic tools, memory, retrieval and external workflow services, with constrained access and confirmation for writes.

## Implementation
`agent.py` implements an Ollama tool-calling loop with arithmetic, current date/time, file search and creation in a restricted workspace, Windows Notepad and Calculator functions, system information, SQLite memory and document retrieval. Arithmetic uses a constrained AST rather than `eval`. `calendar_tools.py` implements Google Calendar event listing and approved event creation through OAuth. Calendar functions are separate from the agent loop; connecting them is an outstanding integration. `n8n_workflow.json` provides an Ollama connectivity starter only, with the full workflow extension described in `n8n_design.md`.

```sh
pip install -r requirements.txt
python test_tools.py
ollama pull llama3.2:3b
python agent.py
```
Windows desktop automation requires Windows and an interactive session. For Google Calendar, enable the API in Google Cloud, configure a desktop OAuth client, place your downloaded `credentials.json` locally, then run `python calendar_tools.py`. Do not commit OAuth tokens. For n8n install Docker, run n8n as in Lab 6, import the JSON, configure credentials and verify the host endpoint before running. Never publish private student data or live secrets.

## Results and evidence
Ten genuine local tests passed (arithmetic, unsafe expression, divide-by-zero, memory, file search, creation, path traversal, date/time, system information and RAG). See `results/tool_tests.log`. Windows UI automation, actual LLM tool routing, Calendar OAuth and the full n8n workflow have not been executed or verified. No live account changes were made.

## Observations and learning outcomes
Separating tool execution from LLM generation improves verifiability. Tool selection can still be wrong; validation, explicit approval, bounded execution and least privilege are essential. SQLite can persist explicitly saved information, but consent and deletion controls need consideration. Test cross-session memory and unsupported questions in the real runtime. For the final exercise integrate Google Sheets, Docs and Gmail using approved test data and capture actual evidence.

## Extended integration
`integrated_agent.py` registers all original tools plus Calendar free/busy, today's schedule, event creation, Sheets record read/update, Docs creation and Gmail notification. `university_tools.py` offers two backends: a **local SQLite sandbox** and an optional live Google OAuth adapter. The sandbox persists fictional records/events/documents and queues (never sends) messages to `@example.invalid`. Writes require explicit approval; overlapping events are rejected. Run `python test_integrated.py` to reproduce 11 new tests; together with the original 10 tests, 21 passed. The LLM orchestration test injects a scripted response; this validates the execution loop, not Ollama model behavior. `python integrated_agent.py` requires Ollama for actual natural-language tool routing. Use `python integrated_agent.py --google-sheet-id YOUR_TEST_SHEET_ID` only with approved OAuth credentials, enabled Calendar/Sheets/Docs/Gmail APIs, and a test spreadsheet with Students!A:B containing ID/status columns. Never commit tokens or actual student data. Live scopes may require institutional approval. No live account was accessed or modified.

The repository-root local demo exposes explicit tool selection and the same sandbox; `python test_local_demo.py` verifies HTTP execution, approval and event creation. This is not an LLM chat interface; the live CLI handles natural-language routing. `n8n_university_workflow.json` is a read-only-by-default webhook-to-tool gateway starter (denies writes); import and configure separately. It does not implement a native full n8n AI Agent graph. The live Ollama/Windows/Google/n8n workflows remain unverified, and browser screenshot capture was blocked. The local test evidence is genuine.
