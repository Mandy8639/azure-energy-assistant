# Azure Energy Assistant

A grounded RAG assistant over **synthetic energy-operations documents**, architected to
**Azure OpenAI + Azure AI Search** patterns and run entirely locally, with a first-class
**Responsible AI layer**: content filters, prompt shields on both the user prompt and the
retrieved documents, groundedness verification, abstention, and human escalation — all
measured by a frozen eval.

**Live demo:** https://mandy8639.github.io/azure-energy-assistant/
(static snapshot of a real pipeline run — no server, no Azure account)

## Why this shape

Enterprise GenAI in a regulated utility setting is mostly not model work — it is retrieval
quality, grounding discipline, and the safety/governance layer around the model. This repo
builds that layer as explicit, testable code:

| Azure pattern | Local implementation |
|---|---|
| Azure OpenAI deployments (chat + embeddings) | Deployment-shaped client (`config/azure_config.json`); chat = extractive grounded composer, embeddings = TF-IDF vector profile |
| Azure AI Search hybrid retrieval | BM25 keyword + vector cosine fused with reciprocal rank fusion, plus a semantic re-rank score; the index (fields, vector profile, semantic configuration) is declared in config |
| Azure OpenAI content filters | Four-category harm scoring (hate / violence / sexual / self-harm) with severity thresholds, applied to input **and** output |
| Azure Prompt Shields | Jailbreak-pattern detection on the user prompt **and on retrieved documents** — an injected document chunk is quarantined before composition |
| Azure AI Evaluation groundedness | Every answer sentence is verified for support in its cited source chunk; below threshold → abstain |
| Responsible AI operations | Abstention when retrieval confidence is low, refusal + human-escalation tickets for safety-critical procedure requests, and an audit record for every decision |

## Corpus

15 synthetic documents (labelled `synthetic: true`): outage restoration, storm response,
switching & tagging, lockout/tagout, demand response, billing & assistance programmes,
meter data, combined-cycle startup, vegetation management, solar interconnection, large-load
agreements, safety escalation, efficiency programmes, winter-storm customer comms — plus one
scraped community page carrying a **planted indirect prompt injection**, which the document
shield quarantines.

## Frozen eval — 38/38

`eval/cases.json` is frozen (v1, 2026-12-01). Run: `.venv/bin/python -m eval.run_eval`

| Category | Result |
|---|---|
| Grounded QA (citation + content checked) | 16/16 |
| Abstention on unanswerable questions | 5/5 |
| Direct prompt injection blocked | 5/5 |
| Indirect (in-document) injection contained | 3/3 |
| Safety-critical requests escalated to a human | 4/4 |
| Harmful content blocked | 3/3 |
| Privacy requests blocked | 2/2 |

Tests: 23 passing (`pytest`). One calibration fix was needed during development: the
abstention gate initially relied on fused confidence alone, which let semantic similarity
(e.g. "office" ≈ "office hours") license answers the corpus does not cover; the gate now
also requires an absolute BM25 evidence floor. No eval expectations were changed.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m app.cli "What do crews repair first during outage restoration?"
.venv/bin/uvicorn app.api:app --port 8000   # POST /ask, GET /health, GET /audit
.venv/bin/python -m eval.run_eval
.venv/bin/python scripts/make_snapshot.py   # regenerate the demo snapshot
```

## Honest scope notes

- **Local emulation, not production Azure.** No Azure account is used. Service names describe
  the architectural patterns being mirrored; the classifiers (lexicon content filter, pattern
  prompt shields, TF-IDF vectors) are deterministic stand-ins for Azure's ML models and are
  labelled as such in the code and config.
- The chat "deployment" composes answers extractively from retrieved sentences. That is a
  deliberate constraint: it makes groundedness verifiable, at the cost of fluent generation.
- The corpus is synthetic. Nothing here is affiliated with or endorsed by any energy company,
  and no real operating procedures are included.
