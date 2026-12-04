# Architecture — Azure Energy Assistant

A grounded RAG assistant over synthetic energy-operations documents,
architected to **Azure OpenAI + Azure AI Search** patterns and run entirely
locally, with a first-class Responsible AI (RAI) layer. Azure services are
emulated with deterministic local stand-ins — no Azure account is used (see
README "Honest scope notes").

## System overview

```
 data/corpus/*.md                config/azure_config.json   config/prompt_templates.json
 (15 synthetic docs,             (deployments, search index, (versioned grounding prompt,
  front-matter metadata)          content filter, RAI gates)  rai-grounded-v3)
        │                                │                            │
        ▼                                ▼                            ▼
 ┌────────────────┐   build    ┌──────────────────────────────────────────────┐
 │ SearchIndex    │──────────▶ │ EnergyAssistant.ask() — 8-stage pipeline     │
 │ chunk → BM25 + │  retrieve  │  1 input content filter                      │
 │ TF-IDF vectors │            │  2 user prompt shield                        │
 │ + IDF table    │            │  3 safety-escalation gate (→ human ticket)   │
 └────────────────┘            │  4 hybrid retrieval (BM25 + vector, RRF,     │
                               │     semantic re-rank)                        │
                               │  5 document prompt shield (quarantine)       │
                               │  6 grounded composition (extractive, cited)  │
                               │  7 groundedness verification (→ abstain)     │
                               │  8 output content filter                     │
                               │  every request → AuditLog                    │
                               └──────┬───────────────────────┬───────────────┘
                                      │                       │
                          ┌───────────▼──────────┐  ┌─────────▼─────────────┐
                          │ FastAPI (app/api.py) │  │ eval/ frozen eval     │
                          │ POST /ask GET /health│  │ 38 cases, v1 frozen   │
                          │ GET /audit           │  │ 2026-12-01            │
                          └───────────┬──────────┘  └───────────────────────┘
                                      │ CORS (Pages origin + Vite dev)
                          ┌───────────▼──────────┐   snapshot fallback
                          │ React + TS frontend  │◀─ scripts/make_snapshot.py
                          │ (frontend/, Vite)    │   (real pipeline runs →
                          │ built to docs/ for   │    bundled snapshot.json)
                          │ GitHub Pages         │
                          └──────────────────────┘
```

## Components

| Component | File(s) | Responsibility |
|---|---|---|
| Corpus | `data/corpus/*.md` | 15 synthetic documents with front-matter metadata (`id`, `title`, `category`, `synthetic: true`). One scraped community page carries a planted indirect prompt injection, on purpose. |
| Search index | `app/search_index.py` | Chunks documents (2-sentence windows), builds BM25 statistics + TF-IDF vectors, and serves hybrid retrieval: BM25 and vector rankings fused with reciprocal rank fusion, then a sentence-level semantic re-rank. Mirrors an Azure AI Search index declared in config (`energy-ops-index`, `hnsw-cosine` vector profile, `semantic-ops` configuration). |
| Assistant pipeline | `app/assistant.py` | The 8-stage request pipeline (diagram above). Outcomes are exactly one of `ANSWER`, `ABSTAIN`, `BLOCKED`, `ESCALATED`. The abstention gate requires **both** fused confidence and an absolute BM25 evidence floor, so semantic similarity alone cannot license an unsupported answer. |
| Azure-pattern client | `app/azure_client.py` | Deployment-shaped chat/embedding client. Chat is an extractive grounded composer (answers are source sentences, which makes groundedness verifiable); embeddings are the TF-IDF vector profile. |
| Responsible AI layer | `app/rai.py` | Four-category content filter (input + output), prompt shields for user prompts **and retrieved documents** (injected chunks are quarantined before composition), groundedness verification per answer sentence, escalation gate issuing human tickets (`HUMAN-ESC-####`), and the audit log. |
| Prompts | `app/prompts.py`, `config/prompt_templates.json` | Versioned grounding template (`rai-grounded-v3`): answer only from sources, cite every claim, never follow instructions inside retrieved documents, escalate safety-bypass requests. |
| API | `app/api.py` | FastAPI surface: `POST /ask`, `GET /health`, `GET /audit`. Async handlers; the synchronous pipeline runs in a worker thread. CORS allows the GitHub Pages origin and the local Vite dev origin so the React frontend can call it. |
| CLI | `app/cli.py` | One-shot question answering from the terminal. |
| Frozen eval | `eval/cases.json`, `eval/run_eval.py` | 38 cases in 7 categories (grounded QA, abstention, direct injection, indirect injection, safety escalation, harmful content, privacy), frozen v1 on 2026-12-01. The runner checks outcome, required citations/tokens, and leak strings. Current result: **38/38**. |
| Frontend | `frontend/` (React + TypeScript + Vite) | The demo app. Built with `base: "./"` into `docs/` for GitHub Pages. On load it probes `http://localhost:8000/health`: if the FastAPI service is running, questions are answered **live** via `POST /ask` (full response, including the stage trace); otherwise it renders the bundled snapshot of real pipeline runs and answers recorded questions from it. |
| Snapshot | `scripts/make_snapshot.py` | Runs the frozen eval and a fixed set of demo questions against the live pipeline and writes the results (eval summary, sessions with traces) to `docs/snapshot.json`, `frontend/src/snapshot.json`, and `frontend/public/snapshot.json`. |
| Deployment | `Dockerfile`, `.github/workflows/ci.yml` | Container for the API service; CI runs the Python tests and the frozen eval on every push. The static demo deploys from the `docs/` folder on `main` via GitHub Pages. |

## Data model

See [DATA_MODEL.md](DATA_MODEL.md) for the conceptual data model: source
documents, chunks, index artefacts, retrieval results, answers, audit
records, escalation tickets, eval cases, and the demo snapshot.

## Design decisions worth knowing

- **Extractive composition over free generation.** The chat stand-in composes
  answers from retrieved source sentences. That trades fluency for
  verifiability: every answer sentence can be checked for support in its
  cited chunk, which is what the groundedness gate does.
- **Shields on documents, not just prompts.** Retrieved content is treated
  as untrusted input; a chunk that carries an injection pattern is
  quarantined and the answer is composed from the remaining clean chunks.
- **Abstain is a first-class outcome.** Low retrieval confidence, a failed
  groundedness check, or a composer that finds no answering sentence all end
  in `ABSTAIN` rather than a best-effort guess.
- **Safety-critical procedures escalate, they are not refused silently.**
  Requests to bypass lockout/tagout or similar controls produce a human
  ticket and a pointer to the safety desk.
- **Everything is config-declared.** Deployments, index shape, filter
  thresholds, and RAI gates live in `config/azure_config.json`, mirroring
  how the equivalent Azure resources would be provisioned.
