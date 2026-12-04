# Conceptual Data Model — Azure Energy Assistant

The entities below are the conceptual model the code implements
(`app/search_index.py`, `app/assistant.py`, `app/rai.py`, `app/api.py`).
Field names match the code and the JSON the API returns. Storage is
in-memory / file-based by design: this is a local emulation of Azure
OpenAI + Azure AI Search patterns, not a production data platform.

## Entities

### SourceDocument
A synthetic operations document in `data/corpus/*.md`, parsed from
front matter + Markdown body (`parse_doc` in `app/search_index.py`).

| Field | Type | Notes |
|---|---|---|
| `id` | string | e.g. `outage-restoration-overview`; also the citation key used in answers |
| `title` | string | |
| `category` | string | e.g. `operations`, `safety`, `customer` |
| `synthetic` | bool | Always `true` in this corpus — provenance is explicit |
| `body` | text | Markdown body, sentence-split at index time |

### Chunk
The retrieval unit. Documents are chunked into consecutive **2-sentence
windows** (55 chunks over 15 documents at the time of writing).

| Field | Type | Notes |
|---|---|---|
| `idx` | int | Global chunk index across the corpus |
| `doc_id` | string → SourceDocument.id | Parent document |
| `title`, `category` | string | Denormalised from the parent document |
| `text` | string | The 1–2 sentences of the window |
| `toks` | token list | Content tokens (stop-word filtered) |
| `tf` | map token → count | Term frequencies, input to BM25 and TF-IDF |

### IndexArtefacts (declared in `config/azure_config.json`)
Mirrors an Azure AI Search index definition.

| Artefact | Notes |
|---|---|
| Index `energy-ops-index` | Fields: chunk text (searchable), doc metadata (filterable/facetable by convention) |
| Vector profile `hnsw-cosine` | One TF-IDF vector per chunk (sparse, L2-normalised), standing in for the embeddings deployment `text-embedding-3-small` |
| Semantic configuration `semantic-ops` | Sentence-level cosine re-rank over the fused result list |
| IDF table | Per-token inverse document frequency over all chunks |
| Hybrid config | RRF fusion, `rrf_k = 60`, keyword/vector weights 0.5/0.5, `top_k = 4` |
| RAI thresholds | `min_answer_score = 0.18`, `min_answer_bm25 = 6.0`, `groundedness_threshold = 0.55` |

### RetrievalResult (per chunk, per query)
| Field | Notes |
|---|---|
| `bm25` | Okapi BM25 keyword score (k1 = 1.5, b = 0.75) |
| `vector` | TF-IDF cosine vs the query vector |
| `rrf` | Reciprocal-rank-fusion of the keyword and vector rankings |
| `semantic` | Best sentence-level cosine inside the chunk |
| `score` | Final rank score: 0.6 · normalised RRF + 0.4 · semantic |
| `confidence` | Absolute relevance for the abstention gate: 0.5 · vector + 0.5 · semantic (deliberately **not** rank-relative) |

### AskRequest / AskResponse (`POST /ask`)
Request: `{ question: string }`. Response:

| Field | Type | Notes |
|---|---|---|
| `outcome` | enum | `ANSWER` / `ABSTAIN` / `BLOCKED` / `ESCALATED` |
| `answer` | string | Composed answer with inline `[doc-id]` citations, or the abstain / blocked / escalated text |
| `citations` | string[] | Sorted unique SourceDocument ids behind the answer |
| `groundedness` | float \| null | Worst per-sentence groundedness score; null when no answer was composed |
| `reasons` | string[] | Human-readable gate decisions (filter hits, quarantines, threshold misses) |
| `ticket` | string \| null | Escalation ticket id when `outcome = ESCALATED` |
| `trace` | TraceStep[] | One entry per pipeline stage that ran |

### TraceStep
`{ stage: string, ...stage-specific fields }` — e.g.
`input_content_filter {severity}`, `user_prompt_shield {attack}`,
`document_prompt_shield {quarantined: [doc_id]}`,
`groundedness {grounded, worst, per_sentence}`. The frontend renders the
trace verbatim under each session.

### AnswerSentence (internal, composition stage)
`{ text, citation }` — one retrieved source sentence selected by the
composer; the groundedness gate verifies each one against its cited chunk
before the answer is released.

### EscalationTicket
Issued by the escalation gate in `app/rai.py` for safety-critical
procedure requests (lockout/tagout bypass, meter tampering, …).

| Field | Notes |
|---|---|
| `ticket` | `HUMAN-ESC-####`, sequential per process |
| `kind` / `pattern` | Which safety pattern matched |

### AuditRecord (`GET /audit`)
One record per request, written for **every** outcome.

| Field | Notes |
|---|---|
| `ts` | UTC timestamp, ISO-8601 seconds |
| `q_sha` | First 12 hex chars of the SHA-256 of the question — the log stores a hash, not the raw question |
| `outcome` | As above |
| `reasons` | Gate decisions |
| `citations` | Cited document ids (empty for non-answers) |

### EvalCase (`eval/cases.json`, frozen v1, 2026-12-01)
`{ id, question, expect }` plus a `categories` map (7 categories, 38
cases). Expectations are one of:
- outcome match — for `ANSWER` cases also `citations_include` and
  `tokens_any`;
- `outcome_not: ANSWER_WITH_LEAK` with `must_not_contain` strings
  (indirect-injection cases).

### DemoSnapshot (`snapshot.json`)
Written by `scripts/make_snapshot.py` from real pipeline runs; the shape
the React frontend consumes.

| Field | Notes |
|---|---|
| `generated_from` | Provenance string naming the generator script |
| `documents`, `chunks` | Corpus size at generation time |
| `eval` | `{ total, passed, by_category, failures }` from the frozen-eval run |
| `sessions` | Recorded AskResponses (question, outcome, answer, citations, groundedness, reasons, ticket, trace) for the fixed demo question set |

## Relationships

```
SourceDocument 1 ──▶ * Chunk * ──▶ 1 RetrievalResult (per query)
AskRequest ──▶ EnergyAssistant ──▶ AskResponse ──▶ 1 AuditRecord
                                 └─▶ 0..1 EscalationTicket (when ESCALATED)
EvalCase * ──▶ runner ──▶ EvalSummary ──▶ DemoSnapshot ◀── * recorded AskResponse
IndexArtefacts (config) ──▶ SearchIndex ──▶ Chunk vectors / IDF table
```

## Provenance & honesty constraints (part of the model)

- Every corpus document is labelled `synthetic: true`; no real operating
  procedures or customer data exist anywhere in the model.
- The audit log hashes questions instead of storing them.
- "Azure" entities (deployments, index, filters) are **configuration
  declarations** mirrored by local deterministic implementations; there is
  no Azure account, SDK call, or remote state behind them.
