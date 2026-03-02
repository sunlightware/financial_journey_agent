# Financial Journey Intelligence Agent

A real-time, agentic AI system that ingests streaming customer behavioral signals, maintains stateful journey profiles, and generates next-best-action recommendations for wealth management and fiancial products advisors.

Built to demonstrate production-grade thinking at the intersection of **streaming data engineering**, **RAG**, and **agentic LLM workflows** — applied to a genuine unsolved problem in financial services.

---

## The Problem

Wealth management and financial products companies have a timing problem. A customer researches products for weeks, completes a quote tool, starts an application — and then abandons it. Nobody contacts them for two days. By then they've moved on.

Existing systems either batch-process behavioral data overnight (too slow) or fire alerts on every event (too noisy). What's missing is a stateful, signal-aware layer that understands *where* a customer is in their journey and fires the right action at the right moment.

---

## What This System Does

- **Consumes** a stream of customer behavioral events (page views, quote completions, document downloads, advisor meetings, application events)
- **Maintains** a rolling stateful profile per customer — intent scores, journey stage, engagement history, channel patterns
- **Infers** journey stage (awareness → consideration → intent → decision → post-purchase) from cumulative weighted signals
- **Gates** LLM calls behind meaningful trigger conditions — only fires on signal changes that warrant a recommendation
- **Retrieves** relevant knowledge base context (product sheets, advisor playbooks, compliance notes) via RAG
- **Generates** structured next-best-action recommendations: action type, channel, urgency tier, personalized message draft, advisor briefing, compliance flag

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA SOURCES                             │
│  customers.json    events.jsonl    knowledge_base.jsonl         │
│  500 profiles      7,472 events    15 KB documents              │
└────────────┬───────────────┬──────────────────┬────────────────┘
             │               │                  │
             ▼               ▼                  ▼
┌─────────────────────────────────────┐   ┌─────────────────────┐
│         STREAM INGESTION            │   │    RAG RETRIEVER     │
│  stream_consumer.py                 │   │  rag_retriever.py    │
│  Reads events.jsonl in timestamp    │   │  TF-IDF index built  │
│  order — Kafka-compatible schema    │   │  at startup, sub-5ms │
│  keyed by customer_id               │   │  retrieval per query │
└──────────────┬──────────────────────┘   └──────────┬──────────┘
               │                                     │
               ▼                                     │
┌─────────────────────────────────────┐              │
│          STATE MACHINE              │              │
│  journey_state.py                   │              │
│  CustomerJourneyState per customer  │              │
│  Intent scoring · Stage inference   │              │
│  Trigger gate (signal-gated LLM)    │              │
└──────────────┬──────────────────────┘              │
               │                                     │
               │ (on trigger only)                   │
               ▼                                     ▼
┌─────────────────────────────────────────────────────────────────┐
│                          LLM AGENT                              │
│  agent.py                                                       │
│  Customer state + retrieved KB context → Claude / GPT-4o       │
│  Structured JSON output: action · channel · urgency · message   │
└──────────────────────────────────────┬──────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────┐
│                         OUTPUT LAYER                            │
│  recommendations.jsonl                                          │
│  Advisor briefing · Message draft · Compliance flag · Provenance│
└─────────────────────────────────────────────────────────────────┘
```

### Production Mapping

| This project         | Production equivalent                          |
|----------------------|------------------------------------------------|
| `events.jsonl`       | Apache Kafka topic                             |
| `StreamConsumer`     | Kafka Streams / Apache Flink application       |
| `CustomerJourneyState` | Flink `KeyedStream` state (RocksDB backend)  |
| `update_state()`     | Flink `ProcessFunction.processElement()`       |
| TF-IDF retriever     | OpenAI embeddings + Pinecone / pgvector        |
| `recommendations.jsonl` | SQS queue → CRM / advisor dashboard        |

---

## Project Structure

```
project/
├── generate_all.py           # Run this first — generates all data
├── generate_customers.py     # 500 synthetic customer profiles
├── generate_events.py        # 7,472 behavioral events (Kafka schema)
├── generate_knowledge_base.py# 15 domain knowledge documents
│
├── journey_state.py          # Stateful customer journey model
├── rag_retriever.py          # TF-IDF retriever with embedding swap points
├── agent.py                  # LLM agent (Anthropic / OpenAI / Mock)
├── stream_consumer.py        # Stream pipeline orchestrator
│
├── dashboard.py              # Streamlit dashboard (4 tabs)
│
├── verify_data.py            # Step 1: confirm data files
├── smoke_test_rag.py         # Step 2: test RAG retrieval
├── smoke_test_agent.py       # Step 3: test agent end-to-end
│
└── data/
    ├── customers.json
    ├── events.jsonl
    ├── knowledge_base.jsonl
    └── recommendations.jsonl  # generated by stream_consumer.py
```

---

## Quickstart

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

pip install scikit-learn pandas numpy plotly streamlit
pip install anthropic            # if using live LLM mode
```

### 2. Generate data

```bash
python generate_all.py --output ./data
```

Produces `customers.json` (500 profiles), `events.jsonl` (7,472 events), `knowledge_base.jsonl` (15 documents).

### 3. Verify data

```bash
python verify_data.py
```

### 4. Smoke-test the pipeline

```bash
python smoke_test_rag.py     # confirms RAG retrieval works
python smoke_test_agent.py   # confirms full agent pipeline works (mock mode)
```

### 5. Run the stream consumer

```bash
# Test run — first 500 events, show 5 recommendations
python stream_consumer.py \
  --data-dir ./data \
  --max-events 500 \
  --show-recs 5 \
  --output ./data/recommendations.jsonl

# Full run — all 7,472 events
python stream_consumer.py \
  --data-dir ./data \
  --show-recs 10 \
  --output ./data/recommendations.jsonl
```

### 6. Launch the dashboard

```bash
streamlit run dashboard.py
```

Opens at `http://localhost:8501`

---

## LLM Modes

By default the pipeline runs in **mock mode** — deterministic responses, zero cost, no API key required. To switch to live Claude:

**In `agent.py`:**
```python
API_PROVIDER = "anthropic"   # or "openai"
USE_MOCK_LLM = False
```

**In your terminal:**
```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

> **Cost tip:** Run with `--max-events 200` first (~30 agent calls) to validate quality before a full run.

---

## Key Design Decisions

### Signal-gated agent calls
The LLM fires on 544 of 7,472 events (7.3% trigger rate). Every other event updates state only. This is intentional — calling an LLM on every page view is expensive and produces noise. The trigger gate ensures each recommendation is meaningful.

### Trigger deduplication
Each trigger type carries deduplication logic to prevent near-identical recommendations:
- `multi_channel_spike` — fires once ever per customer
- `life_event_detected` — fires once ever
- `high_intent_spike` — fires once per session (resets on new `session_id`)
- `advisor_meeting_done`, `quote_completed`, `application_abandoned` — minimum 10-event cooldown between fires

### Intent scoring
Each event type carries a weighted intent contribution (application event: 1.0, quote completion: 0.75×status amplifier, page view: 0.10). Scores accumulate per product. Stage is inferred from total intent crossing fixed thresholds — not from rule-based event matching.

### RAG with clean swap point
TF-IDF with bigrams runs locally in <5ms with no external dependencies. Two methods in `rag_retriever.py` are marked `# [EMBEDDING SWAP]` — replace them to use OpenAI `text-embedding-3-small` + Pinecone/pgvector without touching any other file.

---

## Recommendation Output Schema

```json
{
  "recommended_action":  "Advisor to call customer within 60 minutes — application abandoned",
  "action_type":         "advisor_outreach",
  "target_channel":      "advisor_call",
  "urgency":             "immediate (within 1hr)",
  "primary_product":     "fixed_annuity",
  "message_draft": {
    "subject":           null,
    "body":              "Hi, I noticed you started an application..."
  },
  "advisor_briefing":    "Customer abandoned a fixed_annuity application. Assets: $450K...",
  "reasoning":           "Application abandonment is the highest-urgency re-engagement signal...",
  "compliance_flag":     "none",
  "watch_for_next":      "application_started",
  "_meta": {
    "customer_id":           "uuid",
    "trigger":               "application_abandoned",
    "journey_stage":         "decision",
    "retrieved_doc_count":   4,
    "retrieved_doc_titles":  ["Income Annuity Overview", "Advisor Playbook: Pre-Retirement", ...],
    "llm_mode":              "anthropic"
  }
}
```

### Urgency tiers

| Urgency | Trigger | Count (2k events) |
|---|---|---|
| `immediate (within 1hr)` | `application_abandoned` | 11 |
| `same_day` | `quote_completed` | 28 |
| `within_48h` | `stage_advanced` | 274 |
| `within_week` | `high_intent_spike`, `multi_channel_spike` | 231 |

---

## Dashboard

Four tabs:

**⚡ Live Replay** — select any customer, watch events process in real time. Event stream color-codes stage transitions (blue) and agent triggers (green). Customer state panel updates live. Recommendation cards appear as the agent fires.

**📋 Recommendations** — filterable browser across all recommendations. Filter by urgency, trigger type, action type, journey stage. Immediate alerts auto-expanded.

**👤 Customer Explorer** — full event timeline and recommendation history for any customer. Event type breakdown chart. 🎲 random button for quick exploration.

**📊 Pipeline Stats** — urgency distribution, action type breakdown, trigger condition breakdown, agent calls by stage, customer segment/risk/stage charts, event composition table.

---

## Data Overview

**Customers** — 500 profiles across three segments:
- Pre-retirement (50–64): fixed annuities, CDs, income planning
- Near-retirement (65–74): income annuities, wealth management
- Accumulation (35–49): investment accounts, early wealth planning

**Events** — 7,472 behavioral events, stage-weighted (awareness customers generate page views and emails; decision-stage customers generate quote completions and advisor meetings).

**Knowledge base** — 15 documents across five categories: product sheets, advisor playbooks by segment, objection handling, journey stage guides, compliance notes (Reg BI, NAIC suitability).

---

## Stream Consumer CLI Reference

```
python stream_consumer.py [options]

Options:
  --data-dir      Path to data directory          (default: ./data)
  --max-events    Stop after N events             (default: all)
  --customer-id   Trace a single customer only
  --show-recs     How many recommendations to print (0 = all)
  --output        Output JSONL path               (default: ./data/recommendations.jsonl)
```

---

## Requirements

```
python >= 3.10
scikit-learn
pandas
numpy
plotly
streamlit
anthropic    # live LLM mode only
openai       # OpenAI mode only
```
