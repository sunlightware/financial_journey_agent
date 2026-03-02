"""
generate_all.py
===============
Master script — generates the complete synthetic dataset for the
Real-Time Financial Journey Intelligence Agent project in one command.

Usage:
    python generate_all.py                   # outputs to ./data/
    python generate_all.py --output ./mydata # custom output directory
    python generate_all.py --customers 1000  # more customers (default: 500)

Output structure:
    data/
    ├── customers.json              # 500 customer profiles
    ├── customers.csv               # same, CSV format
    ├── events.jsonl                # ~8,000–15,000 behavioral events (Kafka format)
    ├── events_summary.csv          # flattened events for quick inspection
    ├── knowledge_base.jsonl        # RAG documents (one per line, ready to embed)
    ├── knowledge_base.json         # same, formatted for reading
    └── summary_report.txt          # data quality summary
"""

import argparse
import json
import os
import sys
from datetime import datetime

# ── Inline imports of generators ──────────────────────────────────────────────
# This allows generate_all.py to work as a standalone script even if the
# individual modules aren't on the Python path.

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from generate_customers import generate_customers, save_customers
from generate_events import generate_events, save_events
from generate_knowledge_base import ALL_DOCUMENTS, save_knowledge_base


# ── Summary Report ────────────────────────────────────────────────────────────

def write_summary_report(customers, events, knowledge_docs, output_dir):
    from collections import Counter

    lines = []
    lines.append("=" * 60)
    lines.append("SYNTHETIC DATA GENERATION SUMMARY")
    lines.append(f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append("=" * 60)

    lines.append("\n── CUSTOMERS ──────────────────────────────────────────")
    lines.append(f"Total customers:     {len(customers)}")
    seg_counts = Counter(c["segment"] for c in customers)
    for k, v in sorted(seg_counts.items()):
        lines.append(f"  {k:<30} {v:>5} ({v/len(customers)*100:.1f}%)")

    stage_counts = Counter(c["journey_stage"] for c in customers)
    lines.append("\nJourney stage distribution:")
    for k, v in sorted(stage_counts.items()):
        lines.append(f"  {k:<25} {v:>5} ({v/len(customers)*100:.1f}%)")

    interest_counts = Counter(c["primary_product_interest"] for c in customers)
    lines.append("\nPrimary product interest:")
    for k, v in sorted(interest_counts.items(), key=lambda x: -x[1]):
        lines.append(f"  {k:<30} {v:>5}")

    lines.append("\n── BEHAVIORAL EVENTS ──────────────────────────────────")
    lines.append(f"Total events:        {len(events)}")
    lines.append(f"Avg events/customer: {len(events)/len(customers):.1f}")

    type_counts = Counter(e["event_type"] for e in events)
    lines.append("\nEvent type breakdown:")
    for k, v in sorted(type_counts.items(), key=lambda x: -x[1]):
        lines.append(f"  {k:<35} {v:>6} ({v/len(events)*100:.1f}%)")

    channel_counts = Counter(e["channel"] for e in events)
    lines.append("\nChannel distribution:")
    for k, v in sorted(channel_counts.items(), key=lambda x: -x[1]):
        lines.append(f"  {k:<25} {v:>6}")

    lines.append("\n── KNOWLEDGE BASE ─────────────────────────────────────")
    lines.append(f"Total documents:     {len(knowledge_docs)}")
    cat_counts = Counter(d.get("category", "unknown") for d in knowledge_docs)
    for k, v in sorted(cat_counts.items()):
        lines.append(f"  {k:<30} {v:>4}")

    lines.append("\n── FILES GENERATED ────────────────────────────────────")
    for filename in ["customers.json", "customers.csv", "events.jsonl",
                     "events_summary.csv", "knowledge_base.jsonl", "knowledge_base.json"]:
        path = os.path.join(output_dir, filename)
        if os.path.exists(path):
            size_kb = os.path.getsize(path) / 1024
            lines.append(f"  {filename:<35} {size_kb:>8.1f} KB")

    lines.append("\n── KAFKA TOPIC SCHEMA ─────────────────────────────────")
    lines.append("Recommended Kafka topic: customer-journey-events")
    lines.append("Partition key:           customer_id")
    lines.append("Message format:          JSON (UTF-8)")
    lines.append("Key fields per event:    event_id, customer_id, session_id,")
    lines.append("                         timestamp, event_type, channel,")
    lines.append("                         customer_segment, customer_journey_stage")
    lines.append("+ event-specific payload fields (see events.jsonl)")

    lines.append("\n── NEXT STEPS ─────────────────────────────────────────")
    lines.append("1. Load events.jsonl into a local Kafka producer (see producer.py stub)")
    lines.append("2. Embed knowledge_base.jsonl using OpenAI/Anthropic embeddings API")
    lines.append("3. Store embeddings in ChromaDB or Pinecone (local dev: ChromaDB)")
    lines.append("4. Build stateful stream consumer to maintain customer journey state")
    lines.append("5. Wire agent to retrieve from KB + generate recommendations")

    lines.append("\n" + "=" * 60)

    report = "\n".join(lines)
    with open(os.path.join(output_dir, "summary_report.txt"), "w") as f:
        f.write(report)
    print("\n" + report)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic data for Financial Journey Agent")
    parser.add_argument("--output", default="./data", help="Output directory (default: ./data)")
    parser.add_argument("--customers", type=int, default=500, help="Number of customers (default: 500)")
    args = parser.parse_args()

    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n🚀 Generating synthetic data → {output_dir}/\n")

    print("Step 1/3: Generating customer profiles...")
    customers = generate_customers(args.customers)
    save_customers(customers, output_dir)

    print("\nStep 2/3: Generating behavioral event stream...")
    events = generate_events(customers)
    save_events(events, output_dir)

    print("\nStep 3/3: Generating product knowledge base...")
    save_knowledge_base(ALL_DOCUMENTS, output_dir)

    print("\nWriting summary report...")
    write_summary_report(customers, events, ALL_DOCUMENTS, output_dir)

    print(f"\n✅ All done. Files saved to: {output_dir}/")


if __name__ == "__main__":
    main()
