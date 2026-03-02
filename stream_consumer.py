"""
stream_consumer.py
==================
Stateful stream consumer for the Financial Journey Intelligence Agent.

Simulates consuming from a Kafka topic by reading events.jsonl in
timestamp order — exactly as a Kafka consumer would process them.

Architecture:
  events.jsonl (Kafka topic simulation)
       ↓
  StreamConsumer.process_event()
       ↓
  journey_state.update_state()   — stateful per-customer state update
       ↓
  journey_state.should_trigger_agent()  — signal-based gate
       ↓ (only when triggered)
  RAGRetriever.retrieve()        — knowledge context retrieval
       ↓
  FinancialJourneyAgent.recommend()  — LLM recommendation generation
       ↓
  recommendations.jsonl          — output stream

Production mapping:
  This consumer maps 1:1 to a Kafka Streams / Apache Flink application:
    - Customer state → Flink KeyedStream state (keyed by customer_id)
    - process_event() → ProcessFunction.processElement()
    - should_trigger_agent() → conditional side output
    - Agent call → async enrichment or separate microservice

Run:
    python stream_consumer.py                          # default paths
    python stream_consumer.py --max-events 500         # process first 500 events
    python stream_consumer.py --customer-id <uuid>     # single customer trace
    python stream_consumer.py --triggers-only          # show only triggered events
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
from datetime import datetime

from journey_state import (
    CustomerJourneyState,
    update_state,
    state_to_context_dict,
    should_trigger_agent,
)
from rag_retriever import RAGRetriever
from agent import FinancialJourneyAgent


# ── Stream Consumer ───────────────────────────────────────────────────────────

class StreamConsumer:
    """
    Stateful stream consumer. Maintains one CustomerJourneyState per customer_id.
    Processes events in order and fires the agent on trigger conditions.
    """

    def __init__(
        self,
        agent: FinancialJourneyAgent,
        customer_lookup: dict,
        verbose: bool = True,
    ):
        self.agent = agent
        self.customer_lookup = customer_lookup     # customer_id → customer profile
        self.state_store: dict = {}               # customer_id → CustomerJourneyState
        self.recommendations: list = []           # accumulated recommendations
        self.verbose = verbose

        # Stats
        self.events_processed = 0
        self.agent_calls = 0
        self.trigger_counts = defaultdict(int)
        self.stage_transitions = []

    def _get_or_create_state(self, customer_id: str) -> CustomerJourneyState:
        if customer_id not in self.state_store:
            profile = self.customer_lookup.get(customer_id, {})
            state = CustomerJourneyState(
                customer_id=customer_id,
                segment=profile.get("segment", "accumulation"),
                age=profile.get("age", 0),
                risk_profile=profile.get("risk_profile", "moderate"),
                channel_preference=profile.get("channel_preference", "web_primary"),
                life_event_trigger=profile.get("life_event_trigger"),
                advisor_assigned=profile.get("advisor_assigned", False),
                estimated_investable_assets=profile.get("estimated_investable_assets", 0),
                estimated_annual_income=profile.get("estimated_annual_income", 0),
            )
            self.state_store[customer_id] = state
        return self.state_store[customer_id]

    def process_event(self, event: dict) -> dict | None:
        """
        Process a single event from the stream.
        Returns a recommendation dict if the agent was triggered, else None.
        """
        customer_id = event.get("customer_id")
        if not customer_id:
            return None

        # Get or initialize state
        state = self._get_or_create_state(customer_id)
        prev_stage = state.current_stage

        # Update state with this event
        state = update_state(state, event)
        self.events_processed += 1

        # Track stage transitions
        if state.stage_advanced_this_event:
            self.stage_transitions.append({
                "customer_id": customer_id,
                "from_stage": prev_stage,
                "to_stage": state.current_stage,
                "timestamp": event.get("timestamp"),
                "trigger_event": event.get("event_type"),
            })
            if self.verbose:
                print(
                    f"  📈 Stage advance: {customer_id[:8]}... "
                    f"{prev_stage} → {state.current_stage} "
                    f"(trigger: {event.get('event_type')})"
                )

        # Track trigger counts
        for trigger in state.active_triggers:
            self.trigger_counts[trigger] += 1

        # Check if agent should be called
        if should_trigger_agent(state):
            state_dict = state_to_context_dict(state)
            triggers = state.active_triggers

            # Use highest-priority trigger as primary
            priority_order = [
                "application_abandoned", "quote_completed",
                "advisor_meeting_done", "stage_advanced",
                "high_intent_spike", "multi_channel_spike",
                "life_event_detected",
            ]
            primary_trigger = next(
                (t for t in priority_order if t in triggers), triggers[0]
            )

            if self.verbose:
                print(
                    f"  🤖 Agent triggered: {customer_id[:8]}... "
                    f"| trigger: {primary_trigger} "
                    f"| stage: {state.current_stage}"
                )

            recommendation = self.agent.recommend(state_dict, primary_trigger)
            self.recommendations.append(recommendation)
            self.agent_calls += 1
            return recommendation

        return None

    def run(
        self,
        events_path: str,
        max_events: int = None,
        filter_customer_id: str = None,
        output_path: str = None,
    ) -> list:
        """
        Process the full event stream from events.jsonl.

        Args:
            events_path:        Path to events.jsonl
            max_events:         Stop after N events (for testing)
            filter_customer_id: Only process events for one customer
            output_path:        Write recommendations to this JSONL file

        Returns:
            List of all generated recommendations
        """
        print(f"\n{'='*60}")
        print(f"STREAM CONSUMER STARTING")
        print(f"Source: {events_path}")
        if max_events:
            print(f"Max events: {max_events:,}")
        if filter_customer_id:
            print(f"Filter: customer {filter_customer_id}")
        print(f"{'='*60}\n")

        out_file = open(output_path, "w") if output_path else None

        try:
            with open(events_path) as f:
                for line_num, line in enumerate(f):
                    if max_events and line_num >= max_events:
                        break

                    line = line.strip()
                    if not line:
                        continue

                    event = json.loads(line)

                    # Filter to single customer if requested
                    if filter_customer_id and event.get("customer_id") != filter_customer_id:
                        continue

                    recommendation = self.process_event(event)

                    if recommendation and out_file:
                        out_file.write(json.dumps(recommendation) + "\n")

                    # Progress indicator every 500 events
                    if self.verbose and self.events_processed % 500 == 0 and self.events_processed > 0:
                        print(
                            f"  ⚙️  Processed {self.events_processed:,} events | "
                            f"Customers: {len(self.state_store):,} | "
                            f"Agent calls: {self.agent_calls}"
                        )
        finally:
            if out_file:
                out_file.close()

        return self.recommendations

    def print_summary(self):
        """Print a run summary."""
        print(f"\n{'='*60}")
        print("STREAM CONSUMER SUMMARY")
        print(f"{'='*60}")
        print(f"Events processed:    {self.events_processed:,}")
        print(f"Unique customers:    {len(self.state_store):,}")
        print(f"Agent calls fired:   {self.agent_calls}")
        print(f"Stage transitions:   {len(self.stage_transitions)}")

        if self.trigger_counts:
            print(f"\nTrigger breakdown:")
            for trigger, count in sorted(self.trigger_counts.items(), key=lambda x: -x[1]):
                print(f"  {trigger:<35} {count:>5}")

        if self.stage_transitions:
            print(f"\nStage transitions (last 5):")
            for t in self.stage_transitions[-5:]:
                print(f"  {t['customer_id'][:8]}... | {t['from_stage']:15} → {t['to_stage']:15} | via {t['trigger_event']}")

        if self.recommendations:
            print(f"\nRecommendation urgency breakdown:")
            from collections import Counter
            urgency_counts = Counter(r.get("urgency", "unknown") for r in self.recommendations)
            for k, v in sorted(urgency_counts.items(), key=lambda x: -x[1]):
                print(f"  {k:<35} {v:>4}")

            print(f"\nAction type breakdown:")
            action_counts = Counter(r.get("action_type", "unknown") for r in self.recommendations)
            for k, v in sorted(action_counts.items(), key=lambda x: -x[1]):
                print(f"  {k:<35} {v:>4}")


# ── Pretty Printer ────────────────────────────────────────────────────────────

def print_recommendation(rec: dict, index: int = 1):
    """Print a recommendation in a clean, readable format."""
    meta = rec.get("_meta", {})
    msg = rec.get("message_draft", {})
    divider = "─" * 60

    print(f"\n{'='*60}")
    print(f"RECOMMENDATION #{index}")
    print(f"{'='*60}")
    print(f"Customer:      {meta.get('customer_id', 'unknown')[:16]}...")
    print(f"Stage:         {meta.get('journey_stage', 'unknown')}")
    print(f"Trigger:       {meta.get('trigger', 'unknown')}")
    print(f"LLM Mode:      {meta.get('llm_mode', 'unknown')}")
    print(divider)
    print(f"ACTION:        {rec.get('recommended_action', 'n/a')}")
    print(f"Type:          {rec.get('action_type', 'n/a')}")
    print(f"Channel:       {rec.get('target_channel', 'n/a')}")
    print(f"Urgency:       {rec.get('urgency', 'n/a')}")
    print(f"Product:       {rec.get('primary_product', 'n/a')}")
    print(f"Compliance:    {rec.get('compliance_flag', 'n/a')}")
    print(divider)
    if msg.get("subject"):
        print(f"SUBJECT:       {msg['subject']}")
    print(f"MESSAGE DRAFT:\n{msg.get('body', 'n/a')}")
    print(divider)
    print(f"ADVISOR BRIEFING:\n{rec.get('advisor_briefing', 'n/a')}")
    print(divider)
    print(f"REASONING:\n{rec.get('reasoning', 'n/a')}")
    print(f"WATCH FOR:     {rec.get('watch_for_next', 'n/a')}")
    print(f"DOCS USED:     {', '.join(meta.get('retrieved_doc_titles', []))}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run the Financial Journey Stream Consumer")
    parser.add_argument("--data-dir",      default="./data",                   help="Data directory")
    parser.add_argument("--max-events",    type=int, default=None,             help="Process first N events only")
    parser.add_argument("--customer-id",   default=None,                       help="Trace a single customer")
    parser.add_argument("--triggers-only", action="store_true",                help="Only print trigger events")
    parser.add_argument("--output",        default="./data/recommendations.jsonl", help="Output recommendations path")
    parser.add_argument("--show-recs",     type=int, default=5,                help="How many recommendations to print (0=all)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    # ── Load customer profiles ────────────────────────────────────────────────
    print("Loading customer profiles...")
    with open(data_dir / "customers.json") as f:
        customers = json.load(f)
    customer_lookup = {c["customer_id"]: c for c in customers}
    print(f"  ✅ {len(customer_lookup):,} customers loaded")

    # ── Initialize RAG retriever ──────────────────────────────────────────────
    print("Building RAG index...")
    retriever = RAGRetriever(str(data_dir / "knowledge_base.jsonl"))

    # ── Initialize agent ──────────────────────────────────────────────────────
    agent = FinancialJourneyAgent(retriever=retriever)

    # ── Run consumer ──────────────────────────────────────────────────────────
    consumer = StreamConsumer(
        agent=agent,
        customer_lookup=customer_lookup,
        verbose=not args.triggers_only,
    )

    recommendations = consumer.run(
        events_path=str(data_dir / "events.jsonl"),
        max_events=args.max_events,
        filter_customer_id=args.customer_id,
        output_path=args.output,
    )

    # ── Print summary ─────────────────────────────────────────────────────────
    consumer.print_summary()

    # ── Print sample recommendations ──────────────────────────────────────────
    if recommendations:
        n_to_show = len(recommendations) if args.show_recs == 0 else min(args.show_recs, len(recommendations))
        print(f"\n\n{'='*60}")
        print(f"SAMPLE RECOMMENDATIONS (showing {n_to_show} of {len(recommendations)})")
        print(f"{'='*60}")
        for i, rec in enumerate(recommendations[:n_to_show], 1):
            print_recommendation(rec, i)

    print(f"\n✅ Recommendations written to: {args.output}")


if __name__ == "__main__":
    main()
