"""
generate_events.py
==================
Generates a realistic stream of customer behavioral events for the
Real-Time Financial Journey Intelligence Agent project.

Produces Kafka-compatible JSON event records — each event is a
self-contained message you'd publish to a topic.

Event types modeled:
  page_view              - product/content page visited
  quote_tool_interaction - quote started, progressed, abandoned, or completed
  document_download      - brochure, rate sheet, prospectus, disclosure
  calculator_used        - retirement income, CD rate, annuity payout calculators
  support_chat           - chat initiated, resolved, escalated
  advisor_interaction    - meeting scheduled, completed, call logged
  email_engagement       - campaign email opened, link clicked
  application_event      - application started, saved, abandoned, submitted

Design principles:
  - Events are statistically coherent with customer journey stage
  - Customers further in the funnel generate deeper engagement events
  - Event sequences follow realistic time patterns (sessions, gaps)
  - Each event includes full context for stateful stream processing

Output: events.jsonl (one JSON object per line — Kafka-native format)
        events_summary.csv (flattened, for quick inspection)
"""

import json
import random
import uuid
from datetime import datetime, timedelta
from collections import defaultdict

random.seed(42)

# ── Event Catalog ─────────────────────────────────────────────────────────────

PAGE_VIEWS = {
    "cd_rates":               ["product", "cd_rates"],
    "fixed_annuity_overview": ["product", "fixed_annuity"],
    "income_annuity_overview":["product", "income_annuity"],
    "deferred_annuity_guide": ["content", "deferred_annuity"],
    "wealth_management_intro":["product", "wealth_management"],
    "guaranteed_income_guide":["content", "guaranteed_income"],
    "retirement_planning_101":["content", "education"],
    "advisor_find_one":       ["conversion", "advisor"],
    "rate_comparison":        ["product", "cd_rates"],
    "faq_annuities":          ["content", "education"],
    "pricing_wealth_mgmt":    ["conversion", "wealth_management"],
    "testimonials":           ["social_proof", "general"],
    "about_us":               ["informational", "general"],
    "contact_us":             ["conversion", "general"],
    "portfolio_options":      ["product", "wealth_management"],
}

DOCUMENTS = [
    {"name": "fixed_annuity_brochure",      "product": "fixed_annuity",    "intent_signal": "medium"},
    {"name": "income_annuity_rate_sheet",   "product": "income_annuity",   "intent_signal": "high"},
    {"name": "cd_rate_schedule",            "product": "cd_rates",          "intent_signal": "medium"},
    {"name": "wealth_mgmt_overview",        "product": "wealth_management", "intent_signal": "low"},
    {"name": "annuity_disclosure_document", "product": "fixed_annuity",    "intent_signal": "high"},
    {"name": "retirement_income_guide",     "product": "guaranteed_income", "intent_signal": "medium"},
    {"name": "tax_advantages_of_annuities", "product": "fixed_annuity",    "intent_signal": "medium"},
    {"name": "beneficiary_options_guide",   "product": "income_annuity",   "intent_signal": "high"},
]

CALCULATORS = [
    {"name": "retirement_income_calculator",    "product": "income_annuity",    "engagement": "high"},
    {"name": "cd_rate_comparison_tool",         "product": "cd_rates",           "engagement": "medium"},
    {"name": "annuity_payout_estimator",        "product": "fixed_annuity",     "engagement": "high"},
    {"name": "wealth_growth_projection",        "product": "wealth_management", "engagement": "medium"},
    {"name": "social_security_optimizer",       "product": "guaranteed_income", "engagement": "high"},
    {"name": "required_minimum_distribution",   "product": "income_annuity",    "engagement": "medium"},
]

EMAIL_CAMPAIGNS = [
    {"campaign": "cd_rate_alert",           "product": "cd_rates"},
    {"campaign": "retirement_readiness_101","product": "education"},
    {"campaign": "annuity_awareness_series","product": "fixed_annuity"},
    {"campaign": "advisor_intro_offer",     "product": "wealth_management"},
    {"campaign": "guaranteed_income_guide", "product": "income_annuity"},
    {"campaign": "rate_lock_reminder",      "product": "cd_rates"},
    {"campaign": "year_end_planning",       "product": "general"},
]

# Journey stage → event type probability weights
# Format: {event_type: weight}
STAGE_EVENT_WEIGHTS = {
    "awareness": {
        "page_view": 0.55,
        "email_engagement": 0.25,
        "calculator_used": 0.10,
        "support_chat": 0.05,
        "document_download": 0.05,
        "quote_tool_interaction": 0.00,
        "advisor_interaction": 0.00,
        "application_event": 0.00,
    },
    "consideration": {
        "page_view": 0.35,
        "email_engagement": 0.15,
        "calculator_used": 0.20,
        "document_download": 0.15,
        "support_chat": 0.08,
        "quote_tool_interaction": 0.05,
        "advisor_interaction": 0.02,
        "application_event": 0.00,
    },
    "intent": {
        "page_view": 0.20,
        "email_engagement": 0.10,
        "calculator_used": 0.15,
        "document_download": 0.10,
        "support_chat": 0.10,
        "quote_tool_interaction": 0.20,
        "advisor_interaction": 0.10,
        "application_event": 0.05,
    },
    "decision": {
        "page_view": 0.10,
        "email_engagement": 0.05,
        "calculator_used": 0.05,
        "document_download": 0.10,
        "support_chat": 0.10,
        "quote_tool_interaction": 0.20,
        "advisor_interaction": 0.25,
        "application_event": 0.15,
    },
    "post_purchase": {
        "page_view": 0.20,
        "email_engagement": 0.25,
        "support_chat": 0.20,
        "advisor_interaction": 0.25,
        "calculator_used": 0.05,
        "document_download": 0.05,
        "quote_tool_interaction": 0.00,
        "application_event": 0.00,
    },
}


# ── Event Builders ────────────────────────────────────────────────────────────

def make_page_view(customer, ts):
    page_key = random.choice(list(PAGE_VIEWS.keys()))
    page_meta = PAGE_VIEWS[page_key]
    return {
        "event_type": "page_view",
        "page": page_key,
        "page_category": page_meta[0],
        "product_context": page_meta[1],
        "time_on_page_seconds": random.randint(15, 420),
        "referrer": random.choice(["google_search", "email_campaign", "direct", "social", "advisor_link", "internal"]),
        "device": random.choice(["desktop", "desktop", "mobile", "tablet"]),
    }

def make_quote_tool(customer, ts):
    statuses = ["started", "progressed", "abandoned", "completed"]
    # Weight completion toward higher-intent stages
    stage = customer["journey_stage"]
    if stage in ("intent", "decision"):
        weights = [0.20, 0.25, 0.25, 0.30]
    else:
        weights = [0.30, 0.30, 0.30, 0.10]
    status = random.choices(statuses, weights=weights, k=1)[0]
    product = customer["primary_product_interest"]
    quote_amount = random.randint(25_000, min(customer["estimated_investable_assets"], 500_000))
    quote_amount = round(quote_amount / 5_000) * 5_000  # round to nearest 5k
    return {
        "event_type": "quote_tool_interaction",
        "product": product,
        "status": status,
        "quote_amount": quote_amount,
        "steps_completed": random.randint(1, 5) if status != "completed" else 5,
        "total_steps": 5,
    }

def make_document_download(customer, ts):
    doc = random.choice(DOCUMENTS)
    return {
        "event_type": "document_download",
        "document_name": doc["name"],
        "product_context": doc["product"],
        "intent_signal_strength": doc["intent_signal"],
    }

def make_calculator_used(customer, ts):
    calc = random.choice(CALCULATORS)
    return {
        "event_type": "calculator_used",
        "calculator_name": calc["name"],
        "product_context": calc["product"],
        "engagement_level": calc["engagement"],
        "inputs_provided": {
            "age": customer["age"],
            "investment_amount": random.randint(10_000, min(max(customer["estimated_investable_assets"], 10_001), 500_000)),
            "time_horizon_years": random.randint(5, 25),
        },
        "result_viewed": random.random() > 0.15,
        "result_saved": random.random() > 0.70,
    }

def make_support_chat(customer, ts):
    topics = [
        "annuity_rates_question", "cd_terms_inquiry", "account_opening_help",
        "advisor_request", "product_comparison", "withdrawal_rules",
        "beneficiary_question", "tax_treatment_inquiry", "general_inquiry"
    ]
    outcomes = ["resolved", "resolved", "escalated_to_advisor", "transferred_to_phone", "follow_up_scheduled"]
    return {
        "event_type": "support_chat",
        "topic": random.choice(topics),
        "duration_seconds": random.randint(120, 900),
        "outcome": random.choice(outcomes),
        "satisfaction_score": random.choices([1,2,3,4,5], weights=[0.05,0.08,0.15,0.35,0.37], k=1)[0],
    }

def make_advisor_interaction(customer, ts):
    interaction_types = ["meeting_scheduled", "meeting_completed", "call_logged", "email_sent", "proposal_sent"]
    weights = [0.25, 0.30, 0.20, 0.15, 0.10]
    interaction_type = random.choices(interaction_types, weights=weights, k=1)[0]
    topics = [
        "portfolio_review", "annuity_recommendation", "income_planning",
        "cd_ladder_strategy", "risk_assessment", "onboarding", "follow_up"
    ]
    return {
        "event_type": "advisor_interaction",
        "interaction_type": interaction_type,
        "topic": random.choice(topics),
        "advisor_id": f"ADV-{random.randint(1000, 9999)}",
        "duration_minutes": random.randint(15, 90) if "meeting" in interaction_type else None,
        "next_action_set": random.random() > 0.30,
    }

def make_email_engagement(customer, ts):
    campaign = random.choice(EMAIL_CAMPAIGNS)
    opened = random.random() > 0.40
    clicked = opened and random.random() > 0.55
    return {
        "event_type": "email_engagement",
        "campaign_name": campaign["campaign"],
        "product_context": campaign["product"],
        "opened": opened,
        "link_clicked": clicked,
        "unsubscribed": not opened and random.random() > 0.97,
    }

def make_application_event(customer, ts):
    statuses = ["started", "saved_for_later", "abandoned", "submitted"]
    stage = customer["journey_stage"]
    if stage == "decision":
        weights = [0.20, 0.20, 0.20, 0.40]
    else:
        weights = [0.35, 0.25, 0.30, 0.10]
    status = random.choices(statuses, weights=weights, k=1)[0]
    product = customer["primary_product_interest"]
    return {
        "event_type": "application_event",
        "product": product,
        "status": status,
        "application_id": str(uuid.uuid4())[:8].upper(),
        "amount": round(random.randint(25_000, min(customer["estimated_investable_assets"], 500_000)) / 5_000) * 5_000,
        "completion_pct": 100 if status == "submitted" else random.randint(10, 85),
    }

EVENT_BUILDERS = {
    "page_view": make_page_view,
    "quote_tool_interaction": make_quote_tool,
    "document_download": make_document_download,
    "calculator_used": make_calculator_used,
    "support_chat": make_support_chat,
    "advisor_interaction": make_advisor_interaction,
    "email_engagement": make_email_engagement,
    "application_event": make_application_event,
}


# ── Session & Timeline Logic ──────────────────────────────────────────────────

def generate_sessions_for_customer(customer: dict) -> list:
    """
    Generate realistic event sessions for one customer.
    Session count and depth are governed by journey stage.
    """
    stage = customer["journey_stage"]
    stage_idx = ["awareness", "consideration", "intent", "decision", "post_purchase"].index(stage)

    # More sessions the further in the funnel
    num_sessions = random.randint(
        max(1, stage_idx),
        max(2, stage_idx * 3 + 2)
    )

    events = []
    days_back = customer["days_since_first_touch"]
    now = datetime.utcnow()
    stage_weights_dict = STAGE_EVENT_WEIGHTS[stage]
    event_types = list(stage_weights_dict.keys())
    event_weights = list(stage_weights_dict.values())

    current_time = now - timedelta(days=days_back)

    for session_num in range(num_sessions):
        # Advance time between sessions (1–30 days gap)
        gap_days = random.uniform(1, max(2, days_back // max(num_sessions, 1)))
        current_time += timedelta(days=gap_days)
        if current_time > now:
            current_time = now - timedelta(hours=random.randint(1, 48))

        # Events per session: 1–6
        events_in_session = random.randint(1, 6)
        session_id = str(uuid.uuid4())[:8]

        for event_num in range(events_in_session):
            current_time += timedelta(minutes=random.randint(1, 15))

            event_type = random.choices(event_types, weights=event_weights, k=1)[0]
            builder = EVENT_BUILDERS[event_type]
            payload = builder(customer, current_time)

            event = {
                "event_id": str(uuid.uuid4()),
                "customer_id": customer["customer_id"],
                "session_id": session_id,
                "session_event_sequence": event_num + 1,
                "timestamp": current_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "customer_segment": customer["segment"],
                "customer_journey_stage": customer["journey_stage"],
                "channel": _infer_channel(customer, event_type),
                **payload,
            }
            events.append(event)

    return events


def _infer_channel(customer, event_type):
    pref = customer["channel_preference"]
    if event_type == "advisor_interaction":
        return "advisor"
    if event_type == "support_chat":
        return "web_chat"
    if event_type == "email_engagement":
        return "email"
    if pref == "mobile_primary":
        return random.choice(["mobile", "mobile", "web"])
    if pref == "advisor_primary":
        return random.choice(["web", "advisor", "phone"])
    if pref == "phone_primary":
        return random.choice(["phone", "phone", "web"])
    return random.choice(["web", "web", "mobile"])


# ── Main Generator ────────────────────────────────────────────────────────────

def generate_events(customers: list) -> list:
    all_events = []
    for customer in customers:
        customer_events = generate_sessions_for_customer(customer)
        all_events.extend(customer_events)

    # Sort by timestamp — as you'd consume from a Kafka topic
    all_events.sort(key=lambda e: e["timestamp"])
    return all_events


def save_events(events: list, output_dir: str = "."):
    import csv, os
    os.makedirs(output_dir, exist_ok=True)

    # JSONL — Kafka-native format, one message per line
    with open(f"{output_dir}/events.jsonl", "w") as f:
        for event in events:
            f.write(json.dumps(event) + "\n")

    # CSV summary (flatten nested fields)
    flat_events = []
    for e in events:
        flat = {k: v for k, v in e.items() if not isinstance(v, dict)}
        flat_events.append(flat)

    if flat_events:
        keys = set()
        for fe in flat_events:
            keys.update(fe.keys())
        keys = sorted(keys)
        with open(f"{output_dir}/events_summary.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(flat_events)

    print(f"✅ Generated {len(events)} events → {output_dir}/events.jsonl + events_summary.csv")


if __name__ == "__main__":
    import sys, os
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "."

    # Load customers
    customers_path = os.path.join(output_dir, "customers.json")
    if not os.path.exists(customers_path):
        print(f"❌ customers.json not found at {customers_path}. Run generate_customers.py first.")
        sys.exit(1)

    with open(customers_path) as f:
        customers = json.load(f)

    events = generate_events(customers)
    save_events(events, output_dir)

    # Summary stats
    from collections import Counter
    type_counts = Counter(e["event_type"] for e in events)
    stage_counts = Counter(e["customer_journey_stage"] for e in events)
    print("\nEvent type breakdown:")
    for k, v in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {k:<30} {v:>5}")
    print("\nEvents by journey stage:")
    for k, v in sorted(stage_counts.items(), key=lambda x: -x[1]):
        print(f"  {k:<20} {v:>5}")
    print(f"\nTotal unique customers with events: {len(set(e['customer_id'] for e in events))}")
