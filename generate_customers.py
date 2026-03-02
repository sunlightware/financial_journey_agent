"""
generate_customers.py
=====================
Generates realistic synthetic customer profiles for the
Real-Time Financial Journey Intelligence Agent project.

Segments modeled:
  - Pre-Retirement (50–64): researching annuities, guaranteed income, CDs
  - Near-Retirement (65–74): wealth management, income annuities
  - Accumulation (35–49): CDs, investment accounts, early wealth planning

Each customer has:
  - Demographics + financial snapshot
  - Primary product interest + assigned journey stage
  - Channel preferences (web, mobile, advisor, phone)
  - Risk profile and life event triggers

Output: customers.json, customers.csv
"""

import json
import random
import uuid
import csv
from datetime import datetime, timedelta

random.seed(42)

# ── Constants ─────────────────────────────────────────────────────────────────

FIRST_NAMES = [
    "James","Mary","Robert","Patricia","John","Jennifer","Michael","Linda",
    "David","Barbara","William","Susan","Richard","Jessica","Joseph","Sarah",
    "Thomas","Karen","Charles","Lisa","Christopher","Nancy","Daniel","Betty",
    "Matthew","Margaret","Anthony","Sandra","Mark","Ashley","Donald","Dorothy",
    "Steven","Kimberly","Paul","Emily","Andrew","Donna","Kenneth","Michelle",
    "George","Carol","Joshua","Amanda","Kevin","Melissa","Brian","Deborah",
    "Timothy","Stephanie"
]

LAST_NAMES = [
    "Smith","Johnson","Williams","Brown","Jones","Garcia","Miller","Davis",
    "Rodriguez","Martinez","Hernandez","Lopez","Gonzalez","Wilson","Anderson",
    "Thomas","Taylor","Moore","Jackson","Martin","Lee","Perez","Thompson",
    "White","Harris","Sanchez","Clark","Ramirez","Lewis","Robinson","Walker",
    "Young","Allen","King","Wright","Scott","Torres","Nguyen","Hill","Flores",
    "Green","Adams","Nelson","Baker","Hall","Rivera","Campbell","Mitchell",
    "Carter","Roberts"
]

STATES = ["NY","CA","TX","FL","IL","PA","OH","GA","NC","MI","NJ","VA","WA","AZ","MA"]

SEGMENTS = {
    "pre_retirement": {
        "age_range": (50, 64),
        "weight": 0.40,
        "primary_interests": ["fixed_annuity", "cd_rates", "deferred_income_annuity", "wealth_management"],
        "typical_assets": (150_000, 850_000),
        "typical_income": (75_000, 200_000),
    },
    "near_retirement": {
        "age_range": (65, 74),
        "weight": 0.30,
        "primary_interests": ["income_annuity", "fixed_annuity", "wealth_management", "guaranteed_income"],
        "typical_assets": (250_000, 1_500_000),
        "typical_income": (55_000, 180_000),
    },
    "accumulation": {
        "age_range": (35, 49),
        "weight": 0.30,
        "primary_interests": ["cd_rates", "brokerage_account", "wealth_management", "term_life"],
        "typical_assets": (25_000, 400_000),
        "typical_income": (60_000, 175_000),
    },
}

JOURNEY_STAGES = ["awareness", "consideration", "intent", "decision", "post_purchase"]

STAGE_WEIGHTS_BY_SEGMENT = {
    "pre_retirement":  [0.15, 0.35, 0.30, 0.15, 0.05],
    "near_retirement": [0.10, 0.25, 0.35, 0.20, 0.10],
    "accumulation":    [0.30, 0.35, 0.20, 0.10, 0.05],
}

RISK_PROFILES = ["conservative", "moderate_conservative", "moderate", "moderate_aggressive", "aggressive"]

RISK_BY_SEGMENT = {
    "pre_retirement":  [0.25, 0.35, 0.25, 0.10, 0.05],
    "near_retirement": [0.40, 0.35, 0.18, 0.05, 0.02],
    "accumulation":    [0.10, 0.20, 0.35, 0.25, 0.10],
}

LIFE_EVENTS = [
    "recent_retirement", "approaching_retirement", "inheritance_received",
    "job_change", "divorce", "spouse_death", "child_college_complete",
    "home_sold", "business_sale", None, None, None  # None = no recent life event
]

CHANNEL_PREFERENCES = ["web_primary", "mobile_primary", "advisor_primary", "mixed_digital", "phone_primary"]

CHANNEL_WEIGHTS_BY_SEGMENT = {
    "pre_retirement":  [0.30, 0.20, 0.25, 0.15, 0.10],
    "near_retirement": [0.20, 0.10, 0.35, 0.15, 0.20],
    "accumulation":    [0.35, 0.30, 0.15, 0.15, 0.05],
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def weighted_choice(options, weights):
    return random.choices(options, weights=weights, k=1)[0]

def rand_int_range(lo, hi):
    return random.randint(lo, hi)

def rand_float_range(lo, hi, decimals=2):
    return round(random.uniform(lo, hi), decimals)

def random_date_within(days_back=730):
    """Random datetime within the last N days."""
    offset = random.randint(0, days_back)
    return (datetime.utcnow() - timedelta(days=offset)).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── Customer Generator ────────────────────────────────────────────────────────

def generate_customer(segment_name: str, segment_cfg: dict) -> dict:
    age = rand_int_range(*segment_cfg["age_range"])
    first = random.choice(FIRST_NAMES)
    last = random.choice(LAST_NAMES)
    assets = rand_int_range(*segment_cfg["typical_assets"])
    income = rand_int_range(*segment_cfg["typical_income"])
    primary_interest = random.choice(segment_cfg["primary_interests"])
    journey_stage = weighted_choice(JOURNEY_STAGES, STAGE_WEIGHTS_BY_SEGMENT[segment_name])
    risk_profile = weighted_choice(RISK_PROFILES, RISK_BY_SEGMENT[segment_name])
    channel_pref = weighted_choice(CHANNEL_PREFERENCES, CHANNEL_WEIGHTS_BY_SEGMENT[segment_name])
    life_event = random.choice(LIFE_EVENTS)

    # Advisor assigned only to some customers (more likely near-retirement)
    advisor_assigned = random.random() < (0.60 if segment_name == "near_retirement" else 0.30)

    # Time-since-first-touch in days — further along in journey = longer relationship
    stage_idx = JOURNEY_STAGES.index(journey_stage)
    days_since_first_touch = rand_int_range(stage_idx * 10, stage_idx * 45 + 30)

    return {
        "customer_id": str(uuid.uuid4()),
        "first_name": first,
        "last_name": last,
        "age": age,
        "state": random.choice(STATES),
        "segment": segment_name,
        "primary_product_interest": primary_interest,
        "journey_stage": journey_stage,
        "risk_profile": risk_profile,
        "channel_preference": channel_pref,
        "estimated_investable_assets": assets,
        "estimated_annual_income": income,
        "life_event_trigger": life_event,
        "advisor_assigned": advisor_assigned,
        "days_since_first_touch": days_since_first_touch,
        "first_touch_date": (datetime.utcnow() - timedelta(days=days_since_first_touch)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "created_at": random_date_within(365),
    }


def generate_customers(n: int = 500) -> list:
    customers = []
    segment_names = list(SEGMENTS.keys())
    segment_weights = [SEGMENTS[s]["weight"] for s in segment_names]

    for _ in range(n):
        seg_name = weighted_choice(segment_names, segment_weights)
        seg_cfg = SEGMENTS[seg_name]
        customers.append(generate_customer(seg_name, seg_cfg))

    return customers


# ── Output ────────────────────────────────────────────────────────────────────

def save_customers(customers: list, output_dir: str = "."):
    # JSON
    with open(f"{output_dir}/customers.json", "w") as f:
        json.dump(customers, f, indent=2)

    # CSV
    if customers:
        keys = customers[0].keys()
        with open(f"{output_dir}/customers.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(customers)

    print(f"✅ Generated {len(customers)} customers → {output_dir}/customers.json + .csv")


if __name__ == "__main__":
    import os, sys
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(output_dir, exist_ok=True)
    customers = generate_customers(500)
    save_customers(customers, output_dir)

    # Quick summary
    from collections import Counter
    seg_counts = Counter(c["segment"] for c in customers)
    stage_counts = Counter(c["journey_stage"] for c in customers)
    print("\nSegment breakdown:", dict(seg_counts))
    print("Stage breakdown:  ", dict(stage_counts))
