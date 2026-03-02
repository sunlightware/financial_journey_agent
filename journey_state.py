"""
journey_state.py
================
Defines the CustomerJourneyState — the stateful, rolling profile
maintained per customer as events are consumed from the stream.

This is the central data structure that:
  - Accumulates behavioral signals over time
  - Infers/updates journey stage based on signal weights
  - Computes an intent score (0.0 – 1.0) per product
  - Tracks recency, frequency, and channel patterns
  - Flags trigger conditions that should fire the agent

Design note: Intentionally kept as plain Python dataclasses —
no ORM, no heavy framework. This slots cleanly into a Flink or
Spark Structured Streaming stateful operator (mapWithState / flatMapGroupsWithState).
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional
from collections import defaultdict


# ── Constants ─────────────────────────────────────────────────────────────────

JOURNEY_STAGES = ["awareness", "consideration", "intent", "decision", "post_purchase"]

# How much each event type contributes to advancing the intent score
# per product they're associated with
EVENT_INTENT_WEIGHTS = {
    "application_event":       1.00,
    "quote_tool_interaction":  0.75,
    "advisor_interaction":     0.70,
    "document_download":       0.50,
    "calculator_used":         0.45,
    "support_chat":            0.30,
    "page_view":               0.10,
    "email_engagement":        0.08,
}

# Sub-signals that amplify intent weight
INTENT_AMPLIFIERS = {
    # quote_tool status amplifiers
    "completed": 1.5,
    "progressed": 1.2,
    "abandoned":  0.6,   # abandonment is a signal but weaker
    # document intent signals
    "high":   1.4,
    "medium": 1.0,
    "low":    0.7,
    # email engagement
    "clicked":  1.3,
    "opened":   1.0,
    "ignored":  0.3,
}

# Stage transition thresholds — cumulative intent score needed to enter stage
STAGE_THRESHOLDS = {
    "awareness":      0.0,
    "consideration":  1.5,
    "intent":         4.0,
    "decision":       8.0,
    "post_purchase": 12.0,
}

# Agent trigger conditions — when to fire a recommendation
TRIGGER_CONDITIONS = {
    "quote_completed":         "Customer completed a quote tool — high urgency",
    "application_abandoned":   "Application started but abandoned — immediate re-engagement",
    "high_intent_spike":       "Intent score jumped >2.0 in a single session",
    "advisor_meeting_done":    "Advisor meeting completed — proposal/follow-up needed",
    "stage_advanced":          "Customer advanced to a new journey stage",
    "re_engagement_window":    "No activity for 14+ days — re-engagement opportunity",
    "life_event_detected":     "Life event trigger present with rising engagement",
    "multi_channel_spike":     "Customer engaged across 3+ channels in 7 days",
}


# ── State Dataclass ───────────────────────────────────────────────────────────

@dataclass
class CustomerJourneyState:
    """
    Rolling state maintained per customer across all stream events.
    One instance per customer_id, updated incrementally on each event.
    """

    # Identity
    customer_id: str
    segment: str                        # accumulation | pre_retirement | near_retirement
    age: int = 0
    risk_profile: str = "moderate"
    channel_preference: str = "web_primary"
    life_event_trigger: Optional[str] = None
    advisor_assigned: bool = False
    estimated_investable_assets: int = 0
    estimated_annual_income: int = 0

    # Journey stage tracking
    current_stage: str = "awareness"
    previous_stage: Optional[str] = None
    stage_advanced_this_event: bool = False

    # Intent scoring — per product
    intent_scores: dict = field(default_factory=lambda: defaultdict(float))

    # Engagement counters (total, ever)
    total_events: int = 0
    page_views: int = 0
    quote_attempts: int = 0
    quotes_completed: int = 0
    documents_downloaded: int = 0
    calculators_used: int = 0
    support_chats: int = 0
    advisor_interactions: int = 0
    applications_started: int = 0
    applications_submitted: int = 0
    email_opens: int = 0
    email_clicks: int = 0

    # Recency tracking
    last_event_timestamp: Optional[str] = None
    last_event_type: Optional[str] = None
    last_active_channel: Optional[str] = None
    first_seen_timestamp: Optional[str] = None
    days_since_last_activity: float = 0.0

    # Session tracking (current/recent session)
    current_session_id: Optional[str] = None
    current_session_event_count: int = 0
    total_sessions: int = 0
    channels_used_last_7_days: set = field(default_factory=set)

    # Product interest signals
    products_engaged: dict = field(default_factory=lambda: defaultdict(int))
    primary_product_interest: Optional[str] = None

    # Trigger flags (reset each event processing cycle)
    active_triggers: list = field(default_factory=list)

    # ── Deduplication flags ───────────────────────────────────────────────────
    # Prevents the same trigger from re-firing when the condition stays true
    # across multiple consecutive events.

    # multi_channel_spike: fire once ever (threshold crossed is a one-time event)
    multi_channel_spike_fired: bool = False

    # high_intent_spike: fire once per session (reset when session_id changes)
    high_intent_spike_fired_this_session: bool = False

    # life_event_detected: fire once ever
    life_event_fired: bool = False

    # advisor_meeting_done / quote_completed: fire per occurrence, but enforce
    # a minimum gap of MIN_COOLDOWN_EVENTS events between identical trigger types
    last_advisor_meeting_rec_at: int = 0   # total_events count when last fired
    last_quote_completed_rec_at: int = 0
    last_abandoned_rec_at: int = 0
    MIN_COOLDOWN_EVENTS: int = field(default=10, repr=False)

    # Intent score delta tracking (for spike detection)
    intent_score_this_session: float = 0.0
    peak_intent_product: Optional[str] = None

    # Raw event log (last N events for context window)
    recent_events: list = field(default_factory=list)
    MAX_RECENT_EVENTS: int = field(default=20, repr=False)


# ── State Updater ─────────────────────────────────────────────────────────────

def update_state(state: CustomerJourneyState, event: dict) -> CustomerJourneyState:
    """
    Apply a single event to the customer state.
    Returns the mutated state (in-place update, same object).
    This function is pure enough to be used inside a Flink/Spark stateful operator.
    """
    state.stage_advanced_this_event = False
    state.active_triggers = []

    event_type = event.get("event_type", "")
    channel = event.get("channel", "unknown")
    timestamp = event.get("timestamp", "")

    # ── Basic counters ────────────────────────────────────────────────────────
    state.total_events += 1
    state.last_event_type = event_type
    state.last_active_channel = channel
    state.last_event_timestamp = timestamp

    if state.first_seen_timestamp is None:
        state.first_seen_timestamp = timestamp

    # ── Session tracking ──────────────────────────────────────────────────────
    session_id = event.get("session_id")
    if session_id and session_id != state.current_session_id:
        state.current_session_id = session_id
        state.current_session_event_count = 0
        state.intent_score_this_session = 0.0
        state.high_intent_spike_fired_this_session = False   # reset per session
        state.total_sessions += 1
    state.current_session_event_count += 1

    # ── Recency ───────────────────────────────────────────────────────────────
    try:
        last_dt = datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%SZ")
        now = datetime.utcnow()
        state.days_since_last_activity = 0.0  # just received an event

        # 7-day channel tracking
        state.channels_used_last_7_days.add(channel)
    except (ValueError, TypeError):
        pass

    # ── Store recent event summary ────────────────────────────────────────────
    event_summary = {
        "type": event_type,
        "timestamp": timestamp,
        "channel": channel,
        "product": event.get("product_context") or event.get("product"),
    }
    state.recent_events.append(event_summary)
    if len(state.recent_events) > state.MAX_RECENT_EVENTS:
        state.recent_events.pop(0)

    # ── Event-specific updates ────────────────────────────────────────────────
    intent_delta = 0.0
    product_context = event.get("product_context") or event.get("product") or "general"

    if event_type == "page_view":
        state.page_views += 1
        state.products_engaged[product_context] += 1
        intent_delta = EVENT_INTENT_WEIGHTS["page_view"]

    elif event_type == "calculator_used":
        state.calculators_used += 1
        state.products_engaged[product_context] += 2
        intent_delta = EVENT_INTENT_WEIGHTS["calculator_used"]
        if event.get("result_saved"):
            intent_delta *= 1.3

    elif event_type == "document_download":
        state.documents_downloaded += 1
        signal_strength = event.get("intent_signal_strength", "medium")
        state.products_engaged[product_context] += 2
        intent_delta = EVENT_INTENT_WEIGHTS["document_download"] * INTENT_AMPLIFIERS.get(signal_strength, 1.0)

    elif event_type == "email_engagement":
        if event.get("opened"):
            state.email_opens += 1
            intent_delta = EVENT_INTENT_WEIGHTS["email_engagement"]
        if event.get("link_clicked"):
            state.email_clicks += 1
            intent_delta *= INTENT_AMPLIFIERS["clicked"]

    elif event_type == "support_chat":
        state.support_chats += 1
        intent_delta = EVENT_INTENT_WEIGHTS["support_chat"]
        if event.get("outcome") in ("escalated_to_advisor", "follow_up_scheduled"):
            intent_delta *= 1.4

    elif event_type == "quote_tool_interaction":
        state.quote_attempts += 1
        status = event.get("status", "started")
        amplifier = INTENT_AMPLIFIERS.get(status, 1.0)
        intent_delta = EVENT_INTENT_WEIGHTS["quote_tool_interaction"] * amplifier
        state.products_engaged[product_context] += 3

        if status == "completed":
            state.quotes_completed += 1
            events_since_last = state.total_events - state.last_quote_completed_rec_at
            if events_since_last >= state.MIN_COOLDOWN_EVENTS:
                state.active_triggers.append("quote_completed")
                state.last_quote_completed_rec_at = state.total_events

    elif event_type == "advisor_interaction":
        state.advisor_interactions += 1
        state.advisor_assigned = True
        intent_delta = EVENT_INTENT_WEIGHTS["advisor_interaction"]
        if event.get("interaction_type") == "meeting_completed":
            events_since_last = state.total_events - state.last_advisor_meeting_rec_at
            if events_since_last >= state.MIN_COOLDOWN_EVENTS:
                state.active_triggers.append("advisor_meeting_done")
                state.last_advisor_meeting_rec_at = state.total_events

    elif event_type == "application_event":
        app_status = event.get("status", "started")
        if app_status == "started":
            state.applications_started += 1
            intent_delta = EVENT_INTENT_WEIGHTS["application_event"] * 0.6
        elif app_status == "submitted":
            state.applications_submitted += 1
            intent_delta = EVENT_INTENT_WEIGHTS["application_event"]
            state.products_engaged[product_context] += 5
        elif app_status == "abandoned":
            events_since_last = state.total_events - getattr(state, 'last_abandoned_rec_at', 0)
            if events_since_last >= state.MIN_COOLDOWN_EVENTS:
                state.active_triggers.append("application_abandoned")
                state.last_abandoned_rec_at = state.total_events
            intent_delta = EVENT_INTENT_WEIGHTS["application_event"] * 0.3

    # ── Apply intent delta ────────────────────────────────────────────────────
    if intent_delta > 0 and product_context:
        state.intent_scores[product_context] += intent_delta
        state.intent_score_this_session += intent_delta

        # Session intent spike detection — fire once per session only
        if (state.intent_score_this_session > 2.0
                and not state.high_intent_spike_fired_this_session):
            state.active_triggers.append("high_intent_spike")
            state.high_intent_spike_fired_this_session = True

    # ── Derive primary product interest ──────────────────────────────────────
    if state.products_engaged:
        state.primary_product_interest = max(state.products_engaged, key=state.products_engaged.get)

    state.peak_intent_product = (
        max(state.intent_scores, key=state.intent_scores.get)
        if state.intent_scores else None
    )

    # ── Stage inference ───────────────────────────────────────────────────────
    total_intent = sum(state.intent_scores.values())
    inferred_stage = "awareness"
    for stage in reversed(JOURNEY_STAGES):
        if total_intent >= STAGE_THRESHOLDS[stage]:
            inferred_stage = stage
            break

    if inferred_stage != state.current_stage:
        state.previous_stage = state.current_stage
        state.current_stage = inferred_stage
        state.stage_advanced_this_event = True
        state.active_triggers.append("stage_advanced")

    # ── Multi-channel trigger — fire once only ────────────────────────────────
    if (len(state.channels_used_last_7_days) >= 3
            and not state.multi_channel_spike_fired):
        state.active_triggers.append("multi_channel_spike")
        state.multi_channel_spike_fired = True

    # ── Life event + engagement trigger — fire once only ─────────────────────
    if (state.life_event_trigger
            and state.total_events >= 5
            and not state.life_event_fired):
        state.active_triggers.append("life_event_detected")
        state.life_event_fired = True

    # Deduplicate triggers
    state.active_triggers = list(dict.fromkeys(state.active_triggers))

    return state


def state_to_context_dict(state: CustomerJourneyState) -> dict:
    """
    Serialize state to a clean dict for the agent's context window.
    Converts sets to lists and defaultdicts to regular dicts.
    """
    return {
        "customer_id": state.customer_id,
        "segment": state.segment,
        "age": state.age,
        "risk_profile": state.risk_profile,
        "channel_preference": state.channel_preference,
        "life_event_trigger": state.life_event_trigger,
        "advisor_assigned": state.advisor_assigned,
        "estimated_investable_assets": state.estimated_investable_assets,
        "estimated_annual_income": state.estimated_annual_income,
        "current_stage": state.current_stage,
        "previous_stage": state.previous_stage,
        "stage_advanced_this_event": state.stage_advanced_this_event,
        "intent_scores": dict(state.intent_scores),
        "primary_product_interest": state.primary_product_interest,
        "peak_intent_product": state.peak_intent_product,
        "active_triggers": state.active_triggers,
        "engagement_summary": {
            "total_events": state.total_events,
            "total_sessions": state.total_sessions,
            "page_views": state.page_views,
            "quote_attempts": state.quote_attempts,
            "quotes_completed": state.quotes_completed,
            "documents_downloaded": state.documents_downloaded,
            "calculators_used": state.calculators_used,
            "support_chats": state.support_chats,
            "advisor_interactions": state.advisor_interactions,
            "applications_started": state.applications_started,
            "applications_submitted": state.applications_submitted,
            "email_opens": state.email_opens,
            "email_clicks": state.email_clicks,
        },
        "last_event_type": state.last_event_type,
        "last_active_channel": state.last_active_channel,
        "channels_used_last_7_days": list(state.channels_used_last_7_days),
        "days_since_last_activity": state.days_since_last_activity,
        "recent_events": state.recent_events[-10:],
    }


def should_trigger_agent(state: CustomerJourneyState) -> bool:
    """
    Determines whether the current event warrants calling the agent.
    Not every event needs a recommendation — only meaningful signal changes.
    """
    if not state.active_triggers:
        return False

    # High-priority triggers: always fire
    HIGH_PRIORITY = {"quote_completed", "application_abandoned", "advisor_meeting_done"}
    if any(t in HIGH_PRIORITY for t in state.active_triggers):
        return True

    # Stage advancement: always fire
    if state.stage_advanced_this_event:
        return True

    # Intent spike: fire if customer is in consideration or beyond
    if "high_intent_spike" in state.active_triggers:
        if state.current_stage in ("consideration", "intent", "decision"):
            return True

    # Multi-channel: flag now ensures it only ever appears once in active_triggers
    if "multi_channel_spike" in state.active_triggers:
        return True

    return False
