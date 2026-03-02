"""
dashboard.py
============
Streamlit dashboard for the Financial Journey Intelligence Agent.

Four tabs:
  1. Live Replay     — simulate the event stream in real time, watch state
                       update and agent recommendations fire
  2. Recommendations — browse all generated recommendations with filters
  3. Customer        — drill into one customer's full journey timeline
  4. Pipeline Stats  — summary charts and metrics

Run:
    streamlit run dashboard.py

Requirements:
    pip install streamlit plotly
    (pandas, scikit-learn already installed for the pipeline)
"""

import json
import time
import os
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Journey Intelligence Agent",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=DM+Sans:wght@300;400;500;600&display=swap');

/* Global */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Dark background tweak */
.stApp { background-color: #080c12; }
section[data-testid="stSidebar"] { background-color: #0d1420; border-right: 1px solid #1e2d42; }

/* Metric cards */
[data-testid="metric-container"] {
    background: #0d1420;
    border: 1px solid #1e2d42;
    border-radius: 6px;
    padding: 12px 16px;
}

/* Code / mono font */
code, pre, .mono {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px;
}

/* Urgency badge helpers */
.badge-immediate { background:#7f1d1d; color:#fca5a5; padding:2px 8px; border-radius:3px; font-size:11px; font-family:monospace; font-weight:600; }
.badge-sameday   { background:#78350f; color:#fcd34d; padding:2px 8px; border-radius:3px; font-size:11px; font-family:monospace; font-weight:600; }
.badge-48h       { background:#1e3a5f; color:#93c5fd; padding:2px 8px; border-radius:3px; font-size:11px; font-family:monospace; font-weight:600; }
.badge-week      { background:#1a2e1a; color:#86efac; padding:2px 8px; border-radius:3px; font-size:11px; font-family:monospace; font-weight:600; }

/* Rec card */
.rec-card {
    background: #0d1420;
    border: 1px solid #1e2d42;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 12px;
}
.rec-card-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    font-weight: 600;
    color: #e2e8f0;
    margin-bottom: 6px;
}

/* Stage pill */
.stage-pill {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 20px;
    font-family: monospace;
    font-size: 11px;
    font-weight: 600;
}
.stage-awareness     { background: rgba(100,116,139,0.2); color: #94a3b8; }
.stage-consideration { background: rgba(59,130,246,0.2);  color: #93c5fd; }
.stage-intent        { background: rgba(139,92,246,0.2);  color: #c4b5fd; }
.stage-decision      { background: rgba(245,158,11,0.2);  color: #fcd34d; }
.stage-post_purchase { background: rgba(16,185,129,0.2);  color: #6ee7b7; }

/* Event stream row */
.event-row {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    padding: 4px 8px;
    border-radius: 3px;
    margin-bottom: 2px;
    border-left: 2px solid transparent;
}
.event-trigger { background: rgba(16,185,129,0.08); border-left-color: #10b981; color: #6ee7b7; }
.event-normal  { background: rgba(255,255,255,0.02); border-left-color: #1e2d42; color: #64748b; }
.event-stage   { background: rgba(59,130,246,0.08);  border-left-color: #3b82f6; color: #93c5fd; }
</style>
""", unsafe_allow_html=True)

# ── Data paths ────────────────────────────────────────────────────────────────
DATA_DIR = Path("data")

# ── Loaders (cached) ──────────────────────────────────────────────────────────
@st.cache_data
def load_customers():
    path = DATA_DIR / "customers.json"
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)

@st.cache_data
def load_events():
    path = DATA_DIR / "events.jsonl"
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]

@st.cache_data
def load_recommendations():
    path = DATA_DIR / "recommendations.jsonl"
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]

@st.cache_data
def load_knowledge_base():
    path = DATA_DIR / "knowledge_base.jsonl"
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]

# ── Helpers ───────────────────────────────────────────────────────────────────
URGENCY_ORDER = {
    "immediate (within 1hr)": 0,
    "same_day": 1,
    "within_48h": 2,
    "within_week": 3,
    "monitor": 4,
}

STAGE_COLORS = {
    "awareness":      "#64748b",
    "consideration":  "#3b82f6",
    "intent":         "#8b5cf6",
    "decision":       "#f59e0b",
    "post_purchase":  "#10b981",
}

EVENT_ICONS = {
    "page_view":               "👁",
    "quote_tool_interaction":  "📋",
    "document_download":       "📄",
    "calculator_used":         "🧮",
    "support_chat":            "💬",
    "advisor_interaction":     "🤝",
    "email_engagement":        "📧",
    "application_event":       "📝",
}

def urgency_badge(urgency):
    cls = {
        "immediate (within 1hr)": "badge-immediate",
        "same_day":               "badge-sameday",
        "within_48h":             "badge-48h",
        "within_week":            "badge-week",
    }.get(urgency, "badge-week")
    return f'<span class="{cls}">{urgency}</span>'

def stage_badge(stage):
    cls = f"stage-pill stage-{stage.replace(' ', '_')}"
    return f'<span class="{cls}">{stage}</span>'

def check_data_files():
    missing = []
    for f in ["customers.json", "events.jsonl", "knowledge_base.jsonl"]:
        if not (DATA_DIR / f).exists():
            missing.append(f)
    return missing

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ Journey Intelligence")
    st.markdown("---")

    missing = check_data_files()
    if missing:
        st.error(f"Missing data files: {', '.join(missing)}")
        st.code("python generate_all.py --output ./data")
        st.stop()

    customers = load_customers()
    events    = load_events()
    recs      = load_recommendations()

    st.markdown("### Pipeline Status")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Customers",  f"{len(customers):,}")
        st.metric("Events",     f"{len(events):,}")
    with col2:
        st.metric("KB Docs",    "15")
        st.metric("Agent Calls", f"{len(recs):,}" if recs else "—")

    if not recs:
        st.warning("No recommendations yet.")
        st.code("python stream_consumer.py\n  --data-dir ./data\n  --output ./data/recommendations.jsonl")

    st.markdown("---")
    st.markdown("### Navigation")
    page = st.radio(
        "View",
        ["⚡ Live Replay", "📋 Recommendations", "👤 Customer Explorer", "📊 Pipeline Stats"],
        label_visibility="collapsed",
    )

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — LIVE REPLAY
# ══════════════════════════════════════════════════════════════════════════════
if page == "⚡ Live Replay":

    st.markdown("## ⚡ Live Event Stream Replay")
    st.markdown("Simulate the stream consumer processing events in real time. Watch the state engine update customer journey stage and agent recommendations fire on trigger conditions.")

    # Controls
    col1, col2, col3, col4 = st.columns([2, 2, 2, 3])
    with col1:
        customer_lookup = {c["customer_id"]: c for c in customers}
        customer_ids = sorted({e["customer_id"] for e in events})
        selected_customer = st.selectbox(
            "Customer",
            customer_ids,
            format_func=lambda x: x[:16] + "...",
        )
    with col2:
        speed = st.select_slider(
            "Replay Speed",
            options=[0.05, 0.1, 0.2, 0.5, 1.0],
            value=0.2,
            format_func=lambda x: f"{x}s / event",
        )
    with col3:
        max_events = st.number_input("Max events", min_value=5, max_value=200, value=30, step=5)
    with col4:
        st.markdown("<br>", unsafe_allow_html=True)
        run_col, reset_col = st.columns(2)
        with run_col:
            run_btn = st.button("▶ Run Replay", type="primary", use_container_width=True)
        with reset_col:
            reset_btn = st.button("↺ Reset", use_container_width=True)

    if reset_btn:
        for k in ["replay_events", "replay_state", "replay_recs", "replay_done"]:
            if k in st.session_state:
                del st.session_state[k]
        st.rerun()

    # Layout
    left, right = st.columns([1, 1])

    with left:
        st.markdown("### 📡 Event Stream")
        stream_container = st.empty()

    with right:
        st.markdown("### 🧠 Customer State")
        state_container = st.empty()

    st.markdown("### 🤖 Agent Recommendations")
    rec_container = st.empty()

    # ── Replay execution ──────────────────────────────────────────────────────
    if run_btn or "replay_events" in st.session_state:

        # Import pipeline modules
        try:
            import sys
            sys.path.insert(0, str(Path(".")))
            from journey_state import (
                CustomerJourneyState, update_state,
                state_to_context_dict, should_trigger_agent
            )
            from rag_retriever import RAGRetriever
            from agent import FinancialJourneyAgent
        except ImportError as e:
            st.error(f"Import error: {e}. Make sure journey_state.py, rag_retriever.py, agent.py are in the project root.")
            st.stop()

        # Filter events for selected customer
        customer_events = [
            e for e in events
            if e["customer_id"] == selected_customer
        ][:max_events]

        if not customer_events:
            st.warning(f"No events found for customer {selected_customer[:16]}...")
            st.stop()

        profile = customer_lookup.get(selected_customer, {})

        # Init state
        state = CustomerJourneyState(
            customer_id=selected_customer,
            segment=profile.get("segment", "accumulation"),
            age=profile.get("age", 0),
            risk_profile=profile.get("risk_profile", "moderate"),
            channel_preference=profile.get("channel_preference", "web_primary"),
            life_event_trigger=profile.get("life_event_trigger"),
            advisor_assigned=profile.get("advisor_assigned", False),
            estimated_investable_assets=profile.get("estimated_investable_assets", 0),
            estimated_annual_income=profile.get("estimated_annual_income", 0),
        )

        # Init RAG + agent (cached via session state to avoid rebuilding)
        if "retriever" not in st.session_state:
            with st.spinner("Building RAG index..."):
                st.session_state.retriever = RAGRetriever("data/knowledge_base.jsonl")
        if "agent_obj" not in st.session_state:
            st.session_state.agent_obj = FinancialJourneyAgent(
                retriever=st.session_state.retriever, use_mock=True
            )

        retriever = st.session_state.retriever
        agent_obj = st.session_state.agent_obj

        event_log   = []
        recommendations_fired = []

        for i, event in enumerate(customer_events):
            prev_stage = state.current_stage
            state = update_state(state, event)
            stage_changed = state.stage_advanced_this_event

            event_type = event.get("event_type", "")
            icon = EVENT_ICONS.get(event_type, "·")
            ts   = event.get("timestamp", "")[:19].replace("T", " ")

            # Classify row
            if should_trigger_agent(state):
                row_class = "event-trigger"
                trigger_label = f" 🤖 {', '.join(state.active_triggers)}"
            elif stage_changed:
                row_class = "event-stage"
                trigger_label = f" 📈 {prev_stage} → {state.current_stage}"
            else:
                row_class = "event-normal"
                trigger_label = ""

            event_log.append(
                f'<div class="event-row {row_class}">'
                f'{icon} {event_type:<28} {ts}{trigger_label}'
                f'</div>'
            )

            # Render event stream (last 20)
            with stream_container:
                st.markdown(
                    "".join(event_log[-20:]),
                    unsafe_allow_html=True,
                )

            # Render state
            sd = state_to_context_dict(state)
            eng = sd.get("engagement_summary", {})
            intent_str = ", ".join(
                f"{p}: {s:.1f}"
                for p, s in sorted(sd["intent_scores"].items(), key=lambda x: -x[1])[:3]
            ) or "—"

            state_html = f"""
            <div style="font-family:'JetBrains Mono',monospace;font-size:11px;
                        background:#0d1420;border:1px solid #1e2d42;border-radius:8px;
                        padding:16px;line-height:2;">
              <div style="color:#94a3b8;font-size:10px;font-weight:600;
                          letter-spacing:.1em;text-transform:uppercase;margin-bottom:8px;">
                Customer Journey State
              </div>
              <div><span style="color:#4a5568">customer   </span>
                   <span style="color:#e2e8f0">{selected_customer[:20]}...</span></div>
              <div><span style="color:#4a5568">segment    </span>
                   <span style="color:#93c5fd">{sd['segment']}</span>
                   <span style="color:#4a5568"> · age </span>
                   <span style="color:#93c5fd">{sd['age']}</span></div>
              <div><span style="color:#4a5568">stage      </span>
                   {stage_badge(sd['current_stage'])}</div>
              <div><span style="color:#4a5568">intent     </span>
                   <span style="color:#fcd34d">{intent_str}</span></div>
              <div><span style="color:#4a5568">product    </span>
                   <span style="color:#c4b5fd">{sd.get('peak_intent_product') or '—'}</span></div>
              <div><span style="color:#4a5568">events     </span>
                   <span style="color:#e2e8f0">{eng.get('total_events',0)}</span>
                   <span style="color:#4a5568">  sessions </span>
                   <span style="color:#e2e8f0">{eng.get('total_sessions',0)}</span></div>
              <div><span style="color:#4a5568">quotes     </span>
                   <span style="color:#e2e8f0">{eng.get('quote_attempts',0)} attempted · {eng.get('quotes_completed',0)} completed</span></div>
              <div><span style="color:#4a5568">docs/calcs  </span>
                   <span style="color:#e2e8f0">{eng.get('documents_downloaded',0)} downloads · {eng.get('calculators_used',0)} calculators</span></div>
              <div><span style="color:#4a5568">advisor    </span>
                   <span style="color:#e2e8f0">{eng.get('advisor_interactions',0)} interactions</span></div>
              <div><span style="color:#4a5568">channels   </span>
                   <span style="color:#e2e8f0">{', '.join(sd.get('channels_used_last_7_days',[])) or '—'}</span></div>
              <div><span style="color:#4a5568">triggers   </span>
                   <span style="color:#f87171">{', '.join(sd.get('active_triggers',[])) or 'none'}</span></div>
              <div><span style="color:#4a5568">last event </span>
                   <span style="color:#e2e8f0">{sd.get('last_event_type','—')}</span></div>
            </div>
            """
            with state_container:
                st.markdown(state_html, unsafe_allow_html=True)

            # Fire agent if triggered
            if should_trigger_agent(state):
                priority_order = [
                    "application_abandoned", "quote_completed",
                    "advisor_meeting_done", "stage_advanced",
                    "high_intent_spike", "multi_channel_spike",
                ]
                triggers = state.active_triggers
                trigger = next((t for t in priority_order if t in triggers), triggers[0])

                rec = agent_obj.recommend(sd, trigger)
                recommendations_fired.append(rec)

                # Render all fired recs
                rec_html_parts = []
                for r in reversed(recommendations_fired):
                    m   = r.get("_meta", {})
                    msg = r.get("message_draft", {})
                    rec_html_parts.append(f"""
                    <div class="rec-card">
                      <div class="rec-card-title">
                        {urgency_badge(r.get('urgency',''))}
                        &nbsp;&nbsp;{r.get('action_type','').upper().replace('_',' ')}
                        &nbsp;·&nbsp; trigger: <span style="color:#f59e0b">{m.get('trigger','')}</span>
                        &nbsp;·&nbsp; {stage_badge(m.get('journey_stage',''))}
                      </div>
                      <div style="color:#e2e8f0;font-size:13px;margin:8px 0;">
                        {r.get('recommended_action','')}
                      </div>
                      <div style="display:flex;gap:16px;font-size:11px;color:#64748b;
                                  font-family:monospace;margin-bottom:10px;">
                        <span>channel: <span style="color:#93c5fd">{r.get('target_channel','')}</span></span>
                        <span>product: <span style="color:#c4b5fd">{r.get('primary_product','')}</span></span>
                        <span>compliance: <span style="color:#6ee7b7">{r.get('compliance_flag','')}</span></span>
                      </div>
                      <div style="background:#060a10;border:1px solid #1e2d42;border-radius:5px;
                                  padding:10px 12px;font-size:12px;color:#94a3b8;
                                  font-family:'DM Sans',sans-serif;line-height:1.6;margin-bottom:8px;">
                        {msg.get('body','').replace(chr(10),'<br>')}
                      </div>
                      <div style="font-size:11px;color:#4a5568;font-family:monospace;">
                        docs used: {' · '.join(m.get('retrieved_doc_titles',[])[:3])}
                      </div>
                    </div>
                    """)

                with rec_container:
                    st.markdown("".join(rec_html_parts), unsafe_allow_html=True)

            time.sleep(speed)

        st.success(f"✅ Replay complete — {len(customer_events)} events · {len(recommendations_fired)} agent calls fired")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — RECOMMENDATIONS BROWSER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Recommendations":

    st.markdown("## 📋 Recommendations Browser")

    if not recs:
        st.warning("No recommendations found. Run the stream consumer first.")
        st.code("python stream_consumer.py --data-dir ./data --output ./data/recommendations.jsonl")
        st.stop()

    # Filter bar
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        urgency_opts = ["All"] + sorted(
            set(r.get("urgency","") for r in recs),
            key=lambda x: URGENCY_ORDER.get(x, 99)
        )
        filt_urgency = st.selectbox("Urgency", urgency_opts)
    with col2:
        trigger_opts = ["All"] + sorted(
            set(r.get("_meta",{}).get("trigger","") for r in recs)
        )
        filt_trigger = st.selectbox("Trigger", trigger_opts)
    with col3:
        action_opts = ["All"] + sorted(
            set(r.get("action_type","") for r in recs)
        )
        filt_action = st.selectbox("Action Type", action_opts)
    with col4:
        stage_opts = ["All"] + ["awareness","consideration","intent","decision","post_purchase"]
        filt_stage = st.selectbox("Journey Stage", stage_opts)

    # Apply filters
    filtered = recs
    if filt_urgency != "All":
        filtered = [r for r in filtered if r.get("urgency") == filt_urgency]
    if filt_trigger != "All":
        filtered = [r for r in filtered if r.get("_meta",{}).get("trigger") == filt_trigger]
    if filt_action != "All":
        filtered = [r for r in filtered if r.get("action_type") == filt_action]
    if filt_stage != "All":
        filtered = [r for r in filtered if r.get("_meta",{}).get("journey_stage") == filt_stage]

    # Sort by urgency
    filtered = sorted(filtered, key=lambda r: URGENCY_ORDER.get(r.get("urgency",""), 99))

    st.markdown(f"**{len(filtered):,}** recommendations matching filters")
    st.markdown("---")

    # Summary metrics
    m1, m2, m3, m4 = st.columns(4)
    imm = len([r for r in filtered if r.get("urgency","").startswith("immediate")])
    sd_  = len([r for r in filtered if r.get("urgency") == "same_day"])
    ao   = len([r for r in filtered if r.get("action_type") == "advisor_outreach"])
    rev  = len([r for r in filtered if r.get("compliance_flag") == "review_required"])
    m1.metric("Immediate Alerts",  imm,  delta=None)
    m2.metric("Same Day",          sd_,  delta=None)
    m3.metric("Advisor Outreach",  ao,   delta=None)
    m4.metric("Review Required",   rev,  delta=None)

    st.markdown("---")

    # Cards
    show_n = st.slider("Show recommendations", 5, min(100, len(filtered)), min(20, len(filtered)))

    for r in filtered[:show_n]:
        m   = r.get("_meta", {})
        msg = r.get("message_draft", {})
        cid = m.get("customer_id","")[:20]

        with st.expander(
            f"{r.get('urgency','').upper()[:25]}  ·  {r.get('action_type','').replace('_',' ')}  ·  "
            f"trigger: {m.get('trigger','')}  ·  {m.get('journey_stage','')}",
            expanded=(r.get("urgency","").startswith("immediate"))
        ):
            c1, c2 = st.columns([2, 1])
            with c1:
                st.markdown(f"**Action:** {r.get('recommended_action','')}")
                st.markdown("**Message Draft:**")
                if msg.get("subject"):
                    st.markdown(f"*Subject: {msg['subject']}*")
                st.info(msg.get("body",""))
                st.markdown(f"**Advisor Briefing:** {r.get('advisor_briefing','')}")
                st.markdown(f"**Reasoning:** {r.get('reasoning','')}")
                st.markdown(f"**Watch for next:** `{r.get('watch_for_next','')}`")

            with c2:
                st.markdown(f"**Customer:** `{cid}...`")
                st.markdown(f"**Stage:** `{m.get('journey_stage','')}`")
                st.markdown(f"**Channel:** `{r.get('target_channel','')}`")
                st.markdown(f"**Product:** `{r.get('primary_product','')}`")
                st.markdown(f"**Compliance:** `{r.get('compliance_flag','')}`")
                st.markdown("**Retrieved docs:**")
                for doc in m.get("retrieved_doc_titles", []):
                    st.markdown(f"- {doc}")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — CUSTOMER EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "👤 Customer Explorer":

    st.markdown("## 👤 Customer Journey Explorer")
    st.markdown("Select a customer to see their complete behavioral timeline and all recommendations generated for them.")

    # Customer picker
    col1, col2 = st.columns([3, 1])
    with col1:
        customer_lookup = {c["customer_id"]: c for c in customers}
        all_customer_ids = sorted(customer_lookup.keys())

        # Annotate with segment and stage for readability
        def fmt_customer(cid):
            p = customer_lookup.get(cid, {})
            return f"{cid[:16]}...  [{p.get('segment','?')} · {p.get('journey_stage','?')}]"

        selected = st.selectbox(
            "Select customer",
            all_customer_ids,
            format_func=fmt_customer,
        )

    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🎲 Random", use_container_width=True):
            import random
            selected = random.choice(all_customer_ids)
            st.rerun()

    if not selected:
        st.stop()

    profile = customer_lookup.get(selected, {})
    cust_events = [e for e in events if e["customer_id"] == selected]
    cust_recs   = [r for r in recs if r.get("_meta",{}).get("customer_id") == selected]

    # Profile header
    st.markdown("---")
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Age",      profile.get("age","—"))
    p2.metric("Segment",  profile.get("segment","—"))
    p3.metric("Stage",    profile.get("journey_stage","—"))
    p4.metric("Risk",     profile.get("risk_profile","—"))
    p5.metric("Assets",   f"${profile.get('estimated_investable_assets',0):,}")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"**Life Event:** `{profile.get('life_event_trigger') or 'none'}`")
        st.markdown(f"**Channel Preference:** `{profile.get('channel_preference','—')}`")
        st.markdown(f"**Primary Interest:** `{profile.get('primary_product_interest','—')}`")
    with col_b:
        st.markdown(f"**Advisor Assigned:** `{profile.get('advisor_assigned', False)}`")
        st.markdown(f"**Total Events:** `{len(cust_events)}`")
        st.markdown(f"**Agent Calls:** `{len(cust_recs)}`")

    st.markdown("---")

    # Event timeline
    left, right = st.columns([3, 2])

    with left:
        st.markdown(f"### 📡 Event Timeline ({len(cust_events)} events)")

        if not cust_events:
            st.info("No events found for this customer.")
        else:
            # Build timeline dataframe
            rows = []
            for e in cust_events:
                rows.append({
                    "timestamp": e.get("timestamp",""),
                    "type":      e.get("event_type",""),
                    "channel":   e.get("channel",""),
                    "product":   e.get("product_context") or e.get("product",""),
                    "icon":      EVENT_ICONS.get(e.get("event_type",""), "·"),
                })
            df = pd.DataFrame(rows)

            # Display as styled table
            st.dataframe(
                df[["timestamp","type","channel","product"]],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "timestamp": st.column_config.TextColumn("Timestamp", width=160),
                    "type":      st.column_config.TextColumn("Event Type", width=200),
                    "channel":   st.column_config.TextColumn("Channel",    width=100),
                    "product":   st.column_config.TextColumn("Product",    width=160),
                }
            )

            # Event type bar chart
            type_counts = Counter(e["event_type"] for e in cust_events)
            fig = go.Figure(go.Bar(
                x=list(type_counts.keys()),
                y=list(type_counts.values()),
                marker_color="#3b82f6",
                marker_line_color="#1e40af",
                marker_line_width=1,
            ))
            fig.update_layout(
                title="Event Type Breakdown",
                paper_bgcolor="#0d1420",
                plot_bgcolor="#0d1420",
                font=dict(color="#94a3b8", family="JetBrains Mono", size=11),
                margin=dict(t=40, b=20, l=20, r=20),
                height=220,
                xaxis=dict(gridcolor="#1e2d42", tickangle=-30),
                yaxis=dict(gridcolor="#1e2d42"),
            )
            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown(f"### 🤖 Recommendations ({len(cust_recs)})")

        if not cust_recs:
            st.info("No recommendations generated for this customer yet.")
        else:
            cust_recs_sorted = sorted(
                cust_recs,
                key=lambda r: URGENCY_ORDER.get(r.get("urgency",""), 99)
            )
            for r in cust_recs_sorted:
                m   = r.get("_meta", {})
                msg = r.get("message_draft", {})
                urgency = r.get("urgency","")

                color = {
                    "immediate (within 1hr)": "#ef4444",
                    "same_day":               "#f59e0b",
                    "within_48h":             "#3b82f6",
                    "within_week":            "#10b981",
                }.get(urgency, "#64748b")

                st.markdown(f"""
                <div style="border-left:3px solid {color};padding:10px 14px;
                            background:#0d1420;border-radius:0 6px 6px 0;
                            margin-bottom:10px;">
                  <div style="font-family:monospace;font-size:10px;color:{color};
                               font-weight:600;text-transform:uppercase;margin-bottom:4px;">
                    {urgency} · {m.get('trigger','')}
                  </div>
                  <div style="font-size:12px;color:#e2e8f0;margin-bottom:6px;">
                    {r.get('recommended_action','')}
                  </div>
                  <div style="font-size:11px;color:#64748b;font-family:monospace;">
                    {r.get('action_type','')} · {r.get('target_channel','')} · {m.get('journey_stage','')}
                  </div>
                </div>
                """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — PIPELINE STATS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Pipeline Stats":

    st.markdown("## 📊 Pipeline Statistics")

    if not recs:
        st.warning("Run the stream consumer first to generate recommendations.")
        st.code("python stream_consumer.py --data-dir ./data --output ./data/recommendations.jsonl")

    # ── Row 1: top-level metrics ──
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Customers",        f"{len(customers):,}")
    m2.metric("Total Events",     f"{len(events):,}")
    m3.metric("KB Documents",     "15")
    m4.metric("Agent Calls",      f"{len(recs):,}")
    m5.metric("Trigger Rate",
              f"{len(recs)/len(events)*100:.1f}%" if events and recs else "—")
    imm = len([r for r in recs if r.get("urgency","").startswith("immediate")])
    m6.metric("Immediate Alerts", f"{imm}")

    st.markdown("---")

    if recs:
        row1_left, row1_right = st.columns(2)

        # Urgency distribution
        with row1_left:
            urgency_counts = Counter(r.get("urgency","") for r in recs)
            order = ["immediate (within 1hr)", "same_day", "within_48h", "within_week", "monitor"]
            labels = [k for k in order if k in urgency_counts]
            values = [urgency_counts[k] for k in labels]
            colors = ["#ef4444", "#f59e0b", "#3b82f6", "#10b981", "#64748b"][:len(labels)]

            fig = go.Figure(go.Bar(
                y=labels,
                x=values,
                orientation="h",
                marker_color=colors,
                text=values,
                textposition="outside",
            ))
            fig.update_layout(
                title="Recommendation Urgency Distribution",
                paper_bgcolor="#0d1420",
                plot_bgcolor="#0d1420",
                font=dict(color="#94a3b8", family="JetBrains Mono", size=11),
                margin=dict(t=40, b=20, l=20, r=40),
                height=280,
                xaxis=dict(gridcolor="#1e2d42"),
                yaxis=dict(gridcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig, use_container_width=True)

        # Action type distribution
        with row1_right:
            action_counts = Counter(r.get("action_type","") for r in recs)
            fig2 = go.Figure(go.Pie(
                labels=list(action_counts.keys()),
                values=list(action_counts.values()),
                hole=0.55,
                marker=dict(colors=["#3b82f6","#10b981","#f59e0b","#ef4444","#8b5cf6"]),
                textinfo="label+percent",
                textfont=dict(family="JetBrains Mono", size=11),
            ))
            fig2.update_layout(
                title="Action Type Breakdown",
                paper_bgcolor="#0d1420",
                plot_bgcolor="#0d1420",
                font=dict(color="#94a3b8"),
                margin=dict(t=40, b=20, l=20, r=20),
                height=280,
                showlegend=False,
            )
            st.plotly_chart(fig2, use_container_width=True)

        row2_left, row2_right = st.columns(2)

        # Trigger breakdown
        with row2_left:
            trigger_counts = Counter(
                r.get("_meta",{}).get("trigger","") for r in recs
            )
            t_labels = list(trigger_counts.keys())
            t_values = list(trigger_counts.values())
            t_colors = ["#ef4444","#f59e0b","#10b981","#3b82f6","#8b5cf6","#06b6d4","#f472b6","#a3e635"]

            fig3 = go.Figure(go.Bar(
                x=t_labels,
                y=t_values,
                marker_color=t_colors[:len(t_labels)],
                text=t_values,
                textposition="outside",
            ))
            fig3.update_layout(
                title="Trigger Condition Breakdown",
                paper_bgcolor="#0d1420",
                plot_bgcolor="#0d1420",
                font=dict(color="#94a3b8", family="JetBrains Mono", size=10),
                margin=dict(t=40, b=60, l=20, r=20),
                height=300,
                xaxis=dict(gridcolor="#1e2d42", tickangle=-30),
                yaxis=dict(gridcolor="#1e2d42"),
            )
            st.plotly_chart(fig3, use_container_width=True)

        # Stage distribution of triggered recommendations
        with row2_right:
            stage_counts = Counter(
                r.get("_meta",{}).get("journey_stage","") for r in recs
            )
            stage_order = ["awareness","consideration","intent","decision","post_purchase"]
            s_labels = [s for s in stage_order if s in stage_counts]
            s_values = [stage_counts[s] for s in s_labels]
            s_colors = [STAGE_COLORS.get(s,"#64748b") for s in s_labels]

            fig4 = go.Figure(go.Bar(
                x=s_labels,
                y=s_values,
                marker_color=s_colors,
                text=s_values,
                textposition="outside",
            ))
            fig4.update_layout(
                title="Agent Calls by Journey Stage",
                paper_bgcolor="#0d1420",
                plot_bgcolor="#0d1420",
                font=dict(color="#94a3b8", family="JetBrains Mono", size=11),
                margin=dict(t=40, b=20, l=20, r=20),
                height=300,
                xaxis=dict(gridcolor="#1e2d42"),
                yaxis=dict(gridcolor="#1e2d42"),
            )
            st.plotly_chart(fig4, use_container_width=True)

    # ── Customer segment breakdown ──
    st.markdown("---")
    st.markdown("### Customer Segments")

    seg_counts  = Counter(c.get("segment","") for c in customers)
    stage_counts = Counter(c.get("journey_stage","") for c in customers)
    risk_counts  = Counter(c.get("risk_profile","") for c in customers)

    c1, c2, c3 = st.columns(3)

    def mini_bar(title, counts, colors_map):
        labels = list(counts.keys())
        values = list(counts.values())
        colors_list = [colors_map.get(l,"#64748b") for l in labels]
        fig = go.Figure(go.Bar(
            x=labels, y=values,
            marker_color=colors_list,
            text=values, textposition="outside",
        ))
        fig.update_layout(
            title=title,
            paper_bgcolor="#0d1420", plot_bgcolor="#0d1420",
            font=dict(color="#94a3b8", family="JetBrains Mono", size=10),
            margin=dict(t=36, b=20, l=10, r=10),
            height=220,
            xaxis=dict(gridcolor="#1e2d42", tickangle=-20),
            yaxis=dict(gridcolor="#1e2d42"),
            showlegend=False,
        )
        return fig

    with c1:
        st.plotly_chart(mini_bar("By Segment", seg_counts, {
            "pre_retirement": "#f59e0b",
            "near_retirement": "#ef4444",
            "accumulation": "#3b82f6",
        }), use_container_width=True)
    with c2:
        st.plotly_chart(mini_bar("By Journey Stage", stage_counts, STAGE_COLORS),
                        use_container_width=True)
    with c3:
        st.plotly_chart(mini_bar("By Risk Profile", risk_counts, {
            "conservative": "#10b981",
            "moderate_conservative": "#3b82f6",
            "moderate": "#8b5cf6",
            "moderate_aggressive": "#f59e0b",
            "aggressive": "#ef4444",
        }), use_container_width=True)

    # ── Event type breakdown ──
    st.markdown("---")
    st.markdown("### Event Stream Composition")
    event_type_counts = Counter(e.get("event_type","") for e in events)
    df_events = pd.DataFrame(
        [(k, v, round(v/len(events)*100, 1)) for k,v in event_type_counts.most_common()],
        columns=["Event Type", "Count", "% of Total"]
    )
    st.dataframe(
        df_events,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Count":       st.column_config.NumberColumn(format="%d"),
            "% of Total":  st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
        }
    )

    # ── Knowledge base ──
    st.markdown("---")
    st.markdown("### Knowledge Base Coverage")
    kb = load_knowledge_base()
    if kb:
        df_kb = pd.DataFrame([
            {"Title": d.get("title",""), "Category": d.get("category",""), "Product": d.get("product","") or d.get("segment","") or "—"}
            for d in kb
        ])
        st.dataframe(df_kb, use_container_width=True, hide_index=True)
