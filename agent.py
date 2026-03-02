"""
agent.py
========
The Next-Best-Action Agent for the Financial Journey Intelligence system.

Given a customer's journey state + retrieved knowledge base context,
the agent generates a structured recommendation including:
  - Recommended action (what to do right now)
  - Channel (where to do it)
  - Message draft (ready-to-send or review-then-send)
  - Urgency level (immediate / within-24h / within-week)
  - Reasoning (for advisor transparency + compliance logging)
  - Follow-up trigger (what to watch for next)

This module has two operating modes:

  LIVE MODE:   Calls the Anthropic or OpenAI API. Set API_PROVIDER in
               config and provide your API key as an environment variable.

  MOCK MODE:   Returns a deterministic mock response. Used for local
               development, CI, and demos without API costs.
               Set USE_MOCK_LLM = True (or API key absent).

Usage:
    agent = FinancialJourneyAgent(retriever=retriever)
    recommendation = agent.recommend(customer_state_dict, trigger_event)
"""

import json
import os
from typing import Optional
from rag_retriever import RAGRetriever, build_retrieval_query, format_retrieved_docs


# ── Configuration ──────────────────────────────────────────────────────────────
# Set API_PROVIDER to "anthropic" or "openai"
# Set the corresponding env var: ANTHROPIC_API_KEY or OPENAI_API_KEY
API_PROVIDER  = "anthropic"
USE_MOCK_LLM  = True   # ← Flip to False when your API key is set

ANTHROPIC_MODEL = "claude-opus-4-6"
OPENAI_MODEL    = "gpt-4o"
MAX_TOKENS      = 1200


# ── System Prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a financial advisor intelligence system for a wealth management and \
annuity company. Your role is to analyze customer journey signals and generate precise, \
actionable next-best-action recommendations for advisors and digital channels.

You have deep expertise in:
- Wealth management and investment advisory
- Fixed and income annuity products
- CD rate products and laddering strategies
- Customer journey psychology in financial services
- Regulatory suitability requirements (Reg BI, NAIC suitability)

Your recommendations must be:
1. Grounded in the customer's specific signals and state — no generic advice
2. Calibrated to their journey stage — don't pitch products to awareness-stage customers
3. Respectful of channel preferences — match the recommendation to how they engage
4. Compliant — never make specific investment recommendations or guarantee outcomes
5. Advisor-centric — you are helping the advisor, not replacing them

Always respond in the exact JSON structure specified. No preamble, no markdown fencing."""


# ── User Prompt Builder ───────────────────────────────────────────────────────

def build_agent_prompt(
    customer_state: dict,
    trigger: str,
    retrieved_context: str,
) -> str:
    """
    Build the user-turn prompt for the agent.
    Injects customer state + trigger + retrieved KB context.
    """
    # Format intent scores cleanly
    intent_scores = customer_state.get("intent_scores", {})
    top_intents = sorted(intent_scores.items(), key=lambda x: -x[1])[:4]
    intent_str = ", ".join(f"{p}: {s:.2f}" for p, s in top_intents) if top_intents else "none yet"

    eng = customer_state.get("engagement_summary", {})
    recent_events = customer_state.get("recent_events", [])[-8:]
    recent_str = "\n".join(
        f"  - {e.get('type')} | channel: {e.get('channel')} | product: {e.get('product') or 'n/a'}"
        for e in recent_events
    )

    prompt = f"""=== CUSTOMER JOURNEY STATE ===

Customer ID:        {customer_state['customer_id']}
Segment:            {customer_state['segment']} (age {customer_state.get('age', 'unknown')})
Risk Profile:       {customer_state.get('risk_profile', 'unknown')}
Investable Assets:  ${customer_state.get('estimated_investable_assets', 0):,}
Annual Income:      ${customer_state.get('estimated_annual_income', 0):,}
Life Event:         {customer_state.get('life_event_trigger') or 'none'}

Journey Stage:      {customer_state['current_stage']} (was: {customer_state.get('previous_stage') or 'n/a'})
Stage Advanced:     {customer_state.get('stage_advanced_this_event', False)}
Active Triggers:    {', '.join(customer_state.get('active_triggers', [])) or 'none'}

Intent Scores (top): {intent_str}
Primary Interest:   {customer_state.get('peak_intent_product') or customer_state.get('primary_product_interest') or 'not yet clear'}

Engagement Summary:
  Total events:         {eng.get('total_events', 0)}
  Sessions:             {eng.get('total_sessions', 0)}  (channels used recently: {', '.join(customer_state.get('channels_used_last_7_days', []))})
  Page views:           {eng.get('page_views', 0)}
  Quotes attempted:     {eng.get('quote_attempts', 0)} (completed: {eng.get('quotes_completed', 0)})
  Docs downloaded:      {eng.get('documents_downloaded', 0)}
  Calculators used:     {eng.get('calculators_used', 0)}
  Support chats:        {eng.get('support_chats', 0)}
  Advisor interactions: {eng.get('advisor_interactions', 0)}
  Applications:         started={eng.get('applications_started', 0)}, submitted={eng.get('applications_submitted', 0)}
  Email:                opens={eng.get('email_opens', 0)}, clicks={eng.get('email_clicks', 0)}

Advisor Assigned:   {customer_state.get('advisor_assigned', False)}
Channel Preference: {customer_state.get('channel_preference', 'unknown')}
Last Channel:       {customer_state.get('last_active_channel', 'unknown')}
Last Event:         {customer_state.get('last_event_type', 'unknown')}

Recent Activity:
{recent_str or '  (none logged)'}

=== TRIGGER THAT FIRED THIS RECOMMENDATION ===

Trigger: {trigger}

=== RETRIEVED KNOWLEDGE BASE CONTEXT ===

{retrieved_context}

=== YOUR TASK ===

Analyze this customer's journey state and generate a next-best-action recommendation.

Respond ONLY with a JSON object in exactly this structure:

{{
  "recommended_action": "One clear sentence describing the specific action to take",
  "action_type": "one of: advisor_outreach | email_campaign | push_notification | content_serve | application_assist | advisor_briefing | no_action",
  "target_channel": "one of: advisor_call | advisor_email | platform_email | sms | web_push | in_app | phone",
  "urgency": "one of: immediate (within 1hr) | same_day | within_48h | within_week | monitor",
  "primary_product": "the product most relevant to recommend toward",
  "message_draft": {{
    "subject": "Subject line or null if not email",
    "body": "The full draft message — max 150 words, personalized, non-pushy, compliant"
  }},
  "advisor_briefing": "2-3 sentences the advisor should know before reaching out — what signals fired, what to lead with",
  "reasoning": "2-3 sentences explaining why this recommendation was generated and how it maps to the customer's signals",
  "compliance_flag": "none | review_required | do_not_contact",
  "watch_for_next": "The next behavioral signal that should trigger a follow-up recommendation"
}}"""

    return prompt


# ── LLM Caller ────────────────────────────────────────────────────────────────

def call_anthropic(system_prompt: str, user_prompt: str) -> str:
    """Call Anthropic Claude API."""
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    message = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=MAX_TOKENS,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return message.content[0].text


def call_openai(system_prompt: str, user_prompt: str) -> str:
    """Call OpenAI GPT API."""
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        max_tokens=MAX_TOKENS,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )
    return response.choices[0].message.content


def call_mock_llm(customer_state: dict, trigger: str) -> str:
    """
    Mock LLM response for local development — deterministic, no API cost.
    Returns a realistic recommendation based on simple state heuristics.
    Designed to be replaced by call_anthropic() or call_openai() in production.
    """
    stage = customer_state.get("current_stage", "awareness")
    segment = customer_state.get("segment", "accumulation")
    product = customer_state.get("peak_intent_product") or "general"
    advisor = customer_state.get("advisor_assigned", False)
    assets = customer_state.get("estimated_investable_assets", 100000)
    eng = customer_state.get("engagement_summary", {})

    # Determine action type
    if trigger == "application_abandoned":
        action_type = "advisor_outreach"
        urgency = "immediate (within 1hr)"
        action = "Advisor to call customer within 60 minutes — application was abandoned mid-process"
        channel = "advisor_call"
        subject = None
        body = (
            f"Hi, I noticed you started an application for {product} today but didn't complete it. "
            f"I'd love to help answer any questions or walk you through the final steps. "
            f"It only takes a few minutes — would you have time for a quick call today?"
        )
        briefing = (
            f"Customer abandoned a {product} application. "
            f"They have ${assets:,} in investable assets and are in the {stage} stage. "
            f"Lead with: 'I want to make sure you had everything you needed to finish.' "
            f"Do NOT pressure — remove friction instead."
        )
        reasoning = "Application abandonment is the highest-urgency re-engagement signal in the funnel. Speed of response within 1 hour is a primary predictor of recovery."

    elif trigger == "quote_completed":
        action_type = "advisor_outreach"
        urgency = "same_day"
        action = f"Assign advisor and initiate warm outreach within 4 hours — customer completed a {product} quote"
        channel = "advisor_email" if not advisor else "advisor_call"
        subject = f"Your {product.replace('_', ' ').title()} quote is ready — next steps"
        body = (
            f"Thank you for taking the time to explore your options. I've reviewed your quote "
            f"and would love to walk you through how this fits your overall financial picture. "
            f"Would you have 20 minutes this week for a quick call? "
            f"No pressure — just want to make sure you have all the information you need."
        )
        briefing = (
            f"Customer just completed a quote for {product}. Assets: ${assets:,}. "
            f"Segment: {segment}. They've used calculators {eng.get('calculators_used', 0)} times — "
            f"they've done their homework. Lead with value-add context, not a sales pitch."
        )
        reasoning = "Completed quote signals high purchase intent. Contacting within 4 hours significantly increases conversion probability."

    elif trigger == "stage_advanced":
        new_stage = stage
        if new_stage == "consideration":
            action_type = "email_campaign"
            urgency = "within_48h"
            channel = "platform_email"
            action = "Trigger consideration-stage email sequence with product comparison content"
            subject = f"How {product.replace('_', ' ')} compares — your guide"
            body = (
                f"You've been exploring your options, and we want to help you compare them clearly. "
                f"We've put together a straightforward guide to {product.replace('_', ' ')} — "
                f"what to look for, what questions to ask, and how to know if it's right for you. "
                f"Take a look when you have a moment."
            )
            briefing = f"Customer just entered consideration stage. Primary interest: {product}. Send educational content, not product pitches yet."
            reasoning = "Stage advancement to consideration warrants a shift from awareness content to comparative product information."
        elif new_stage in ("intent", "decision"):
            action_type = "advisor_outreach"
            urgency = "within_48h"
            channel = "advisor_email"
            action = f"Advisor to initiate personal outreach — customer has reached {new_stage} stage for {product}"
            subject = f"Quick question about your {product.replace('_', ' ')} interest"
            body = (
                f"I've been following your journey and noticed you've been doing a lot of research "
                f"on {product.replace('_', ' ')}. I'd love to share a few insights that might be helpful "
                f"as you're thinking this through. Would a quick 15-minute call work for you?"
            )
            briefing = f"Customer is in {new_stage} stage for {product}. They have ${assets:,} in assets. This is the right moment to initiate advisor contact — don't let momentum stall."
            reasoning = f"Stage advancement to {new_stage} is a clear buying signal requiring advisor engagement before the customer goes elsewhere."
        else:
            action_type = "content_serve"
            urgency = "within_week"
            channel = "platform_email"
            action = "Serve educational content aligned with awareness stage"
            subject = "Getting started with retirement income planning"
            body = "We've put together some resources that might be helpful as you start thinking about your financial future."
            briefing = "Customer is in early awareness. Nurture with education — do not pitch."
            reasoning = "Early-stage customer needs education, not sales contact."
    else:
        action_type = "content_serve"
        urgency = "within_week"
        channel = "platform_email"
        action = f"Serve personalized content about {product} based on recent engagement spike"
        subject = f"Insights on {product.replace('_', ' ').title()} — based on your recent activity"
        body = (
            f"Based on your recent activity, we thought you might find this helpful: "
            f"a straightforward overview of how {product.replace('_', ' ')} works and what to consider. "
            f"Feel free to reach out if you have questions."
        )
        briefing = f"Customer showing engagement signals for {product}. Monitor — may be ready for advisor contact soon."
        reasoning = "Engagement spike detected but not yet at advisor-outreach threshold. Content nurture is the appropriate next step."

    result = {
        "recommended_action": action,
        "action_type": action_type,
        "target_channel": channel,
        "urgency": urgency,
        "primary_product": product,
        "message_draft": {
            "subject": subject,
            "body": body,
        },
        "advisor_briefing": briefing,
        "reasoning": reasoning,
        "compliance_flag": "none",
        "watch_for_next": (
            "application_started" if stage in ("intent", "decision")
            else "quote_tool_interaction" if stage == "consideration"
            else "document_download"
        ),
    }
    return json.dumps(result)


# ── Agent ─────────────────────────────────────────────────────────────────────

class FinancialJourneyAgent:
    """
    Next-Best-Action Agent.
    Initialize once, call recommend() per trigger event.
    """

    def __init__(self, retriever: RAGRetriever, use_mock: bool = USE_MOCK_LLM):
        self.retriever = retriever
        self.use_mock = use_mock
        mode = "MOCK" if use_mock else f"LIVE ({API_PROVIDER.upper()})"
        print(f"✅ Agent initialized — LLM mode: {mode}")

    def recommend(
        self,
        customer_state: dict,
        trigger: str,
        top_k_docs: int = 4,
    ) -> dict:
        """
        Generate a next-best-action recommendation.

        Args:
            customer_state: Serialized CustomerJourneyState dict
            trigger:        The trigger condition that fired this recommendation
            top_k_docs:     How many KB documents to retrieve for context

        Returns:
            Parsed recommendation dict
        """
        # Step 1: Build retrieval query from state
        query = build_retrieval_query(customer_state)

        # Step 2: Retrieve relevant knowledge
        product = customer_state.get("peak_intent_product") or customer_state.get("primary_product_interest")
        docs = self.retriever.retrieve(query, top_k=top_k_docs, filter_product=product)
        if len(docs) < 2:  # fallback: retrieve without product filter
            docs = self.retriever.retrieve(query, top_k=top_k_docs)

        retrieved_context = format_retrieved_docs(docs, max_chars_each=700)

        # Step 3: Call LLM
        if self.use_mock:
            raw_response = call_mock_llm(customer_state, trigger)
        else:
            user_prompt = build_agent_prompt(customer_state, trigger, retrieved_context)
            if API_PROVIDER == "anthropic":
                raw_response = call_anthropic(SYSTEM_PROMPT, user_prompt)
            else:
                raw_response = call_openai(SYSTEM_PROMPT, user_prompt)

        # Step 4: Parse response
        recommendation = self._parse_response(raw_response)

        # Step 5: Attach metadata
        recommendation["_meta"] = {
            "customer_id": customer_state["customer_id"],
            "trigger": trigger,
            "journey_stage": customer_state["current_stage"],
            "retrieved_doc_count": len(docs),
            "retrieved_doc_titles": [d.get("title", "") for d in docs],
            "llm_mode": "mock" if self.use_mock else API_PROVIDER,
        }

        return recommendation

    def _parse_response(self, raw: str) -> dict:
        """Parse and validate the JSON response from the LLM."""
        try:
            # Strip markdown fences if present (some models add them)
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("```")[1]
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:]
            return json.loads(cleaned)
        except (json.JSONDecodeError, IndexError) as e:
            return {
                "error": f"Failed to parse agent response: {e}",
                "raw_response": raw[:500],
                "recommended_action": "Manual review required — agent response parsing failed",
                "urgency": "within_48h",
                "compliance_flag": "review_required",
            }
