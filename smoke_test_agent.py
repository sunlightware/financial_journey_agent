import json
from rag_retriever import RAGRetriever
from agent import FinancialJourneyAgent

retriever = RAGRetriever('data/knowledge_base.jsonl')
agent = FinancialJourneyAgent(retriever=retriever, use_mock=True)

test_state = {
    'customer_id': 'test-customer-001',
    'segment': 'pre_retirement',
    'age': 58,
    'risk_profile': 'moderate_conservative',
    'current_stage': 'decision',
    'previous_stage': 'intent',
    'stage_advanced_this_event': False,
    'active_triggers': ['application_abandoned'],
    'peak_intent_product': 'fixed_annuity',
    'primary_product_interest': 'fixed_annuity',
    'estimated_investable_assets': 450000,
    'estimated_annual_income': 120000,
    'advisor_assigned': True,
    'channel_preference': 'web_primary',
    'last_active_channel': 'web',
    'last_event_type': 'application_event',
    'channels_used_last_7_days': ['web', 'email', 'mobile'],
    'days_since_last_activity': 0.0,
    'life_event_trigger': 'approaching_retirement',
    'recent_events': [
        {'type': 'calculator_used',        'channel': 'web',   'product': 'fixed_annuity'},
        {'type': 'document_download',      'channel': 'web',   'product': 'fixed_annuity'},
        {'type': 'quote_tool_interaction', 'channel': 'web',   'product': 'fixed_annuity'},
        {'type': 'application_event',      'channel': 'web',   'product': 'fixed_annuity'},
    ],
    'intent_scores': {'fixed_annuity': 9.2, 'cd_rates': 1.1},
    'engagement_summary': {
        'total_events': 12,
        'total_sessions': 4,
        'page_views': 5,
        'quote_attempts': 2,
        'quotes_completed': 1,
        'documents_downloaded': 2,
        'calculators_used': 2,
        'support_chats': 1,
        'advisor_interactions': 1,
        'applications_started': 1,
        'applications_submitted': 0,
        'email_opens': 3,
        'email_clicks': 2,
    },
}

rec = agent.recommend(test_state, trigger='application_abandoned')

print('--- RECOMMENDATION ---')
print(f"Action:     {rec.get('recommended_action')}")
print(f"Type:       {rec.get('action_type')}")
print(f"Channel:    {rec.get('target_channel')}")
print(f"Urgency:    {rec.get('urgency')}")
print(f"Product:    {rec.get('primary_product')}")
print(f"Compliance: {rec.get('compliance_flag')}")
print()
msg = rec.get('message_draft', {})
if msg.get('subject'):
    print(f"Subject:    {msg['subject']}")
print(f"Message:\n{msg.get('body')}")
print()
print(f"Briefing:\n{rec.get('advisor_briefing')}")
print()
print(f"Reasoning:\n{rec.get('reasoning')}")
print()
meta = rec.get('_meta', {})
print(f"Docs used:  {', '.join(meta.get('retrieved_doc_titles', []))}")
print(f"LLM mode:   {meta.get('llm_mode')}")
print()
print('✅ Agent smoke test passed.')
