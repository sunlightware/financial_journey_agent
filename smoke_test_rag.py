from rag_retriever import RAGRetriever, build_retrieval_query

retriever = RAGRetriever('data/knowledge_base.jsonl')

test_state = {
    'segment': 'near_retirement',
    'current_stage': 'decision',
    'peak_intent_product': 'income_annuity',
    'primary_product_interest': 'income_annuity',
    'risk_profile': 'conservative',
    'age': 68,
    'life_event_trigger': 'recent_retirement',
    'active_triggers': ['quote_completed', 'advisor_meeting_done'],
    'engagement_summary': {'quotes_completed': 1, 'advisor_interactions': 2},
    'channel_preference': 'advisor_primary',
    'recent_events': [],
}

query = build_retrieval_query(test_state)
print(f'Query built:\n  {query}\n')

docs = retriever.retrieve(query, top_k=3)

print(f'Top {len(docs)} retrieved documents:')
for i, d in enumerate(docs, 1):
    print(f'  [{i}] {d["title"]}')
    print(f'       category={d["category"]}  score={d["relevance_score"]}')

print('\n✅ RAG smoke test passed.')
