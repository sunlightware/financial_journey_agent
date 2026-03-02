"""
rag_retriever.py
================
Retrieval-Augmented Generation layer for the Financial Journey Agent.

Retrieves the most relevant knowledge base documents given a customer
state context query.

LOCAL MODE (default, zero API cost):
  Uses TF-IDF vectorization + cosine similarity — runs entirely local.
  Production-accurate results for structured domain text like this.
  Drop-in replacement for embedding-based retrieval during development.

EMBEDDING MODE (production swap):
  Swap the `_build_index` and `retrieve` methods to use OpenAI or
  Anthropic embeddings + a vector store (ChromaDB, Pinecone, pgvector).
  See the commented swap points marked with # [EMBEDDING SWAP].

Usage:
    retriever = RAGRetriever("./data/knowledge_base.jsonl")
    docs = retriever.retrieve(query_text, top_k=3)
"""

import json
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Optional


class RAGRetriever:
    """
    Local TF-IDF retriever. Loads once, retrieves fast.
    Designed to be initialized once and called per agent invocation.
    """

    def __init__(self, knowledge_base_path: str):
        self.documents = self._load_documents(knowledge_base_path)
        self.vectorizer, self.doc_matrix = self._build_index()
        print(f"✅ RAG index built: {len(self.documents)} documents indexed")

    def _load_documents(self, path: str) -> list:
        docs = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    docs.append(json.loads(line))
        return docs

    def _build_index(self):
        """
        Build a TF-IDF index over all document content fields.

        # [EMBEDDING SWAP] — replace this method for production:
        #
        # from openai import OpenAI
        # client = OpenAI()
        #
        # def _build_index(self):
        #     texts = [d["content"] for d in self.documents]
        #     response = client.embeddings.create(
        #         input=texts,
        #         model="text-embedding-3-small"
        #     )
        #     embeddings = np.array([e.embedding for e in response.data])
        #     return None, embeddings  # vectorizer=None for embedding mode
        """
        corpus = [
            f"{doc.get('title', '')} {doc.get('category', '')} "
            f"{doc.get('product', '')} {doc.get('segment', '')} "
            f"{doc.get('stage', '')} {doc['content']}"
            for doc in self.documents
        ]
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=8000,
            sublinear_tf=True,
            stop_words="english",
        )
        doc_matrix = vectorizer.fit_transform(corpus)
        return vectorizer, doc_matrix

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        filter_category: Optional[str] = None,
        filter_product: Optional[str] = None,
    ) -> list:
        """
        Retrieve top_k most relevant documents for a query.

        Args:
            query:           Natural language query string (built from customer state)
            top_k:           Number of documents to return
            filter_category: Optionally restrict to one category
            filter_product:  Optionally restrict to one product

        Returns:
            List of document dicts with an added 'relevance_score' field

        # [EMBEDDING SWAP] — replace the vectorizer block with:
        #
        # response = client.embeddings.create(input=[query], model="text-embedding-3-small")
        # query_vec = np.array(response.data[0].embedding).reshape(1, -1)
        # scores = cosine_similarity(query_vec, self.doc_matrix)[0]
        """
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_matrix)[0]

        # Apply optional filters
        candidates = []
        for idx, doc in enumerate(self.documents):
            if filter_category and doc.get("category") != filter_category:
                continue
            if filter_product and doc.get("product") not in (filter_product, None):
                continue
            candidates.append((idx, scores[idx]))

        # Fall back to all docs if filters eliminate everything
        if not candidates:
            candidates = [(i, scores[i]) for i in range(len(self.documents))]

        candidates.sort(key=lambda x: -x[1])
        top_docs = candidates[:top_k]

        results = []
        for idx, score in top_docs:
            doc = dict(self.documents[idx])
            doc["relevance_score"] = round(float(score), 4)
            results.append(doc)
        return results


def build_retrieval_query(customer_state: dict) -> str:
    """
    Construct a rich retrieval query from the customer state.
    The quality of this query directly determines retrieval accuracy.
    """
    parts = []

    # Core identity
    segment = customer_state.get("segment", "")
    stage = customer_state.get("current_stage", "")
    product = customer_state.get("peak_intent_product") or customer_state.get("primary_product_interest", "")
    risk = customer_state.get("risk_profile", "")
    age = customer_state.get("age", "")

    parts.append(f"Customer segment: {segment}")
    parts.append(f"Journey stage: {stage}")
    parts.append(f"Product interest: {product}")
    parts.append(f"Risk profile: {risk}")
    if age:
        parts.append(f"Age: {age}")

    # Life event
    life_event = customer_state.get("life_event_trigger")
    if life_event:
        parts.append(f"Life event: {life_event}")

    # Active triggers (most important for retrieval)
    triggers = customer_state.get("active_triggers", [])
    if triggers:
        parts.append(f"Triggers: {', '.join(triggers)}")

    # Engagement context
    eng = customer_state.get("engagement_summary", {})
    if eng.get("quotes_completed", 0) > 0:
        parts.append("quote completed advisor recommendation needed")
    if eng.get("applications_started", 0) > 0:
        parts.append("application started conversion re-engagement")
    if eng.get("advisor_interactions", 0) > 0:
        parts.append("advisor meeting follow-up proposal")
    if eng.get("calculators_used", 0) > 1:
        parts.append("calculator retirement income planning")
    if eng.get("documents_downloaded", 0) > 0:
        parts.append("document download intent signal brochure")

    # Channel preference
    channel = customer_state.get("channel_preference", "")
    if channel:
        parts.append(f"channel preference: {channel}")

    # Recent activity
    recent = customer_state.get("recent_events", [])
    recent_types = [e.get("type") for e in recent[-5:] if e.get("type")]
    if recent_types:
        parts.append(f"recent activity: {', '.join(recent_types)}")

    return " | ".join(parts)


def format_retrieved_docs(docs: list, max_chars_each: int = 800) -> str:
    """
    Format retrieved documents into a context block for the agent prompt.
    Truncates to avoid exceeding context window limits.
    """
    sections = []
    for i, doc in enumerate(docs, 1):
        title = doc.get("title", "Document")
        category = doc.get("category", "")
        content = doc.get("content", "")
        score = doc.get("relevance_score", 0)

        # Truncate content if needed
        if len(content) > max_chars_each:
            content = content[:max_chars_each] + "...[truncated]"

        sections.append(
            f"[DOCUMENT {i}] {title} (category: {category}, relevance: {score:.3f})\n"
            f"{content}"
        )
    return "\n\n---\n\n".join(sections)
