# backend/orchestrator/semantic_retrieval.py
import os
from typing import Any, Dict, List, Optional

from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
from backend.orchestrator.mmr import mmr_rerank
from backend.orchestrator.cross_encoder import CrossEncoderReranker
from backend.orchestrator.retrieval_utils import merge_hits, dedupe_by_bill


class SemanticRetriever:
    """
    Semantic retrieval helper used by the orchestrator.

    Reads config from env by default:
      - ELASTICSEARCH_URL (default: http://elasticsearch:9200)
      - INDEX_NAME        (default: legislation_chunks)
      - EMBED_MODEL       (default: all-MiniLM-L6-v2)
      - STATE_CODE        (default: TX)
    """

    def __init__(
        self,
        es_url: Optional[str] = None,
        index_name: Optional[str] = None,
        embed_model: Optional[str] = None,
        state_code: Optional[str] = None,
    ):
        self.es_url = es_url or os.getenv(
            "ELASTICSEARCH_URL", "http://elasticsearch:9200"
        )
        self.index_name = index_name or os.getenv("INDEX_NAME", "legislation_chunks")
        self.embed_model = embed_model or os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
        self.state_code = state_code or os.getenv("STATE_CODE", "TX")

        self._es_client: Optional[Elasticsearch] = None
        self._embedder: Optional[SentenceTransformer] = None
        self._cross_encoder: Optional[CrossEncoderReranker] = None

    def get_es_client(self) -> Elasticsearch:
        if self._es_client is None:
            self._es_client = Elasticsearch(self.es_url)
        return self._es_client

    def get_embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embed_model)
        return self._embedder
    
    def get_cross_encoder(self) -> CrossEncoderReranker:
        if self._cross_encoder is None:
            self._cross_encoder = CrossEncoderReranker()
        return self._cross_encoder

    def embed_query(self, user_question: str) -> List[float]:
        model = self.get_embedder()
        vec = model.encode([user_question], normalize_embeddings=True)
        return vec[0].tolist()

    def vector_search(
        self, query_vector: List[float], fetch_k: int = 50, state: Optional[str] = None
    ) -> Dict[str, Any]:
        client = self.get_es_client()
        state_filter = state or self.state_code

        body: Dict[str, Any] = {
            "size": fetch_k,
            "knn": {
                "field": "embedding",
                "query_vector": query_vector,
                "k": fetch_k,
                "num_candidates": max(50, fetch_k * 10),
            },
            "_source": [
                "bill_id",
                "state",
                "session",
                "title",
                "policy_area",
                "bill_type",
                "bill_number",
                "latest_action",
                "chunk_id",
                "chunk_text",
                "embedding",
            ],
        }

        if state_filter:
            body["knn"]["filter"] = {"term": {"state": state_filter}}

        return client.search(index=self.index_name, body=body)
    
    def keyword_search(self, query: str, fetch_k: int = 20, state: Optional[str] = None) -> Dict[str, Any]:
        client = self.get_es_client()
        must_filters = []
        if state or self.state_code:
            must_filters.append({"term": {"state": state or self.state_code}})

        body: Dict[str, Any] = {
            "size": fetch_k,
            "_source": [
                "bill_id", "state", "session", "title", "policy_area",
                "bill_type", "bill_number", "latest_action", "chunk_id", "chunk_text"
            ],
            "query": {
                "bool": {
                    "must": [
                        {
                            "multi_match": {
                                "query": query,
                                "fields": ["title^4", "policy_area^3", "chunk_text^2", "latest_action"],
                                "type": "best_fields"
                            }
                        }
                    ],
                    "filter": must_filters
                }
            }
        }
        return client.search(index=self.index_name, body=body)

    @staticmethod
    def format_hits(raw_res: Dict[str, Any]) -> List[Dict[str, Any]]:
        hits = raw_res.get("hits", {}).get("hits", [])
        results = []
        for h in hits:
            src = h.get("_source", {})
            results.append(
                {
                    "doc_id": h.get("_id"),
                    "score": h.get("_score"),
                    "bill_id": src.get("bill_id"),
                    "title": src.get("title"),
                    "policy_area": src.get("policy_area"),
                    "bill_type": src.get("bill_type"),
                    "bill_number": src.get("bill_number"),
                    "latest_action": src.get("latest_action"),
                    "session": src.get("session"),
                    "state": src.get("state"),
                    "chunk_id": src.get("chunk_id"),
                    "chunk_text": src.get("chunk_text"),
                    "embedding": src.get("embedding"),
                }
            )
        return results

    def search(self, query: str, top_k: int = 5, state: Optional[str] = None) -> List[Dict[str, Any]]:
        qvec = self.embed_query(query)

        keyword_raw = self.keyword_search(query, fetch_k=25, state=state)
        vector_raw = self.vector_search(qvec, fetch_k=50, state=state)

        keyword_hits = self.format_hits(keyword_raw)
        vector_hits = self.format_hits(vector_raw)

        merged_hits = merge_hits(keyword_hits, vector_hits)

        # MMR needs embeddings, so keep only hits that actually have them
        merged_hits_with_embeddings = [
            hit for hit in merged_hits if hit.get("embedding") is not None
        ]

        if not merged_hits_with_embeddings:
            return dedupe_by_bill(keyword_hits, top_k=top_k)

        mmr_results = mmr_rerank(
            merged_hits_with_embeddings,
            query_embedding=qvec,
            top_k=15,
        )
        cross_encoder = self.get_cross_encoder()
        reranked = cross_encoder.rerank(query, mmr_results, top_k=10)

        return dedupe_by_bill(reranked, top_k=top_k)
    

    def get_index_stats(self) -> Dict[str, Any]:
        client = self.get_es_client()

        count_res = client.count(index=self.index_name)
        total_chunks = count_res.get("count", 0)

        agg_body = {
            "size": 0,
            "aggs": {
                "unique_bills": {"cardinality": {"field": "bill_id"}},
                "top_policy_areas": {"terms": {"field": "policy_area.keyword", "size": 20}},
                "top_bill_types": {"terms": {"field": "bill_type.keyword", "size": 10}},
                "top_sessions": {"terms": {"field": "session", "size": 10}},
            },
        }
        agg_res = client.search(index=self.index_name, body=agg_body)
        aggs = agg_res.get("aggregations", {})

        return {
            "index_name": self.index_name,
            "total_chunks": total_chunks,
            "unique_bills": aggs.get("unique_bills", {}).get("value", 0),
            "top_policy_areas": aggs.get("top_policy_areas", {}).get("buckets", []),
            "top_bill_types": aggs.get("top_bill_types", {}).get("buckets", []),
            "top_sessions": aggs.get("top_sessions", {}).get("buckets", []),
        }

    def debug_search(self, query: str, state: Optional[str] = None) -> Dict[str, Any]:
        qvec = self.embed_query(query)
        keyword_raw = self.keyword_search(query, fetch_k=10, state=state)
        vector_raw = self.vector_search(qvec, fetch_k=10, state=state)

        return {
            "query": query,
            "keyword_hits": self.format_hits(keyword_raw),
            "vector_hits": self.format_hits(vector_raw),
        }