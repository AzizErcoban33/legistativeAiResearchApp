from typing import Any, Dict, List


def merge_hits(keyword_hits: List[Dict[str, Any]], vector_hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged = {}

    for rank, hit in enumerate(keyword_hits):
        doc_id = hit["doc_id"]
        item = hit.copy()
        item["keyword_rank"] = rank
        item["keyword_score"] = hit.get("score", 0.0)
        merged[doc_id] = item

    for rank, hit in enumerate(vector_hits):
        doc_id = hit["doc_id"]
        if doc_id in merged:
            merged[doc_id]["vector_rank"] = rank
            merged[doc_id]["vector_score"] = hit.get("score", 0.0)

            # IMPORTANT: copy embedding from vector hit into merged result
            if hit.get("embedding") is not None:
                merged[doc_id]["embedding"] = hit.get("embedding")
        else:
            item = hit.copy()
            item["vector_rank"] = rank
            item["vector_score"] = hit.get("score", 0.0)
            merged[doc_id] = item

    return list(merged.values())


def dedupe_by_bill(hits: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
    results = []
    seen_bills = set()

    for hit in hits:
        bill_id = hit.get("bill_id")
        if bill_id in seen_bills:
            continue

        seen_bills.add(bill_id)
        results.append(hit)

        if len(results) >= top_k:
            break

    return results