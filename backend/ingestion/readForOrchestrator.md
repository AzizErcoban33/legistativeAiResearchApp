Here's a quick guide on how to use the search from the orchestrator side:

**Option 1 — Import directly (easiest)**
```python
from semantic_retrieval import SemanticRetriever

retriever = SemanticRetriever()
results = retriever.search(query="healthcare policy texas", top_k=5, state="TX")
```

**Option 2 — Call via MCP tool**
If you're going through the MCP server, the tool is called `search_elasticsearch` and takes the same params: `query`, `top_k`, `state`

**What you get back:**
```json
{
  "query": "healthcare policy texas",
  "top_k": 5,
  "results": [
    {
      "bill_id": "118-hr-1234",
      "title": "Some Bill Title",
      "policy_area": "Health",
      "bill_type": "HR",
      "bill_number": "1234",
      "latest_action": "Referred to committee",
      "chunk_id": 0,
      "text": "The actual chunk text you pass as context to the LLM",
      "score": 0.82
    }
  ]
}
```

**Env vars needed:**
- `ELASTICSEARCH_URL` (default: http://localhost:9200)
- `INDEX_NAME` (default: legislation_chunks)
- `EMBED_MODEL` (default: all-MiniLM-L6-v2)

So basically in `retrieve_docs`, call the search, loop through `results`, grab the `text` and `bill_id` fields, and pass those as context to whatever LLM you're using in `generate_answer`