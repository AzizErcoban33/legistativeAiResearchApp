from typing import Any, Dict

from backend.orchestrator.prompts.rag_prompt import (
    SYSTEM_PROMPT,
    build_rag_user_prompt,
)


async def run_query_logic(query: str, retriever, llm_client, top_k: int = 5) -> Dict[str, Any]:
    docs = retriever.search(query, top_k=top_k)

    user_prompt = build_rag_user_prompt(query, docs)
    llm_response = await llm_client.generate(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.1,
        max_tokens=1024,
    )

    return {
        "answer": llm_response.content,
        "documents": docs,
        "model_used": llm_response.model,
        "provider_used": llm_response.provider,
        "reasoning_steps": [],
        "carbonCountInTons": 0.0,
        "token_count": llm_response.total_tokens,
    }