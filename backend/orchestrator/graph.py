from typing import List, TypedDict
import logging

from langgraph.graph import StateGraph, END

from config import getSettings
from semantic_retrieval import SemanticRetriever
from prompts.rag_prompt import SYSTEM_PROMPT, build_rag_user_prompt, build_rag_user_prompt_with_history
from services.nvidia_client import NvidiaLLMClient
from services.hf_client import HuggingFaceLLMClient

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    query: str
    processed_query: str
    documents: List[dict]
    chat_history: List[dict]
    answer: str
    model_used: str
    provider_used: str
    token_count: int
    error: str


settings = getSettings()
retriever = SemanticRetriever(
    es_url=settings.elasticsearch_url,
    index_name=settings.index_name,
    embed_model=settings.embed_model,
    state_code=settings.state_code,
)
nvidia_client = NvidiaLLMClient()
hf_client = HuggingFaceLLMClient()


async def query_rewriter(state: AgentState):
    query = state.get("query", "")
    chat_history = state.get("chat_history", [])

    # No history = no rewriting needed
    if not chat_history:
        return {"processed_query": query}

    # Use LLM to rewrite the query with context
    history_text = "\n".join(
        f"{t['role'].capitalize()}: {t['content'][:200]}"
        for t in chat_history[-6:]
    )

    rewrite_prompt = (
        "Given this conversation history:\n"
        f"{history_text}\n\n"
        f"The user now asks: {query}\n\n"
        "Rewrite the user's query as a standalone search query that includes "
        "the specific bill names, numbers, or topics from the conversation. "
        "Return ONLY the rewritten query, nothing else."
    )

    try:
        response = await nvidia_client.generate(
            system_prompt="You rewrite queries to be self-contained for search.",
            user_prompt=rewrite_prompt,
            max_tokens=100,
        )
        rewritten = response.content.strip()
        logger.info("Query rewritten: '%s' -> '%s'", query, rewritten)
        return {"processed_query": rewritten}
    except Exception as e:
        logger.warning("Query rewrite failed: %s, using original", e)
        return {"processed_query": query}


def retrieve_docs(state: AgentState):
    query = state.get("processed_query") or state.get("query", "")
    try:
        docs = retriever.search(
            query=query,
            top_k=settings.search_k,
            state=settings.state_code,
        )
        return {"documents": docs}
    except Exception as e:
        logger.error("Document retrieval failed: %s", e)
        return {"documents": [], "error": f"Retrieval failed: {e}"}


def _route_provider(query: str, result_count: int) -> str:
    if settings.force_hf_only:
        return "huggingface"
    complex_indicators = [
        "compare",
        "vs",
        "versus",
        "difference between",
        "implications",
        "impact",
        "analyze",
        "explain",
        "what if",
        "how does",
        "multiple",
    ]
    lower = query.lower()
    is_complex = any(indicator in lower for indicator in complex_indicators)

    if (
        result_count <= settings.simple_query_threshold
        and result_count > 0
        and not is_complex
    ):
        return "huggingface"
    return "nvidia"


async def generate_answer(state: AgentState):
    query = state.get("processed_query") or state.get("query", "")
    documents = state.get("documents", [])
    error = state.get("error")

    if error:
        return {"answer": f"I encountered an error before generation: {error}"}

    chat_history = state.get("chat_history", [])

    # use history
    if chat_history:
        user_prompt = build_rag_user_prompt_with_history(query, documents, chat_history)
    else:
        user_prompt = build_rag_user_prompt(query, documents)

    provider = _route_provider(query, len(documents))

    try:
        if provider == "huggingface":
            response = await hf_client.generate(
                SYSTEM_PROMPT, user_prompt, max_tokens=256
            )
        else:
            response = await nvidia_client.generate(
                SYSTEM_PROMPT, user_prompt, max_tokens=256
            )

        # Append compact source list so the UI always shows document references
        source_lines = []
        for doc in documents[:5]:
            title = doc.get("title", "Unknown Source")
            bill_id = doc.get("bill_id", "")
            chunk_id = doc.get("chunk_id", "")
            label = f"{title}"
            meta = " ".join(
                [
                    p
                    for p in [bill_id, f"chunk {chunk_id}" if chunk_id != "" else ""]
                    if p
                ]
            )
            if meta:
                label = f"{label} ({meta})"
            source_lines.append(f"- {label}")

        answer_text = response.content
        if source_lines:
            answer_text = f"{answer_text}\n\nSources:\n" + "\n".join(source_lines)

        return {
            "answer": answer_text,
            "model_used": response.model,
            "provider_used": response.provider,
            "token_count": response.total_tokens,
        }
    except Exception as e:
        logger.error("LLM generation failed: %s", e)
        return {"answer": f"LLM generation failed: {e}", "error": str(e)}


workflow = StateGraph(AgentState)
workflow.add_node("rewrite", query_rewriter)
workflow.add_node("retrieve", retrieve_docs)
workflow.add_node("generate", generate_answer)

workflow.set_entry_point("rewrite")
workflow.add_edge("rewrite", "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()
