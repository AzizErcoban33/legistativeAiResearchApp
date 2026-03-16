from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.orchestrator.semantic_retrieval import SemanticRetriever
from backend.orchestrator.pipeline import run_query_logic
from backend.orchestrator.services.nvidia_client import NvidiaLLMClient
from backend.orchestrator.session_store import SessionStore
from backend.orchestrator.followup import resolve_followup

RUN_STATUS_COMPLETED = "completed"
RUN_STATUS_RUNNING = "running"
DEFAULT_TRUST_SCORE = 85
DEFAULT_CARBON_G = 0.3

RUN_STORE: dict[str, dict] = {}
SOURCE_STORE: dict[str, dict] = {}

app = FastAPI(title="Propylon Orchestrator")
retriever = SemanticRetriever()
llm_client = NvidiaLLMClient()
session_store = SessionStore()


class ChatMessage(BaseModel):
    role: str
    content: str


class CreateRunRequest(BaseModel):
    query: str
    chat_history: list[ChatMessage] = Field(default_factory=list)
    session_id: str | None = None


def get_iso_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


@app.post("/api/runs", status_code=201)
async def create_run(request: CreateRunRequest):
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    created_at = get_iso_timestamp()

    effective_query = request.query

    if request.session_id:
        previous_turns = session_store.get_turns(request.session_id)
        if previous_turns:
            previous_docs = previous_turns[-1].get("documents", [])
            matched_doc = resolve_followup(request.query, previous_docs)
            if matched_doc:
                effective_query = f"{matched_doc['bill_id']} {matched_doc['title']}"

    RUN_STORE[run_id] = {
        "query": request.query,
        "effectiveQuery": effective_query,
        "createdAt": created_at,
        "status": RUN_STATUS_RUNNING,
        "sessionId": request.session_id,
    }

    result = await run_query_logic(
        query=effective_query,
        retriever=retriever,
        llm_client=llm_client,
        top_k=5,
    )

    RUN_STORE[run_id]["result"] = result
    RUN_STORE[run_id]["status"] = RUN_STATUS_COMPLETED

    for idx, source in enumerate(result["documents"], start=1):
        source_id = f"{run_id}_src_{idx:03d}"
        SOURCE_STORE[source_id] = {
            "sourceId": source_id,
            "title": source["title"],
            "fullText": source,
        }

    if request.session_id:
        session_store.add_turn(
            request.session_id,
            {
                "query": request.query,
                "effective_query": effective_query,
                "answer": result["answer"],
                "documents": result["documents"],
            },
        )

    return {
        "runId": run_id,
        "status": RUN_STORE[run_id]["status"],
        "createdAt": created_at,
        "sessionId": request.session_id,
    }


@app.get("/api/runs")
async def list_runs():
    items = [
        {
            "runId": run_id,
            "title": f"Analysis for: {run.get('query', 'Unknown')}",
            "updatedAt": run["createdAt"],
        }
        for run_id, run in RUN_STORE.items()
    ]
    return {"items": items}


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str):
    run = RUN_STORE.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    result = run.get("result", {})
    source_ids = [
        source_id
        for source_id in SOURCE_STORE
        if source_id.startswith(f"{run_id}_src_")
    ]
    answer = result.get("answer", "No answer generated.")
    reasoning_steps = result.get("reasoning_steps", [])
    carbon_tons = float(result.get("carbonCountInTons", 0.0))
    carbon_grams = carbon_tons * 1_000_000 if carbon_tons else DEFAULT_CARBON_G

    return {
        "runId": run_id,
        "status": run.get("status", RUN_STATUS_COMPLETED),
        "sessionId": run.get("sessionId"),
        "title": f"Legal Analysis: {run.get('query')}",
        "lastUpdatedAt": run["createdAt"],
        "keyFinding": {
            "summary": answer,
            "impactLevel": "medium",
            "actionRequired": False,
        },
        "statutoryBasis": {
            "analysis": [
                {
                    "text": answer,
                    "citations": source_ids,
                }
            ]
        },
        "precedents": [],
        "agentCommentary": {
            "aiGenerated": True,
            "content": answer,
            "suggestedActions": [],
        },
        "reasoningPath": {
            "engine": "orchestrator_pipeline",
            "steps": reasoning_steps,
            "trustScore": DEFAULT_TRUST_SCORE,
            "carbonTotalG": carbon_grams,
        },
        "references": {
            "sourceIds": source_ids,
        },
    }


@app.get("/api/sources/{source_id}")
async def get_source(source_id: str):
    source = SOURCE_STORE.get(source_id)
    if not source:
        raise HTTPException(status_code=404, detail=f"Source {source_id} not found")
    return source

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/api/stats")
async def get_stats():
    return retriever.get_index_stats()

@app.get("/api/debug/retrieval")
async def debug_retrieval(query: str):
    return retriever.debug_search(query)
