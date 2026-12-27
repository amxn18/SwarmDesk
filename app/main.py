from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from jinja2 import TemplateNotFound
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field, field_validator
from starlette.responses import Response
from starlette.templating import Jinja2Templates

from app.agents.workflow import build
from app.config import settings
from app.db import connect, event, facts, history, init, message, policies
from app.services.guardrails import validate
from app.services.memory import index


BASE_DIR = Path(__file__).resolve().parent
logger = logging.getLogger("swarmdesk.api")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Open shared resources once and close them cleanly when the server exits."""
    missing = []
    if not settings.database_url:
        missing.append("DATABASE_URL")
    if not settings.groq_api_key:
        missing.append("GROQ_API_KEY")
    if not settings.pinecone_api_key:
        missing.append("PINECONE_API_KEY")
    if settings.langsmith_tracing and not settings.langsmith_api_key:
        missing.append("LANGSMITH_API_KEY (required when LANGSMITH_TRACING=true)")
    if missing:
        raise RuntimeError("Missing required environment settings: " + ", ".join(missing))

    # Pydantic reads the project's .env; LangSmith's automatic tracer reads the
    # process environment. Forward only the configured tracing values here.
    os.environ["LANGSMITH_TRACING"] = "true" if settings.langsmith_tracing else "false"
    if settings.langsmith_tracing:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint

    # Create application tables and idempotently load the small local demo dataset.
    init()

    pool = ConnectionPool(
        conninfo=settings.database_url,
        min_size=1,
        max_size=10,
        kwargs={"autocommit": True, "prepare_threshold": 0},
        open=False,
    )
    try:
        pool.open(wait=True, timeout=15)
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()

        # Validate the configured Pinecone index once at startup. Policy documents
        # are intentionally not re-embedded on every restart; ingestion is separate.
        index()
        application.state.workflow = build(checkpointer)
        application.state.db_pool = pool
        logger.info("SwarmDesk services initialized")
        yield
    finally:
        application.state.workflow = None
        application.state.db_pool = None
        pool.close()


app = FastAPI(
    title="SwarmDesk Support API",
    version="0.5.0",
    description="Order support, policy retrieval, customer memory, and human-reviewed refunds.",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


@app.middleware("http")
async def request_metrics(request: Request, call_next):
    """Add a request ID and latency header without logging request content."""
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    start = time.perf_counter()
    response: Response | None = None
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        if response is not None:
            response.headers["X-Process-Time-Ms"] = str(duration_ms)
            status_code = response.status_code
        else:
            status_code = 500
        logger.info(
            "http_request method=%s path=%s status=%s duration_ms=%s request_id=%s",
            request.method,
            request.url.path,
            status_code,
            duration_ms,
            request_id,
        )


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("question")
    @classmethod
    def trim_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question cannot be blank")
        return value

    @field_validator("thread_id")
    @classmethod
    def validate_thread_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value or any(ord(char) < 32 for char in value):
            raise ValueError("thread_id must be a non-empty printable identifier")
        return value


class ApprovalRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=128)
    approved: bool
    request_id: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator("thread_id")
    @classmethod
    def trim_thread_id(cls, value: str) -> str:
        value = value.strip()
        if not value or any(ord(char) < 32 for char in value):
            raise ValueError("thread_id must be a non-empty printable identifier")
        return value


def get_workflow(request: Request):
    graph = getattr(request.app.state, "workflow", None)
    if graph is None:
        raise HTTPException(status_code=503, detail="Workflow is not ready")
    return graph


def graph_config(thread_id: str) -> dict[str, dict[str, str]]:
    return {"configurable": {"thread_id": thread_id}}


def graph_view(graph: Any, thread_id: str) -> dict[str, Any]:
    snapshot = graph.get_state(graph_config(thread_id))
    if snapshot is None or not snapshot.values:
        raise HTTPException(status_code=404, detail="Conversation state not found")
    if snapshot.interrupts:
        return {
            "thread_id": thread_id,
            "status": "approval_required",
            "approval": snapshot.interrupts[0].value,
        }
    return {
        "thread_id": thread_id,
        "status": "completed",
        "answer": snapshot.values.get("answer") or "No response available.",
    }


@app.get("/", include_in_schema=False)
def home(request: Request):
    template_path = BASE_DIR / "templates" / "index.html"
    if not template_path.is_file() or template_path.stat().st_size == 0:
        return {"service": "SwarmDesk Support API", "docs": "/docs"}
    try:
        return templates.TemplateResponse(request=request, name="index.html", context={})
    except TemplateNotFound:
        # Backend development can proceed before the frontend phase is implemented.
        return {"service": "SwarmDesk Support API", "docs": "/docs"}


@app.post("/api/chat")
def chat(req: ChatRequest, request: Request):
    graph = get_workflow(request)
    thread_id = req.thread_id or str(uuid.uuid4())
    config = graph_config(thread_id)

    # Do not append new input to a paused graph; the reviewer must resolve it first.
    prior = graph.get_state(config)
    if prior is not None and prior.interrupts:
        raise HTTPException(
            status_code=409,
            detail="Resolve the pending human approval before sending another message on this thread.",
        )

    try:
        validate(req.question)
    except ValueError as exc:
        event(thread_id, "guardrail_blocked", {"reason": str(exc)[:160]})
        return {
            "thread_id": thread_id,
            "status": "completed",
            "answer": "I cannot help with that request.",
        }
    except Exception as exc:
        logger.warning("Input safety check unavailable (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Input safety check is temporarily unavailable") from exc

    message(thread_id, "user", req.question)
    started = time.perf_counter()
    try:
        graph.invoke(
            {"question": req.question, "thread_id": thread_id},
            config={**config, "run_name": "swarmdesk_chat", "tags": ["swarmdesk", "chat"],
                    "metadata": {"operation": "chat"}},
        )
        result = graph_view(graph, thread_id)
        if result["status"] == "completed":
            message(thread_id, "assistant", result["answer"])
        logger.info(
            "workflow_complete thread_id=%s status=%s duration_ms=%s",
            thread_id,
            result["status"],
            round((time.perf_counter() - started) * 1000, 2),
        )
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Chat workflow failed (thread_id=%s)", thread_id)
        event(thread_id, "workflow_error", {"error_type": type(exc).__name__})
        raise HTTPException(status_code=500, detail="Workflow failed; check server logs") from exc


@app.post("/api/approve")
def approve(req: ApprovalRequest, request: Request):
    graph = get_workflow(request)
    config = graph_config(req.thread_id)
    snapshot = graph.get_state(config)
    if snapshot is None or not snapshot.interrupts:
        raise HTTPException(status_code=409, detail="No pending approval for this thread")

    approval = snapshot.interrupts[0].value
    if not isinstance(approval, dict) or approval.get("type") != "refund_approval":
        raise HTTPException(status_code=409, detail="The pending workflow step is not a refund approval")
    if req.request_id and str(approval.get("request_id")) != req.request_id:
        raise HTTPException(status_code=409, detail="Approval request ID does not match the pending request")

    started = time.perf_counter()
    try:
        graph.invoke(
            Command(resume={"approved": req.approved}),
            config={**config, "run_name": "swarmdesk_refund_review", "tags": ["swarmdesk", "human-review"],
                    "metadata": {"operation": "refund_approval"}},
        )
        result = graph_view(graph, req.thread_id)
        if result["status"] == "completed":
            message(req.thread_id, "assistant", result["answer"])
        logger.info(
            "approval_resumed thread_id=%s approved=%s duration_ms=%s",
            req.thread_id,
            req.approved,
            round((time.perf_counter() - started) * 1000, 2),
        )
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Refund approval failed (thread_id=%s)", req.thread_id)
        event(req.thread_id, "approval_error", {"error_type": type(exc).__name__})
        raise HTTPException(status_code=500, detail="Approval failed; check server logs") from exc


@app.get("/api/health")
def health(request: Request):
    """Liveness endpoint; it does not make costly model calls."""
    return {"ok": getattr(request.app.state, "workflow", None) is not None}


@app.get("/api/ready")
def readiness(request: Request):
    """Readiness endpoint after database, checkpointing, and Pinecone startup checks."""
    ready = getattr(request.app.state, "workflow", None) is not None
    return {"ready": ready, "checks": {"database": ready, "graph": ready, "pinecone": ready}}


@app.get("/api/events/{thread_id}")
def get_events(thread_id: str, request: Request):
    get_workflow(request)
    with connect() as conn:
        rows = conn.execute(
            "SELECT kind,detail,created_at FROM events WHERE thread_id=%s ORDER BY created_at,id",
            (thread_id,),
        ).fetchall()
    return [
        {"kind": row["kind"], "detail": row["detail"], "created_at": row["created_at"]}
        for row in rows
    ]


@app.get("/api/knowledge")
def knowledge(request: Request):
    get_workflow(request)
    docs = policies()
    return {
        "documents": [{"id": doc["id"], "title": doc["title"]} for doc in docs],
        "metadata_source": "postgresql",
        "retrieval_source": "pinecone",
    }


@app.get("/api/orders")
def orders(request: Request):
    """Synthetic local-demo data only; protect or remove before public deployment."""
    get_workflow(request)
    with connect() as conn:
        rows = conn.execute("SELECT id,status,amount,refunded FROM orders ORDER BY id").fetchall()
    return {"orders": [dict(row, amount=float(row["amount"])) for row in rows]}


@app.get("/api/history/{thread_id}")
def conversation_history(thread_id: str, request: Request):
    get_workflow(request)
    return history(thread_id)


@app.get("/api/memory/{thread_id}")
def memory_info(thread_id: str, request: Request):
    """Thread-scoped debug endpoint; do not expose publicly without user auth."""
    get_workflow(request)
    return {
        "thread_id": thread_id,
        "facts": facts(thread_id),
        "namespace": "customer-memory",
        "index": settings.pinecone_index,
    }


@app.get("/api/refund-requests/{thread_id}")
def refund_requests(thread_id: str, request: Request):
    """Reviewer/debug view; do not expose publicly without reviewer authentication."""
    get_workflow(request)
    with connect() as conn:
        rows = conn.execute(
            "SELECT id,order_id,decision,amount,created_at,decided_at "
            "FROM refund_requests WHERE thread_id=%s ORDER BY created_at DESC",
            (thread_id,),
        ).fetchall()
    return [
        {
            "id": str(row["id"]),
            "order_id": row["order_id"],
            "decision": row["decision"],
            "amount": float(row["amount"]),
            "created_at": row["created_at"],
            "decided_at": row["decided_at"],
        }
        for row in rows
    ]
