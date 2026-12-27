"""Local HTTP adapter for Wine Intelligence's existing AgentWorkflow.

Launch from the project root:
    python -m uvicorn web.api:app --host 127.0.0.1 --port 8000 --workers 1

The API is a local academic demonstration, not an authenticated web service.
No supplier messages or direct business database writes are performed here.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from copy import deepcopy
from datetime import datetime, timezone
from threading import Lock
from typing import Literal
from uuid import uuid4
import logging
import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from web.live_trace import TraceCursor

log = logging.getLogger(__name__)
WAITING = {"waiting_clarification", "waiting_approval"}


def now():
    return datetime.now(timezone.utc).isoformat()


def default_workflow():
    # Import lazily so that /health and /docs work without an LLM call.
    from harness.workflow import AgentWorkflow
    return AgentWorkflow()


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ChatRequest(Payload):
    message: str = Field(min_length=1, max_length=4000)
    write_authorized: StrictBool = False


class DecisionRequest(Payload):
    order_id: int = Field(gt=0, strict=True)
    decision: Literal["approved", "rejected"]
    actor: str = Field(min_length=1, max_length=120)
    manager_confirmed: StrictBool
    comment: str = Field(default="", max_length=1000)


def create_app(workflow_factory=default_workflow, *, trace_path=None):
    lock = Lock()
    sessions: dict[str, dict] = {}
    jobs: dict[str, dict] = {}
    owners: dict[str, str] = {}
    trace_sources: dict[str, tuple] = {}
    # One dedicated worker serializes access to the existing Harness and SQLite.
    # It also keeps the provider's rate limiter and state on the same worker.
    runtime = {"workflow": None, "executor": None}

    @asynccontextmanager
    async def lifespan(app):
        runtime["executor"] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wine-harness")
        try:
            yield
        finally:
            runtime["executor"].shutdown(wait=True, cancel_futures=True)
            runtime["executor"] = None
            runtime["workflow"] = None

    app = FastAPI(title="Wine Intelligence API", version="0.2.0", lifespan=lifespan,
                  description="Local demonstration of the Agent Harness. No real supplier transmission.")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def local_origin(request: Request, call_next):
        # No CORS is enabled. Reject cross-origin browser writes as well.
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.url.netloc}":
            return JSONResponse(status_code=403, content={"detail": "Cross-origin request not permitted."})
        return await call_next(request)

    def require_session(sid):
        session = sessions.get(sid)
        if session is None:
            raise HTTPException(404, "Unknown session.")
        return session

    def ready_session(sid):
        session = require_session(sid)
        if session["active_job_id"]:
            raise HTTPException(409, "A task is already running in this session.")
        if session["requires_review"]:
            raise HTTPException(409, "An execution ended unexpectedly. Review persisted state before continuing.")
        return session

    def snapshot_task(w, task, sid):
        if task.session_id != sid:
            raise RuntimeError("Workflow returned a task owned by another session.")
        context = task.context
        status = task.status
        if status == "failed":
            response = "La tâche a échoué. Consulte le terminal et vérifie les données enregistrées avant toute nouvelle tentative."
        else:
            response = (context.clarification_question if status == "waiting_clarification"
                        else context.final_response)
        # Do not send internal prompts, raw traces, exception text, or credentials.
        pending_orders = []
        if status == "waiting_approval":
            for order_id in context.pending_order_ids:
                history = w.approval_manager.get_approval_history(order_id)
                if len(history) > 1:
                    raise RuntimeError("Unexpected duplicate approval audit.")
                decision = history[0]["decision"] if history else None
                if decision not in (None, "approved", "rejected"):
                    raise RuntimeError("Unexpected approval audit status.")
                pending_orders.append({"order_id": order_id, "decision": decision})
        return {
            "task_id": str(task.task_id), "status": status, "skill": task.skill,
            "response": response or ("La tâche est terminée sans réponse." if status == "completed"
                                    else "La tâche n'a pas pu fournir de réponse."),
            "iterations": context.iteration_count, "tool_calls": context.tool_call_count,
            "pending_orders": pending_orders,
        }

    def run_job(jid, sid, action, payload, pending):
        with lock:
            job = jobs[jid]
            job.update(status="running", started_at=now())
        try:
            if runtime["workflow"] is None:
                runtime["workflow"] = workflow_factory()
            w = runtime["workflow"]
            # Record the end of the trace before invoking the task. The source
            # path and offset are private and are never returned by the job API.
            try:
                source = trace_path
                if source is None:
                    from config import TRACE_FILE
                    source = TRACE_FILE
                file = Path(source).resolve()
                offset = file.stat().st_size if file.exists() else 0
                with lock:
                    trace_sources[jid] = (file, offset, pending["task_id"] if pending else None)
            except Exception:
                log.warning("Trace source unavailable for this job; job status remains available.")

            if action == "chat":
                task = w.run(payload.message, sid, write_authorized=payload.write_authorized)
            elif action == "clarify":
                task = w.resume_after_clarification(pending["task_id"], sid, payload.message)
            elif action == "decision":
                # The workflow validates ownership, permission, and the approval audit.
                w.decide_order(pending["task_id"], sid, payload.order_id, payload.decision,
                               payload.actor, "manager", payload.comment)
                task = w.state_manager.load_task(pending["task_id"])
            elif action == "resume":
                task = w.resume_after_approval(pending["task_id"], sid)
            else:
                raise RuntimeError("Unknown action.")

            result = snapshot_task(w, task, sid)
            with lock:
                session = sessions[sid]
                if action != "decision":
                    session["history"].append({"role": "assistant", "content": result["response"],
                                               "task": result})
                session["pending"] = result if result["status"] in WAITING else None
                if result["status"] == "failed":
                    # A task may fail after a persistent write; do not silently allow a retry.
                    session["requires_review"] = True
                job.update(status="finished", result=result, finished_at=now())
                session["active_job_id"] = None
        except Exception:
            # The full stack trace remains in the local terminal only.
            log.exception("Workflow execution failed for job %s", jid)
            with lock:
                jobs[jid].update(status="error",
                                 error="Execution stopped unexpectedly. Check the local terminal and saved state; do not automatically repeat the request.",
                                 finished_at=now())
                sessions[sid]["requires_review"] = True
                sessions[sid]["active_job_id"] = None

    def submit(session, action, payload=None):
        # Called only while holding lock, after the appropriate state checks.
        executor = runtime["executor"]
        if executor is None:
            raise HTTPException(503, "Worker is unavailable.")
        jid = uuid4().hex
        sid = session["session_id"]
        pending = deepcopy(session["pending"])
        job = {"job_id": jid, "action": action, "status": "queued", "created_at": now(),
               "started_at": None, "finished_at": None, "result": None, "error": None}
        jobs[jid] = job
        owners[jid] = sid
        session["active_job_id"] = jid
        if action in ("chat", "clarify"):
            session["history"].append({"role": "user", "content": payload.message})
        executor.submit(run_job, jid, sid, action, payload, pending)
        return deepcopy(job)

    @app.get("/api/health")
    def health():
        return {"status": "ok", "mode": "local_demo", "worker": "single",
                "supplier_transmission": False}

    @app.post("/api/sessions", status_code=201)
    def new_session():
        with lock:
            sid = "web_" + uuid4().hex
            sessions[sid] = {"session_id": sid, "created_at": now(), "history": [],
                             "pending": None, "active_job_id": None, "requires_review": False}
            return deepcopy(sessions[sid])

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str):
        with lock:
            return deepcopy(require_session(session_id))

    @app.post("/api/sessions/{session_id}/chat", status_code=202)
    def chat(session_id: str, request: ChatRequest):
        with lock:
            session = ready_session(session_id)
            pending = session["pending"]
            if pending and pending["status"] == "waiting_approval":
                raise HTTPException(409, "Resolve the human approval before continuing.")
            if pending and pending["status"] == "waiting_clarification":
                if request.write_authorized:
                    raise HTTPException(409, "Clarification resumes in read-only mode.")
                return submit(session, "clarify", request)
            return submit(session, "chat", request)

    @app.post("/api/sessions/{session_id}/decisions", status_code=202)
    def decide(session_id: str, request: DecisionRequest):
        with lock:
            session = ready_session(session_id)
            pending = session["pending"]
            if not pending or pending["status"] != "waiting_approval":
                raise HTTPException(409, "No task is waiting for approval.")
            if not request.manager_confirmed:
                raise HTTPException(403, "Explicit demo manager confirmation is required.")
            order = next((o for o in pending["pending_orders"] if o["order_id"] == request.order_id), None)
            if order is None:
                raise HTTPException(404, "Order is not awaiting a decision in this session.")
            if order["decision"] is not None:
                raise HTTPException(409, "A decision is already recorded for this order.")
            return submit(session, "decision", request)

    @app.post("/api/sessions/{session_id}/resume", status_code=202)
    def resume(session_id: str):
        with lock:
            session = ready_session(session_id)
            pending = session["pending"]
            if not pending or pending["status"] != "waiting_approval":
                raise HTTPException(409, "No approval task to resume.")
            orders = pending["pending_orders"]
            if not orders or any(o["decision"] not in ("approved", "rejected") for o in orders):
                raise HTTPException(409, "All pending orders need a human decision first.")
            return submit(session, "resume")

    @app.get("/api/sessions/{session_id}/jobs/{job_id}")
    def get_job(session_id: str, job_id: str):
        with lock:
            require_session(session_id)
            job = jobs.get(job_id)
            # Jobs are owned by the session even after completion.
            if job is None or owners.get(job_id) != session_id:
                raise HTTPException(404, "Unknown job in this session.")
            return deepcopy(job)

    @app.get("/api/sessions/{session_id}/jobs/{job_id}/events")
    async def stream_events(session_id: str, job_id: str, request: Request):
        # Check ownership before starting the stream.
        with lock:
            require_session(session_id)
            if job_id not in jobs or owners.get(job_id) != session_id:
                raise HTTPException(404, "Unknown job in this session.")

        def frame(name, data):
            return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        async def generate():
            cursor = None
            previous_status = None
            last_heartbeat = 0
            while not await request.is_disconnected():
                with lock:
                    job = deepcopy(jobs[job_id])
                    source = trace_sources.get(job_id)
                if cursor is None and source is not None:
                    file, offset, task_id = source
                    cursor = TraceCursor(file, offset, session_id, task_id)
                status = job["status"]
                if status != previous_status:
                    previous_status = status
                    yield frame("job", {"job_id": job_id, "status": status})
                more = False
                if cursor is not None and not cursor.unavailable:
                    events, more = await asyncio.to_thread(cursor.read)
                    for event in events:
                        yield frame("trace", event)
                if status in ("finished", "error") and not more:
                    yield frame("end", {"job_id": job_id, "status": status,
                                         "trace_available": bool(cursor and cursor.task_id and not cursor.unavailable)})
                    return
                last_heartbeat += 1
                if last_heartbeat >= 20:
                    yield ": heartbeat\n\n"
                    last_heartbeat = 0
                await asyncio.sleep(0.5)

        return StreamingResponse(generate(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache, no-transform",
                                          "X-Accel-Buffering": "no"})

    return app


app = create_app()
