
from typing import TypedDict
from time import perf_counter
from pydantic import BaseModel, ConfigDict, Field, ValidationError
import json

from langgraph.graph import StateGraph, START, END

from config import (
    MAX_ITERATIONS,
    MAX_TOOL_CALLS,
    GRAPH_RECURSION_LIMIT,
    MAX_RETRIES,
    APPROVAL_THRESHOLD
)

from models.schemas import TaskState, ToolCall
from models.llm_provider import build_llm_provider

from harness.tool_registry import build_tool_registry
from harness.skill_registry import build_skill_registry
from harness.skill_router import SkillRouter
from harness.context_builder import ContextBuilder
from harness.state import StateManager
from harness.guardrails import Guardrails, GuardrailViolation
from harness.stock_report import (StockReportSelection, STOCK_SELECTION_INSTRUCTIONS,
                                  validate_stock_source)
from harness.refusal import REFUSAL_INSTRUCTIONS, RefusalInput, verified_refusal, refusal_tool_for_skill, supplier_mismatch_evidence, parse_refusal_content
from harness.retry import RetryHandler, is_retryable
from harness.rate_limiter import RateLimitBudgetError
from harness.tracing import TraceLogger
from harness.approval import ApprovalManager, ApprovalError
from harness.approval_summary import format_approval_summary
from harness.semantic_constraints import (PairingConstraints, PairingSelection,
    EXTRACTION_INSTRUCTIONS, SELECTION_INSTRUCTIONS, verified_candidates, render_selection)


# ==========================================
# LANGGRAPH STATE
# ==========================================

class GraphState(TypedDict, total=False):

    task_id: str
    skill_name: str
    messages: list[dict]
    tools: list[dict]
    allowed_tools: list[str]
    allow_write: bool
    write_authorized: bool
    resume_approval: bool
    approval_order_ids: list[int]
    resume_clarification: bool
    clarification_answer: str

    pairing_constraints: dict
    pending_tool_calls: list[dict]

    next_step: str


# ==========================================
# AGENT WORKFLOW
# ==========================================

class ClarificationError(ValueError):
    """Invalid clarification or task/session mismatch."""


class ClarificationInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1000)


CLARIFICATION_TOOL = {
    "type": "function",
    "function": {
        "name": "request_clarification",
        "description": (
            "Pause the task and ask the user for missing information. "
            "Call this tool alone when the user's intent or a necessary "
            "parameter cannot be resolved from the conversation and tool results. "
            "Do not guess missing IDs, quantities or other required information. "
            "The question must be in the user's language."
        ),
        "parameters": ClarificationInput.model_json_schema(),
    },
}

CLARIFICATION_INSTRUCTIONS = (
    "\nIf information needed to complete the request is missing and cannot "
    "be resolved from the available context or safe lookups, call "
    "request_clarification with a specific question in the user's language. "
    "Call request_clarification alone, never together with any business tool. "
    "Do not return a plain-text clarification instead of this tool call. "
    "This also applies after successful business tool calls. "
    "Only return a final answer when the user's request can be answered."
)


class AgentWorkflow:

    def __init__(self, provider=None):

        # Optional dependency injection; default selection comes from config/env.
        self.provider = provider if provider is not None else build_llm_provider()

        self.tool_registry = build_tool_registry()

        self.skill_registry = build_skill_registry(
            self.tool_registry
        )

        self.router = SkillRouter(
            self.provider,
            self.skill_registry
        )

        self.context_builder = ContextBuilder(
            self.skill_registry
        )

        self.state_manager = StateManager()

        self.guardrails = Guardrails()
        self.retry_handler = RetryHandler()
        self.tracer = TraceLogger()
        self.approval_manager = ApprovalManager()

        self.graph = self.build_graph()


    # ======================================
    # NODE 1: INITIALIZE TASK
    # ======================================

    def initialize_task(self, state: GraphState):

        task = self.state_manager.load_task(
            state["task_id"]
        )

        task.status = "running"

        self.state_manager.save_task(task)

        return {
            "task_id": task.task_id
        }


    # ======================================
    # NODE 2: ROUTE REQUEST
    # ======================================

    def route_request(self, state: GraphState):

        task = self.state_manager.load_task(
            state["task_id"]
        )

        routing_request = task.request
        if state.get("resume_clarification"):
            # The original request remains immutable. Route the full dialogue.
            routing_request = json.dumps(task.context.messages, ensure_ascii=False)

        routing = self.execute_llm_with_retry(
            task,
            lambda: self.router.route(routing_request),
            "skill_routing"
        )

        self.tracer.log(
            task.task_id,
            "routing_decision",
            routing=routing.model_dump(mode="json")
        )

        # Out-of-scope request

        if routing.status == "out_of_scope":

            task.status = "rejected"

            task.context.final_response = (
                "Je peux uniquement vous aider avec "
                "les vins, la gestion de la cave et "
                "les commandes fournisseurs."
            )

            self.state_manager.save_task(task)

            return {"next_step": "end"}

        # Missing intent

        if routing.status == "clarification_required":

            task.status = "waiting_clarification"

            task.context.clarification_question = (
                routing.clarification_question
            )

            messages = list(task.context.messages) if state.get("resume_clarification") else [
                {"role": "user", "content": task.request}
            ]
            messages.append({"role": "assistant", "content": routing.clarification_question})
            task.context.messages = messages
            task.context.final_response = None
            self.state_manager.save_task(task)
            self.tracer.log(task.task_id, "clarification_required",
                            question=routing.clarification_question, stage="routing")

            return {"next_step": "end"}

        # Valid skill

        task.skill = routing.skill

        self.state_manager.save_task(task)

        return {
            "skill_name": routing.skill,
            "next_step": "build_context"
        }


    # ======================================
    # NODE 3: BUILD CONTEXT
    # ======================================

    def build_context(self, state: GraphState):

        task = self.state_manager.load_task(
            state["task_id"]
        )

        # Only the trusted application can authorize draft creation.
        # The LLM cannot set write_authorized.

        context = self.context_builder.build(
            user_request=task.request,
            skill_name=task.skill,
            write_authorized=(state.get("write_authorized") is True)
        )

        if context.allow_write:
            context.messages[0]["content"] += (
                "\nDraft creation is authorized by the application, "
                "but create an order only for an explicit user request. "
                "A cost estimate is not a creation request. "
                "Never approve, send, or modify stock. "
                "After an order is created, use its actual ID and status."
            )

        if state.get("resume_clarification"):
            # Keep each original user/assistant turn, without duplicating request.
            context.messages[:] = [context.messages[0], *task.context.messages]

        task.context.messages = context.messages

        self.state_manager.save_task(task)

        self.tracer.log(
            task.task_id,
            "context_built",
            skill=context.skill_name,
            allowed_tools=sorted(context.allowed_tools),
            allow_write=context.allow_write
        )

        return {
            "messages": context.messages,
            "tools": context.tools,
            "allowed_tools": sorted(
                context.allowed_tools
            ),
            "allow_write": context.allow_write,
            "pending_tool_calls": []
        }


    # ======================================
    # NODE 4: CALL LLM
    # ======================================

    def call_llm(self, state: GraphState):

        task = self.state_manager.load_task(
            state["task_id"]
        )

        # Extract once per graph invocation; a resumed clarification re-extracts
        # from the complete dialogue. Each inference uses the global budget.
        if task.skill == "wine_pairing" and "pairing_constraints" not in state:
            if task.context.iteration_count >= MAX_ITERATIONS:
                return self.fail_task(task, "Maximum iterations before constraint extraction.")
            task.context.iteration_count += 1
            self.state_manager.save_task(task)
            dialogue = [m for m in state["messages"]
                        if m.get("role") in {"user", "assistant"} and m.get("content")]
            constraints = self.execute_llm_with_retry(task, lambda:
                self.provider.generate_structured([
                    {"role": "system", "content": EXTRACTION_INSTRUCTIONS},
                    {"role": "user", "content": json.dumps(dialogue, ensure_ascii=False)}
                ], PairingConstraints), "pairing_constraint_extraction")
            constraints = PairingConstraints.model_validate(constraints)
            state = {**state, "pairing_constraints": constraints.model_dump(mode="json")}
            self.tracer.log(task.task_id, "pairing_constraints", constraints=state["pairing_constraints"])
            if constraints.clarification_question is not None:
                return self.finish_clarification(
                    task, state, constraints.clarification_question.strip(),
                    stage="pairing_constraint_extraction"
                )

        # Check execution limit

        if task.context.iteration_count >= MAX_ITERATIONS:

            return self.fail_task(
                task,
                "Maximum LLM iterations reached."
            )

        task.context.iteration_count += 1

        self.state_manager.save_task(task)

        self.tracer.log(
            task.task_id,
            "llm_call",
            provider=getattr(self.provider, "name", type(self.provider).__name__),
            model=getattr(self.provider, "model", None),
            iteration=task.context.iteration_count
        )

        # Expose the workflow control tool separately from business tools.
        # The business-tool allowlist and write authorization remain unchanged.
        llm_messages = [dict(message) for message in state["messages"]]
        llm_messages[0]["content"] += CLARIFICATION_INSTRUCTIONS
        if task.skill == "inventory_management":
            llm_messages[0]["content"] += (
                "\nFor reports using get_low_stock_wines, retrieve the complete candidate "
                "set with include_out_of_stock=true and limit=60. Apply the user's "
                "stock-status filters and requested report length only after retrieval. "
                "Do not use a smaller database limit to implement a display limit."
            )
        if task.skill == "wine_pairing":
            llm_messages[0]["content"] += (
                "\nExtracted user constraints (JSON): " + json.dumps(state["pairing_constraints"], ensure_ascii=False)
                + "\nRespect all hard constraints. Search with in_stock_only=true. "
                  "Use matching search filters where supported; for alternatives search each relevant value "
                  "or retrieve a broad complete set (limit=60). Never silently relax hard constraints. "
                  "If a strict requirement is unsupported, request clarification or explain the limitation."
            )
        llm_tools = [*state["tools"], CLARIFICATION_TOOL]
        if not state.get("resume_approval"):
            llm_messages[0]["content"] += REFUSAL_INSTRUCTIONS
            llm_tools.append(refusal_tool_for_skill(task.skill, state["allow_write"]))

        # Call the selected LLM provider with retry protection

        try:
            response = self.execute_llm_with_retry(
                task,
                lambda: self.provider.chat_with_tools(
                    messages=llm_messages,
                    tools=llm_tools
                ),
                "tool_calling"
            )
        except Exception as error:
            # Recover only a temporary inference/admission failure during a
            # resumed approval task. Never retry a business write here.
            if (state.get("resume_approval")
                    and state.get("approval_order_ids")
                    and (is_retryable(error) or isinstance(error, RateLimitBudgetError))):
                return self.pause_after_approval_error(
                    task, state["approval_order_ids"], error
                )
            raise

        # Convert the provider-neutral message into a dictionary

        assistant_message = response.model_dump(
            mode="json",
            exclude_none=True
        )

        self.tracer.log(
            task.task_id, "llm_response",
            iteration=task.context.iteration_count,
            response=assistant_message
        )

        messages = [
            *state["messages"],
            assistant_message
        ]

        task.context.messages = messages

        # If the LLM requests tools

        if response.tool_calls:

            calls = [
                {
                    "tool_name": call.function.name,
                    "arguments": dict(
                        call.function.arguments
                    )
                }
                for call in response.tool_calls
            ]

            if any(call["tool_name"] == "request_refusal" for call in calls):
                return self.request_refusal(task, state, calls)

            if any(call["tool_name"] == "request_clarification" for call in calls):
                return self.request_clarification(task, state, calls)

            self.state_manager.save_task(task)

            return {
                "messages": messages,
                "pending_tool_calls": calls,
                **({"pairing_constraints": state["pairing_constraints"]} if task.skill == "wine_pairing" else {}),
                "next_step": "execute_tools"
            }

        # If the LLM returns a final answer

        answer = (response.content or "").strip()

        if not answer:

            return self.fail_task(
                task,
                "The LLM returned an empty response."
            )

        # Some providers return control arguments as JSON content rather than
        # a native tool call. Recover only the strict refusal schema.
        refusal = parse_refusal_content(answer)
        if refusal is not None:
            return self.request_refusal(
                task, state,
                [{"tool_name": "request_refusal",
                  "arguments": refusal.model_dump()}],
                source="structured_content"
            )

        # Avoid accepting ungrounded answers

        if not any(
            result.success
            for result in task.context.tool_results
        ):

            # A known domain rejection is authoritative even when the LLM
            # returns prose instead of invoking the refusal control tool.
            # Never accept the prose itself, or reinterpret infrastructure errors.
            if (not state.get("resume_approval")
                    and task.skill == "supplier_order"
                    and task.context.tool_results
                    and supplier_mismatch_evidence(task.context.tool_results[-1])):
                refusal_answer = verified_refusal(task, "supplier_mismatch", state["allow_write"])
                return self.finish_refusal(task, state, "supplier_mismatch",
                                           refusal_answer, source="verified_tool_rejection")
            return self.fail_task(
                task,
                "No successful tool execution before final answer."
            )

        # Validate final response. A simple stock report needs a structured
        # selection from the LLM rather than unconditional full-list formatting.
        stock_selection = None
        stock_result = self.guardrails.stock_report_result(task)
        if stock_result is not None:
            if task.context.iteration_count >= MAX_ITERATIONS:
                return self.fail_task(task, "Maximum LLM iterations reached before stock selection.")
            task.context.iteration_count += 1
            self.state_manager.save_task(task)
            dialogue = [
                {"role": message["role"], "content": message.get("content", "")}
                for message in state["messages"]
                if message.get("role") in {"user", "assistant"}
                and message.get("content")
            ]
            selection_messages = [
                {"role": "system", "content": STOCK_SELECTION_INSTRUCTIONS},
                {"role": "user", "content": json.dumps({
                    "conversation": dialogue,
                    "verified_stock_rows": stock_result.data["wines"]
                }, ensure_ascii=False)}
            ]
            stock_selection = self.execute_llm_with_retry(
                task,
                lambda: self.provider.generate_structured(
                    selection_messages, StockReportSelection
                ),
                "stock_report_selection"
            )
            stock_selection = StockReportSelection.model_validate(stock_selection)
            source_calls = [
                call["function"]["arguments"]
                for message in state["messages"]
                if message.get("role") == "assistant"
                for call in (message.get("tool_calls") or [])
                if call["function"]["name"] == "get_low_stock_wines"
            ]
            if len(source_calls) != 1:
                return self.fail_task(task, "Missing or ambiguous stock report source call.")
            try:
                source_input = self.tool_registry.get_tool("get_low_stock_wines").input_schema
                source_arguments = source_input.model_validate(source_calls[0]).model_dump()
                validate_stock_source(stock_result.data, stock_selection, source_arguments)
            except ValueError as error:
                return self.fail_task(task, f"Incomplete stock report evidence: {error}")
            self.tracer.log(task.task_id, "stock_report_selection",
                            selection=stock_selection.model_dump(mode="json"))

        validated_answer = self.guardrails.validate_final_response(
            task, answer, stock_selection=stock_selection
        )

        if task.skill == "wine_pairing":
            constraints = PairingConstraints.model_validate(state["pairing_constraints"])
            evidence = [r for r in task.context.tool_results if r.success and r.data is not None]
            if not constraints.unsupported_constraints and not any(
                r.tool_name in {"search_wines", "get_wine_details"}
                or (r.tool_name == "resolve_wine_reference" and r.data.get("status") == "not_found")
                for r in evidence
            ):
                return self.fail_task(task, "No verified wine retrieval before pairing selection.")
            candidates = verified_candidates(task.context.tool_results, constraints)
            selection = PairingSelection(recommendations=[])
            if candidates:
                if task.context.iteration_count >= MAX_ITERATIONS:
                    return self.fail_task(task, "Maximum iterations before pairing selection.")
                task.context.iteration_count += 1
                self.state_manager.save_task(task)
                dialogue = [m for m in state["messages"] if m.get("role") in {"user", "assistant"} and m.get("content")]
                dishes = [r.data for r in task.context.tool_results if r.success and r.tool_name == "get_dish_details"]
                selection = self.execute_llm_with_retry(task, lambda:
                    self.provider.generate_structured([
                        {"role": "system", "content": SELECTION_INSTRUCTIONS},
                        {"role": "user", "content": json.dumps({"conversation": dialogue,
                            "constraints": constraints.model_dump(mode="json"),
                            "eligible_candidates": candidates, "verified_dishes": dishes}, ensure_ascii=False)}
                    ], PairingSelection), "pairing_recommendation_selection")
                selection = PairingSelection.model_validate(selection)
            validated_answer = render_selection(selection, candidates, constraints)
            self.tracer.log(task.task_id, "pairing_selection", selection=selection.model_dump(mode="json"),
                            eligible_ids=[row["wine_id"] for row in candidates])

        # Always report the authoritative persisted order decisions.
        validated_answer += self.order_status_footer(task)

        self.tracer.log(
            task.task_id,
            "output_checked",
            response_modified=(
                validated_answer != answer
            ),
            original_response=answer,
            final_response=validated_answer
        )

        # Keep stored messages consistent

        messages[-1]["content"] = validated_answer

        task.context.messages = messages

        task.context.final_response = (
            validated_answer
        )

        self.state_manager.save_task(task)

        return {
            "messages": messages,
            "pending_tool_calls": [],
            "next_step": "finalize"
        }


    def request_refusal(self, task: TaskState, state: GraphState, calls: list[dict],
                        *, source: str = "control_tool"):
        """Reject through a control path, never through ungrounded output."""
        if len(calls) != 1:
            return self.fail_task(task, "request_refusal must be called alone.")
        if state.get("resume_approval"):
            return self.fail_task(task, "Refusal is not allowed during approval resumption.")
        if task.context.tool_call_count >= MAX_TOOL_CALLS:
            return self.fail_task(task, "Maximum tool calls reached.")
        task.context.tool_call_count += 1
        try:
            reason = RefusalInput.model_validate(calls[0]["arguments"]).reason
            allowed_reasons = refusal_tool_for_skill(
                task.skill, state["allow_write"]
            )["function"]["parameters"]["properties"]["reason"]["enum"]
            if reason not in allowed_reasons:
                raise GuardrailViolation("Refusal reason not available in this context.")
            answer = verified_refusal(task, reason, state["allow_write"])
        except (ValidationError, GuardrailViolation) as error:
            return self.fail_task(task, f"Invalid refusal: {error}")
        return self.finish_refusal(task, state, reason, answer, source=source)

    def finish_refusal(self, task: TaskState, state: GraphState, reason: str,
                       answer: str, *, source: str):
        """Persist a verified refusal without adding a fictitious tool call."""
        messages = [*state["messages"], {"role": "assistant", "content": answer}]
        task.context.messages = messages
        task.context.final_response = answer
        task.context.clarification_question = None
        task.context.error_message = None
        task.status = "rejected"
        self.state_manager.save_task(task)
        self.tracer.log(task.task_id, "request_rejected", reason=reason,
                        response=answer, allow_write=state["allow_write"], source=source)
        return {"messages": messages, "pending_tool_calls": [], "next_step": "end"}


    def request_clarification(self, task: TaskState, state: GraphState, calls: list[dict]):
        """Handle an explicit control request before any business side effect."""
        if len(calls) != 1:
            return self.fail_task(task, "request_clarification must be called alone.")
        if task.context.tool_call_count >= MAX_TOOL_CALLS:
            return self.fail_task(task, "Maximum tool calls reached.")
        try:
            question = ClarificationInput.model_validate(calls[0]["arguments"]).question
        except ValidationError as error:
            return self.fail_task(task, f"Invalid clarification arguments: {error}")

        task.context.tool_call_count += 1
        return self.finish_clarification(task, state, question, stage="control_tool")

    def finish_clarification(
        self, task: TaskState, state: GraphState, question: str, *, stage: str
    ):
        """Persist a clarification and pause the workflow."""
        # Keep a natural dialogue for resumption, not an unmatched tool call.
        messages = [*state["messages"], {"role": "assistant", "content": question}]
        task.context.messages = messages
        task.context.clarification_question = question
        task.context.final_response = None
        task.status = "waiting_clarification"
        self.state_manager.save_task(task)
        self.tracer.log(task.task_id, "clarification_required",
                        question=question, stage=stage)
        return {"messages": messages, "pending_tool_calls": [], "next_step": "end"}


    # ======================================
    # NODE 5: EXECUTE TOOLS
    # ======================================

    def execute_tools(self, state: GraphState):

        task = self.state_manager.load_task(
            state["task_id"]
        )

        calls = state["pending_tool_calls"]

        # Check maximum number of tool calls

        if (
            task.context.tool_call_count + len(calls)
            > MAX_TOOL_CALLS
        ):

            return self.fail_task(
                task,
                "Maximum tool calls reached."
            )

        messages = list(state["messages"])

        # Validate permissions for the whole batch before any side effect.
        validated_calls = [ToolCall.model_validate(raw) for raw in calls]
        for call in validated_calls:
            self.guardrails.validate_tool_call(
                call,
                allowed_tools=set(state["allowed_tools"]),
                allow_write=state["allow_write"]
            )

        for call in validated_calls:

            # Log requested tool and arguments

            self.tracer.log(
                task.task_id,
                "tool_requested",
                tool_name=call.tool_name,
                arguments=call.arguments
            )

            # Execute through the Tool Registry

            result = self.tool_registry.execute(
                call=call,
                allowed_tools=set(
                    state["allowed_tools"]
                ),
                allow_write=state["allow_write"]
            )

            # Log tool result

            self.tracer.log(
                task.task_id,
                "tool_result",
                result=result.model_dump(mode="json")
            )

            # Save the result

            task.context.tool_results.append(
                result
            )

            task.context.tool_call_count += 1

            # Persist the link between the task and its pending order.
            if call.tool_name == "create_purchase_order" and result.success:
                order = result.data or {}
                if order.get("status") == "pending_approval":
                    order_id = order["order_id"]
                    if order_id not in task.context.pending_order_ids:
                        task.context.pending_order_ids.append(order_id)

            # Return the tool result in the internal message format

            messages.append({
                "role": "tool",
                "tool_name": call.tool_name,
                "content": result.model_dump_json()
            })

            task.context.messages = messages

            self.state_manager.save_task(task)

        # Finish the entire tool-call batch so every requested tool has
        # a matching result in the conversation before pausing.
        if task.context.pending_order_ids:
            task.status = "waiting_approval"
            task.context.final_response = format_approval_summary(
                task, APPROVAL_THRESHOLD
            )
            self.state_manager.save_task(task)
            self.tracer.log(
                task.task_id, "approval_required",
                order_ids=list(task.context.pending_order_ids)
            )
            return {
                "messages": messages,
                "pending_tool_calls": [],
                "next_step": "end"
            }

        return {
            "messages": messages,
            "pending_tool_calls": [],
            "next_step": "call_llm"
        }


    # ======================================
    # HUMAN APPROVAL / RESUMPTION
    # ======================================

    def _waiting_task(self, task_id: str, session_id: str) -> TaskState:
        task = self.state_manager.load_task(task_id)
        if task.session_id != session_id:
            raise ApprovalError("Task does not belong to this session.")
        if task.status != "waiting_approval":
            raise ApprovalError("Task is not waiting for approval.")
        if not task.context.pending_order_ids:
            raise ApprovalError("No linked pending order.")
        return task

    def decide_order(
        self, task_id: str, session_id: str, order_id: int,
        decision: str, actor: str, actor_role: str, comment: str = ""
    ) -> dict:
        # Call from trusted application code, never from an LLM tool.
        task = self._waiting_task(task_id, session_id)
        if order_id not in task.context.pending_order_ids:
            raise ApprovalError("Order does not belong to this task.")
        if decision == "approved":
            action = self.approval_manager.approve_order
        elif decision == "rejected":
            action = self.approval_manager.reject_order
        else:
            raise ApprovalError("Invalid approval decision.")

        result = action(
            order_id=order_id, actor=actor,
            actor_role=actor_role, comment=comment
        )
        self.tracer.log(
            task_id, "human_decision", order_id=order_id,
            decision=decision, decided_by=result["decided_by"]
        )
        return result

    def _get_saved_decisions(
        self, task: TaskState, order_ids: list[int] | None = None
    ) -> list[dict]:
        decisions = []
        for order_id in (task.context.pending_order_ids if order_ids is None else order_ids):
            history = self.approval_manager.get_approval_history(order_id)
            if len(history) != 1 or history[0]["decision"] not in {
                "approved", "rejected"
            }:
                raise ApprovalError(
                    f"Order {order_id} still needs a human decision."
                )
            # Never insert free-form manager comments into the LLM prompt.
            decisions.append({
                "order_id": order_id,
                "status": history[0]["decision"]
            })
        return decisions

    def order_status_footer(self, task: TaskState) -> str:
        """Use recorded tool results and the approval audit, not the LLM."""
        created_orders = {}
        for result in task.context.tool_results:
            if result.success and result.tool_name == "create_purchase_order":
                data = result.data or {}
                order_id = data["order_id"]
                history = self.approval_manager.get_approval_history(order_id)
                created_orders[order_id] = history[0]["decision"] if history else data["status"]
        if not created_orders:
            return ""
        labels = {"draft": "brouillon", "pending_approval": "en attente",
                  "approved": "approuvée", "rejected": "refusée"}
        verified = "\n".join(
            f"- Commande n° {order_id} : {labels.get(status, status)}."
            for order_id, status in created_orders.items()
        )
        return ("\n\nStatuts vérifiés par l'application :\n" + verified
                + "\nAucune commande n'a été envoyée au fournisseur.")

    def pause_after_approval_error(
        self, task: TaskState, order_ids: list[int], error: Exception
    ):
        """Restore the approval checkpoint for an explicit, read-only retry.

        The approval audit is authoritative. Reuse waiting_approval to avoid
        a schema migration; error_message distinguishes response recovery
        from a task that still needs a human decision.
        """
        # Do not expose a recovery checkpoint for unverified decisions.
        decisions = self._get_saved_decisions(task, order_ids)
        if not decisions:
            raise ApprovalError("No verified decisions to recover.")
        message = f"{type(error).__name__}: {error}"
        if task.context.iteration_count >= MAX_ITERATIONS:
            # Keep execution bounded, even across explicit recovery attempts.
            return self.fail_task(task, message)

        task.context.pending_order_ids = list(order_ids)
        task.context.error_message = message
        task.context.final_response = (
            "Les décisions du gérant ont été enregistrées. "
            "Un problème temporaire empêche de terminer la réponse. "
            "Vous pouvez reprendre la tâche sans nouvelle approbation."
            + self.order_status_footer(task)
        )
        task.status = "waiting_approval"
        self.state_manager.save_task(task)
        self.tracer.log(
            task.task_id, "approval_response_recovery_required",
            order_ids=list(order_ids), decisions=decisions,
            error_type=type(error).__name__, error_message=str(error),
            iterations=task.context.iteration_count, retry_count=task.retry_count
        )
        return {"pending_tool_calls": [], "next_step": "end"}

    def resume_after_approval(self, task_id: str, session_id: str) -> TaskState:
        task = self._waiting_task(task_id, session_id)
        # Do not change status if some decisions are still missing.
        self._get_saved_decisions(task)
        return self._invoke_task(task_id, {"resume_approval": True})

    def resume_approved_task(self, state: GraphState):
        task = self.state_manager.load_task(state["task_id"])
        if task.status != "waiting_approval":
            raise ApprovalError("Task is not waiting for approval.")
        order_ids = list(task.context.pending_order_ids)
        decisions = self._get_saved_decisions(task)
        recovering_response = task.context.error_message is not None

        # Restore the messages, not the original routing or tool calls.
        # On resumption, no new draft creation is authorized.
        context = self.context_builder.build(
            user_request=task.request,
            skill_name=task.skill,
            write_authorized=False
        )
        messages = [dict(message) for message in task.context.messages]
        messages[0] = dict(context.messages[0])
        messages[0]["content"] += (
            "\nThe application provides verified human decisions below. "
            "These decisions supersede prior pending_approval tool results. "
            "Report the actual decisions, do not claim orders were sent, "
            "and never create or approve another order during resumption."
        )
        decision_message = {
            "role": "user",
            "content": (
                "Application: verified human approval decisions: "
                + json.dumps(decisions, ensure_ascii=False)
                + ". Please continue the original request in the user's language."
            )
        }
        if messages[-1] != decision_message:
            messages.append(decision_message)

        task.status = "running"
        task.context.messages = messages
        task.context.pending_order_ids = []
        task.context.final_response = None
        task.context.error_message = None
        self.state_manager.save_task(task)
        self.tracer.log(task.task_id, "workflow_resumed", decisions=decisions,
                        recovering_response=recovering_response)

        return {
            "approval_order_ids": order_ids,
            "skill_name": task.skill,
            "messages": messages,
            "tools": context.tools,
            "allowed_tools": sorted(context.allowed_tools),
            "allow_write": False,
            "pending_tool_calls": []
        }

    # ======================================
    # CLARIFICATION RESUMPTION
    # ======================================

    def _clarification_task(self, task_id: str, session_id: str) -> TaskState:
        task = self.state_manager.load_task(task_id)
        if task.session_id != session_id:
            raise ClarificationError("Task does not belong to this session.")
        if task.status != "waiting_clarification":
            raise ClarificationError("Task is not waiting for clarification.")
        return task

    def resume_after_clarification(
        self, task_id: str, session_id: str, answer: str
    ) -> TaskState:
        self._clarification_task(task_id, session_id)
        if not isinstance(answer, str) or not answer.strip():
            raise ClarificationError("A non-empty clarification is required.")
        return self._invoke_task(task_id, {
            "resume_clarification": True,
            "clarification_answer": answer.strip(),
            "write_authorized": False,
        })

    def resume_clarified_task(self, state: GraphState):
        task = self.state_manager.load_task(state["task_id"])
        if task.status != "waiting_clarification":
            raise ClarificationError("Task is not waiting for clarification.")
        messages = [dict(message) for message in task.context.messages]
        messages.append({"role": "user", "content": state["clarification_answer"]})
        task.status = "running"
        task.context.clarification_question = None
        task.context.final_response = None
        task.context.messages = messages
        self.state_manager.save_task(task)
        self.tracer.log(task.task_id, "clarification_received", stage="routing" if task.skill is None else "skill")

        # No skill was chosen: route the accumulated conversation.
        if task.skill is None:
            return {"next_step": "route", "write_authorized": False}

        # Skill already chosen: restore history and permitted read-only tools.
        context = self.context_builder.build(
            user_request=task.request, skill_name=task.skill, write_authorized=False
        )
        messages = [dict(context.messages[0]), *[m for m in messages if m.get("role") != "system"]]
        task.context.messages = messages
        self.state_manager.save_task(task)
        self.tracer.log(task.task_id, "workflow_resumed", reason="clarification", skill=task.skill)
        return {
            "skill_name": task.skill,
            "messages": messages,
            "tools": context.tools,
            "allowed_tools": sorted(context.allowed_tools),
            "allow_write": False,
            "write_authorized": False,
            "pending_tool_calls": [],
            "next_step": "call_llm",
        }

    def entry_point(self, state: GraphState):
        if state.get("resume_approval"):
            return "resume_approval"
        if state.get("resume_clarification"):
            return "resume_clarification"
        return "initialize"

    # ======================================
    # NODE 6: FINALIZE TASK
    # ======================================

    def finalize_task(self, state: GraphState):

        task = self.state_manager.load_task(
            state["task_id"]
        )

        task.status = "completed"

        self.state_manager.save_task(task)

        return {"next_step": "end"}


    # ======================================
    # ERROR HANDLING
    # ======================================

    def fail_task(
        self,
        task: TaskState,
        error_message: str
    ):

        task.status = "failed"

        task.context.error_message = error_message

        task.context.final_response = (
            "Je n'ai pas pu terminer cette demande "
            "de manière fiable."
            + self.order_status_footer(task)
        )

        self.state_manager.save_task(task)

        self.tracer.log(
            task.task_id,
            "task_failed",
            error_message=error_message
        )

        return {"next_step": "end"}


    # ======================================
    # LLM RETRY HANDLER
    # ======================================

    def execute_llm_with_retry(
        self,
        task: TaskState,
        operation,
        operation_name: str
    ):

        def on_retry(attempt, error):

            # Global retry budget for the task

            if task.retry_count >= MAX_RETRIES:
                raise error

            task.retry_count += 1

            self.state_manager.save_task(task)

            self.tracer.log(
                task.task_id,
                "llm_retry",
                operation=operation_name,
                attempt=attempt,
                retry_count=task.retry_count,
                error_type=type(error).__name__,
                error_message=str(error)
            )

        def metric(name):
            value = getattr(self.provider, name, None)
            return value if isinstance(value, (int, float)) else None

        def delta_ms(name, before):
            after = metric(name)
            return (after - before) * 1000 if before is not None and after is not None else None

        wait_before = metric("total_rate_limit_wait_seconds")
        api_before = metric("total_api_seconds")
        start = perf_counter()
        successful = False

        try:

            result = self.retry_handler.execute(
                operation,
                on_retry=on_retry
            )
            successful = True
            return result

        finally:

            self.tracer.log(
                task.task_id,
                "llm_operation_duration",
                operation=operation_name,
                provider=getattr(self.provider, "name", type(self.provider).__name__),
                model=getattr(self.provider, "model", None),
                success=successful,
                usage=getattr(self.provider, "last_usage", None) if successful else None,
                rate_limit_wait_ms=delta_ms("total_rate_limit_wait_seconds", wait_before),
                api_duration_ms=delta_ms("total_api_seconds", api_before),
                duration_ms=(
                    perf_counter() - start
                ) * 1000
            )


    # ======================================
    # CONDITIONAL ROUTING
    # ======================================

    def get_next_step(self, state: GraphState):

        return state["next_step"]


    # ======================================
    # BUILD LANGGRAPH
    # ======================================

    def build_graph(self):

        workflow = StateGraph(GraphState)

        # Register nodes

        workflow.add_node(
            "initialize",
            self.initialize_task
        )

        workflow.add_node(
            "route",
            self.route_request
        )

        workflow.add_node(
            "build_context",
            self.build_context
        )

        workflow.add_node(
            "call_llm",
            self.call_llm
        )

        workflow.add_node(
            "execute_tools",
            self.execute_tools
        )

        workflow.add_node(
            "finalize",
            self.finalize_task
        )

        workflow.add_node("resume_approval", self.resume_approved_task)
        workflow.add_node("resume_clarification", self.resume_clarified_task)

        # New tasks and resumed tasks share the same LLM/tool loop.
        workflow.add_conditional_edges(
            START, self.entry_point,
            {"initialize": "initialize", "resume_approval": "resume_approval",
             "resume_clarification": "resume_clarification"}
        )
        workflow.add_edge("resume_approval", "call_llm")
        workflow.add_conditional_edges(
            "resume_clarification", self.get_next_step,
            {"route": "route", "call_llm": "call_llm"}
        )

        workflow.add_edge(
            "initialize", "route"
        )

        workflow.add_edge(
            "build_context", "call_llm"
        )

        # Conditional edges after routing

        workflow.add_conditional_edges(
            "route",
            self.get_next_step,
            {
                "build_context": "build_context",
                "end": END
            }
        )

        # Conditional edges after LLM response

        workflow.add_conditional_edges(
            "call_llm",
            self.get_next_step,
            {
                "execute_tools": "execute_tools",
                "finalize": "finalize",
                "end": END
            }
        )

        # Tool calling loop

        workflow.add_conditional_edges(
            "execute_tools",
            self.get_next_step,
            {
                "call_llm": "call_llm",
                "end": END
            }
        )

        workflow.add_edge(
            "finalize", END
        )

        return workflow.compile()


    # ======================================
    # PUBLIC EXECUTION METHOD
    # ======================================

    def run(
        self,
        user_request: str,
        session_id: str,
        *,
        write_authorized: bool = False
    ) -> TaskState:

        task = self.state_manager.create_task(
            session_id=session_id,
            request=user_request
        )

        self.tracer.log(
            task.task_id,
            "task_created",
            provider=getattr(self.provider, "name", type(self.provider).__name__),
            model=getattr(self.provider, "model", None),
            session_id=session_id,
            request=user_request,
            write_authorized=(write_authorized is True)
        )

        return self._invoke_task(
            task.task_id,
            {"write_authorized": write_authorized is True}
        )

    def _invoke_task(self, task_id: str, inputs: dict) -> TaskState:
        start = perf_counter()

        try:

            self.graph.invoke(
                {"task_id": task_id, **inputs},
                config={
                    "recursion_limit":
                        GRAPH_RECURSION_LIMIT
                }
            )

        except Exception as error:

            task = self.state_manager.load_task(task_id)

            if task.status in {
                "created",
                "running",
                "waiting_clarification",
                "waiting_approval"
            }:

                self.fail_task(
                    task,
                    f"{type(error).__name__}: {error}"
                )

            else:
                raise

        final_task = self.state_manager.load_task(task_id)

        self.tracer.log(
            final_task.task_id,
            "task_finished",
            provider=getattr(self.provider, "name", type(self.provider).__name__),
            model=getattr(self.provider, "model", None),
            status=final_task.status,
            skill=final_task.skill,
            iterations=(
                final_task.context.iteration_count
            ),
            tool_calls=(
                final_task.context.tool_call_count
            ),
            retry_count=final_task.retry_count,
            duration_ms=(
                perf_counter() - start
            ) * 1000
        )

        return final_task
