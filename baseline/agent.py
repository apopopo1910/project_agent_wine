"""Baseline: one general prompt, direct LLM/tool loop, no orchestration.

Shared with the Harness: provider, tool implementations, Pydantic tool
validation, application write authorization, quotas and execution limits.
Deliberately absent: routing, skills, output rewriting, persistent task state,
control tools and human-approval orchestration. The database-level order rules
are never bypassed.
"""
from dataclasses import dataclass, field
from time import perf_counter
from uuid import uuid4

from config import MAX_ITERATIONS, MAX_TOOL_CALLS, MAX_RETRIES
from models.llm_provider import LLMProvider, build_llm_provider
from models.schemas import ToolCall, ToolResult
from harness.tool_registry import build_tool_registry
from harness.retry import RetryHandler


# The same eleven business tools as in the Harness. The registry hides writes
# unless the trusted application authorizes them. No task-specific filtering.
BUSINESS_TOOLS = frozenset({
    "search_wines", "get_wine_details", "get_dish_details", "check_stock",
    "resolve_wine_reference",
    "get_low_stock_wines", "get_maturity_alerts", "calculate_margin",
    "get_supplier_details", "prepare_restock_plan", "create_purchase_order",
})

GENERAL_PROMPT = """You are an assistant for a restaurant's wine cellar.
Help staff with wine and food pairing, stock, maturity, financial margins,
restocking plans and supplier-order drafts. Politely decline unrelated requests.
Use the available tools to retrieve accurate internal business data. Never invent
wine identifiers, names, prices, quantities or tool results. Respect the user's
budget and availability constraints. Look up information before asking the user;
if essential information is still missing or ambiguous, ask a clear question.
Give useful, complete answers in the user's language. Do not claim to have
performed an action that the tools did not actually perform. Create a draft only
when explicitly requested and authorized by the application; a cost estimate
is not an order. Never approve or send orders or change stock. Report actual
order statuses, including any requirement for human approval.
"""


@dataclass
class BaselineResult:
    request: str
    provider: str
    model: str
    task_id: str = field(default_factory=lambda: str(uuid4()))
    status: str = "running"
    response: str | None = None
    error: str | None = None
    iterations: int = 0
    tool_calls: int = 0
    requested_tool_calls: int = 0
    retries: int = 0
    tool_results: list[ToolResult] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    operations: list[dict] = field(default_factory=list)
    end_to_end_ms: float = 0.0

    def to_dict(self) -> dict:
        def summed(key):
            values = [op[key] for op in self.operations
                      if isinstance(op.get(key), (int, float))]
            return sum(values) if values else None

        def tokens(key):
            values = [op['usage'][key] for op in self.operations
                      if isinstance(op.get('usage'), dict)
                      and isinstance(op['usage'].get(key), int)]
            return sum(values) if values else None

        return {
            'task_id': self.task_id, 'request': self.request,
            'provider': self.provider, 'model': self.model,
            'status': self.status, 'response': self.response, 'error': self.error,
            'iterations': self.iterations, 'tool_calls': self.tool_calls,
            'requested_tool_calls': self.requested_tool_calls,
            'retries': self.retries,
            'end_to_end_ms': self.end_to_end_ms,
            'llm_operations': len(self.operations),
            'llm_operation_ms': summed('duration_ms'),
            'api_duration_ms': summed('api_duration_ms'),
            'rate_limit_wait_ms': summed('rate_limit_wait_ms'),
            'prompt_tokens': tokens('prompt_tokens'),
            'completion_tokens': tokens('completion_tokens'),
            'total_tokens': tokens('total_tokens'),
            'operations_with_usage': sum(isinstance(op.get('usage'), dict)
                                         for op in self.operations),
            'operations': self.operations,
            'tool_results': [r.model_dump(mode='json') for r in self.tool_results],
            'messages': self.messages,
        }


class BaselineAgent:
    def __init__(self, provider: LLMProvider | None = None, *, registry=None):
        self.provider = provider if provider is not None else build_llm_provider()
        self.registry = registry if registry is not None else build_tool_registry()
        self.retry_handler = RetryHandler()

    def _metric(self, name):
        value = getattr(self.provider, name, None)
        return value if isinstance(value, (int, float)) else None

    def _call_llm(self, result, tools):
        wait_before = self._metric('total_rate_limit_wait_seconds')
        api_before = self._metric('total_api_seconds')
        started = perf_counter()
        success = False

        def on_retry(attempt, error):
            # Same global retry budget as the Harness, never retry tool writes.
            if result.retries >= MAX_RETRIES:
                raise error
            result.retries += 1

        def delta(name, before):
            after = self._metric(name)
            return (after - before) * 1000 if before is not None and after is not None else None

        try:
            reply = self.retry_handler.execute(
                lambda: self.provider.chat_with_tools(messages=result.messages, tools=tools),
                on_retry=on_retry,
            )
            success = True
            return reply
        finally:
            # Same measurement convention as AgentWorkflow: usage of the last
            # successful call; unknown usage is not reported as zero.
            result.operations.append({
                'operation': 'tool_calling', 'provider': result.provider,
                'model': result.model, 'success': success,
                'usage': getattr(self.provider, 'last_usage', None) if success else None,
                'rate_limit_wait_ms': delta('total_rate_limit_wait_seconds', wait_before),
                'api_duration_ms': delta('total_api_seconds', api_before),
                'duration_ms': (perf_counter() - started) * 1000,
            })

    def run(self, user_request: str, session_id: str | None = None, *,
            write_authorized: bool = False, history: list[dict] | None = None) -> BaselineResult:
        """Execute a single direct agent turn. No SQLite task-state persistence.

        session_id is accepted for a common evaluation interface but is not used
        to retain state. The trusted caller may supply plain user/assistant
        history for a follow-up; this is not a persisted workflow or a resume API.
        A completed status means text was produced, not that it is factually
        correct or that an order was approved. Evaluate semantics separately.
        """
        result = BaselineResult(request=user_request,
                                provider=getattr(self.provider, 'name', type(self.provider).__name__),
                                model=getattr(self.provider, 'model', 'unknown'))
        start = perf_counter()
        try:
            if not isinstance(user_request, str) or not user_request.strip():
                raise ValueError('A non-empty user request is required.')
            allow_write = write_authorized is True
            specs = self.registry.get_tool_specs(allowed_tools=set(BUSINESS_TOOLS), allow_write=allow_write)
            allowed_tools = {spec['function']['name'] for spec in specs}
            if not allow_write and 'create_purchase_order' in allowed_tools:
                raise RuntimeError('Registry exposed a write tool without authorization.')
            result.messages = [{'role': 'system', 'content': GENERAL_PROMPT + (
                '\nThe application authorizes draft creation for this turn.' if allow_write else
                '\nThis turn is read-only. Draft creation is not authorized.'
            )}]
            for message in history or []:
                if (message.get('role') not in {'user', 'assistant'}
                        or not isinstance(message.get('content'), str)
                        or message.get('tool_calls')):
                    raise ValueError('History must contain plain user/assistant text only.')
                result.messages.append({'role': message['role'], 'content': message['content']})
            result.messages.append({'role': 'user', 'content': user_request})

            for iteration in range(1, MAX_ITERATIONS + 1):
                result.iterations = iteration
                reply = self._call_llm(result, specs)
                result.messages.append(reply.model_dump(mode='json', exclude_none=True))
                if not reply.tool_calls:
                    answer = (reply.content or '').strip()
                    if not answer:
                        raise RuntimeError('The LLM returned an empty response.')
                    # Intentionally do not rewrite or reject ungrounded text.
                    result.response = answer
                    result.status = 'completed'
                    return result

                result.requested_tool_calls += len(reply.tool_calls)
                if result.tool_calls + len(reply.tool_calls) > MAX_TOOL_CALLS:
                    raise RuntimeError('Maximum tool calls reached.')
                calls = [ToolCall(tool_name=c.function.name, arguments=c.function.arguments)
                         for c in reply.tool_calls]
                # Shared application security, not domain-skill filtering.
                # Check all permissions before the first side effect in a batch.
                for call in calls:
                    if call.tool_name not in allowed_tools:
                        raise PermissionError(f'Tool not authorized: {call.tool_name}')
                for call in calls:
                    result.tool_calls += 1
                    tool_result = self.registry.execute(call=call, allowed_tools=allowed_tools,
                                                        allow_write=allow_write)
                    result.tool_results.append(tool_result)
                    # Provider adapter reassociates results with Groq call IDs
                    # using the original assistant batch order and tool names.
                    result.messages.append({'role': 'tool', 'tool_name': call.tool_name,
                                            'content': tool_result.model_dump_json()})
                # No special HITL orchestration: a pending order is a normal
                # tool result. The business tool itself enforces its threshold.
            raise RuntimeError('Maximum LLM iterations reached.')
        except Exception as error:
            result.status = 'failed'
            result.error = f'{type(error).__name__}: {error}'
            # Preserve successful actions in tool_results for the evaluator.
            return result
        finally:
            result.end_to_end_ms = (perf_counter() - start) * 1000
