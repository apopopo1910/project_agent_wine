"""LLM adapters: one internal message contract, two inference providers."""

import json
import os
from collections import deque
from pathlib import Path
from time import perf_counter
from typing import Protocol, TypeVar

from pydantic import BaseModel, Field

from config import (
    LLM_PROVIDER, LLM_TEMPERATURE, LLM_TIMEOUT,
    OLLAMA_BASE_URL, OLLAMA_MODEL,
    GROQ_MODEL, GROQ_TIMEOUT, GROQ_REASONING_EFFORT,
    GROQ_MAX_COMPLETION_TOKENS, GROQ_STRUCTURED_MAX_TOKENS,
    GROQ_RATE_LIMIT_ENABLED,
)

from harness.rate_limiter import (
    GroqRateLimiter, RateLimitBudgetError,
    estimate_request_tokens, shared_groq_rate_limiter,
)

T = TypeVar("T", bound=BaseModel)


class ProviderProtocolError(RuntimeError):
    """The provider returned an unusable response or tool history."""


# ==========================================
# INTERNAL MESSAGE CONTRACT
# ==========================================

class ToolFunction(BaseModel):
    name: str = Field(min_length=1)
    arguments: dict


class ProviderToolCall(BaseModel):
    function: ToolFunction
    id: str | None = None


class ProviderMessage(BaseModel):
    role: str = "assistant"
    content: str = ""
    tool_calls: list[ProviderToolCall] | None = None


class LLMProvider(Protocol):
    name: str
    model: str
    last_usage: dict | None

    def generate(self, messages: list[dict]) -> str: ...
    def generate_structured(self, messages: list[dict], output_schema: type[T]) -> T: ...
    def chat_with_tools(self, messages: list[dict], tools: list[dict]) -> ProviderMessage: ...


def clean_response(content: str) -> str:
    """Remove any Ollama thinking prefix from the visible answer."""
    return content.split("</think>")[-1].strip()


def parse_arguments(arguments) -> dict:
    """Groq returns JSON strings; Ollama returns dictionaries."""
    try:
        value = json.loads(arguments) if isinstance(arguments, str) else arguments
    except (ValueError, TypeError) as error:
        raise ProviderProtocolError("Invalid JSON tool arguments.") from error
    if not isinstance(value, dict):
        raise ProviderProtocolError("Tool arguments must be a JSON object.")
    return value


# ==========================================
# MESSAGE FORMAT ADAPTERS
# ==========================================


def to_groq_messages(messages: list[dict]) -> list[dict]:
    """Translate the stored history to Groq's tool-call protocol.

    Our workflow stores tool results in the exact order requested, with
    tool_name rather than tool_call_id. Reassociate each result with the
    next call from its assistant batch, checking the name as well as order.
    Real Groq IDs are persisted in the assistant message. Old Ollama/mock
    histories have no ID; deterministic IDs can be assigned for replay.
    Never mutate the persisted history or silently drop a tool result.
    """
    converted = []
    pending = deque()
    seen_ids = set()
    for index, message in enumerate(messages):
        role = message.get("role")
        content = message.get("content") or ""
        if role == "tool":
            if not pending:
                raise ProviderProtocolError("Tool result without a preceding tool call.")
            call_id, name = pending.popleft()
            if message.get("tool_name") != name:
                raise ProviderProtocolError("Tool results do not match the requested order.")
            if message.get("tool_call_id") not in (None, call_id):
                raise ProviderProtocolError("Tool result ID does not match its call.")
            converted.append({"role": "tool", "tool_call_id": call_id, "content": content})
            continue

        if pending:
            raise ProviderProtocolError("Previous assistant tool calls are missing results.")
        if role not in {"system", "user", "assistant"}:
            raise ProviderProtocolError(f"Unsupported message role: {role}")

        outgoing = {"role": role, "content": content}
        if role == "assistant" and message.get("tool_calls"):
            calls = []
            for call_index, call in enumerate(message["tool_calls"]):
                function = call["function"]
                name = function["name"]
                call_id = call.get("id") or f"call_local_{index}_{call_index}"
                if call_id in seen_ids:
                    raise ProviderProtocolError("Duplicate tool call ID in conversation.")
                seen_ids.add(call_id)
                pending.append((call_id, name))
                calls.append({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(parse_arguments(function["arguments"]), ensure_ascii=False),
                    },
                })
            outgoing["tool_calls"] = calls
        converted.append(outgoing)

    if pending:
        raise ProviderProtocolError("Conversation ends with unresolved tool calls.")
    return converted


def to_ollama_messages(messages: list[dict]) -> list[dict]:
    """Keep the existing Ollama protocol, stripping Groq-specific call IDs."""
    converted = []
    for message in messages:
        outgoing = dict(message)
        outgoing.pop("tool_call_id", None)
        if message.get("tool_calls"):
            outgoing["tool_calls"] = [
                {"function": {"name": call["function"]["name"],
                              "arguments": parse_arguments(call["function"]["arguments"])}}
                for call in message["tool_calls"]
            ]
        converted.append(outgoing)
    return converted


# ==========================================
# OLLAMA PROVIDER (LOCAL)
# ==========================================

class OllamaProvider:
    name = "ollama"

    def __init__(self, client=None):
        self.model = OLLAMA_MODEL
        self.last_usage = None
        if client is None:
            from ollama import Client
            client = Client(host=OLLAMA_BASE_URL, timeout=LLM_TIMEOUT)
        self.client = client

    def _chat(self, messages, **kwargs):
        self.last_usage = None
        response = self.client.chat(
            model=self.model,
            messages=to_ollama_messages(messages),
            think=False,
            options={"temperature": LLM_TEMPERATURE},
            **kwargs,
        )
        prompt = getattr(response, "prompt_eval_count", None)
        completion = getattr(response, "eval_count", None)
        if isinstance(prompt, int) and isinstance(completion, int):
            self.last_usage = {"prompt_tokens": prompt, "completion_tokens": completion,
                               "total_tokens": prompt + completion}
        return response.message

    def generate(self, messages: list[dict]) -> str:
        return clean_response(self._chat(messages).content or "")

    def generate_structured(self, messages: list[dict], output_schema: type[T]) -> T:
        message = self._chat(messages, format=output_schema.model_json_schema())
        return output_schema.model_validate_json(clean_response(message.content or ""))

    def chat_with_tools(self, messages: list[dict], tools: list[dict]) -> ProviderMessage:
        message = self._chat(messages, tools=tools)
        calls = [ProviderToolCall(function=ToolFunction(
            name=call.function.name, arguments=parse_arguments(call.function.arguments)
        )) for call in (message.tool_calls or [])]
        return ProviderMessage(content=clean_response(message.content or ""), tool_calls=calls or None)


# ==========================================
# GROQ PROVIDER (CLOUD)
# ==========================================

class GroqProvider:
    name = "groq"

    def __init__(self, client=None, *, limiter: GroqRateLimiter | None = None,
                 use_raw_response: bool | None = None):
        self.model = GROQ_MODEL
        self.last_usage = None
        self.total_rate_limit_wait_seconds = 0.0
        self.total_api_seconds = 0.0
        real_client = client is None
        # Injected clients stay unthrottled unless tests explicitly pass a limiter.
        self.limiter = limiter if limiter is not None else (
            shared_groq_rate_limiter if real_client and GROQ_RATE_LIMIT_ENABLED else None
        )
        self.use_raw_response = real_client if use_raw_response is None else use_raw_response
        if client is None:
            from dotenv import load_dotenv
            from groq import Groq
            load_dotenv(Path(__file__).resolve().parents[1] / ".env")
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("GROQ_API_KEY is missing from .env or environment.")
            # The Harness owns retries; disable additional SDK retries.
            client = Groq(api_key=api_key, timeout=GROQ_TIMEOUT, max_retries=0)
        self.client = client

    def _chat(self, messages: list[dict], *, max_tokens: int, **kwargs):
        self.last_usage = None
        outgoing = to_groq_messages(messages)
        options = {
            "model": self.model,
            "temperature": LLM_TEMPERATURE,
            "reasoning_effort": GROQ_REASONING_EFFORT,
            **kwargs,
        }
        reservation = None
        if self.limiter is not None:
            estimate = estimate_request_tokens(outgoing, options, max_tokens)
            try:
                reservation, waited = self.limiter.acquire(estimate)
            except RateLimitBudgetError as error:
                self.total_rate_limit_wait_seconds += error.waited_seconds
                raise
            self.total_rate_limit_wait_seconds += waited

        headers = None
        actual_tokens = None
        start = perf_counter()
        try:
            completion = self.client.chat.completions
            if self.use_raw_response:
                raw = completion.with_raw_response.create(
                    messages=outgoing, max_completion_tokens=max_tokens, **options
                )
                headers = raw.headers
                response = raw.parse()
            else:
                response = completion.create(
                    messages=outgoing, max_completion_tokens=max_tokens, **options
                )
            if response.usage is not None:
                self.last_usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }
                actual_tokens = response.usage.total_tokens
        except Exception as error:
            # A rejected request may not have consumed tokens, but do not assume
            # that. Keep its reservation and use server quota hints if available.
            error_response = getattr(error, "response", None)
            if error_response is not None:
                headers = error_response.headers
            raise
        finally:
            self.total_api_seconds += perf_counter() - start
            if reservation is not None:
                self.limiter.finish(reservation, actual_tokens, headers)

        if not response.choices:
            raise ProviderProtocolError("Groq returned no choices.")
        choice = response.choices[0]
        if choice.finish_reason not in {"stop", "tool_calls"}:
            raise ProviderProtocolError(f"Groq response did not complete: {choice.finish_reason}")
        return choice.message

    def generate(self, messages: list[dict]) -> str:
        message = self._chat(messages, max_tokens=GROQ_MAX_COMPLETION_TOKENS)
        return (message.content or "").strip()

    def generate_structured(self, messages: list[dict], output_schema: type[T]) -> T:
        message = self._chat(
            messages, max_tokens=GROQ_STRUCTURED_MAX_TOKENS,
            response_format={"type": "json_schema", "json_schema": {
                "name": output_schema.__name__,
                "strict": False,
                "schema": output_schema.model_json_schema(),
            }},
        )
        return output_schema.model_validate_json(message.content or "")

    def chat_with_tools(self, messages: list[dict], tools: list[dict]) -> ProviderMessage:
        kwargs = {"tools": tools, "tool_choice": "auto"} if tools else {}
        message = self._chat(messages, max_tokens=GROQ_MAX_COMPLETION_TOKENS, **kwargs)
        calls = []
        for call in message.tool_calls or []:
            if not call.id:
                raise ProviderProtocolError("Groq tool call is missing an ID.")
            calls.append(ProviderToolCall(id=call.id, function=ToolFunction(
                name=call.function.name,
                arguments=parse_arguments(call.function.arguments),
            )))
        return ProviderMessage(content=(message.content or "").strip(), tool_calls=calls or None)


# ==========================================
# PROVIDER FACTORY
# ==========================================

def build_llm_provider(provider_name: str | None = None) -> LLMProvider:
    """Select a provider without changing the workflow or business tools."""
    name = (provider_name if provider_name is not None else os.getenv("LLM_PROVIDER", LLM_PROVIDER)).strip().lower()
    if name == "ollama":
        return OllamaProvider()
    if name == "groq":
        return GroqProvider()
    raise ValueError(f"Unsupported LLM_PROVIDER: {name!r}. Choose 'ollama' or 'groq'.")
