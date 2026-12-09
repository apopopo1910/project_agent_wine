"""Offline provider/retry tests: no API key, Ollama or SQLite needed.
Run from the project root: python -m tests.test_provider_adapter
"""
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from pydantic import BaseModel, ValidationError

from models.llm_provider import (
    GroqProvider, OllamaProvider, ProviderProtocolError,
    build_llm_provider, to_groq_messages, to_ollama_messages,
)
from harness.retry import RetryHandler


class Routing(BaseModel):
    skill: str


def groq_response(content=None, calls=(), reason="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            finish_reason=reason,
            message=SimpleNamespace(content=content, tool_calls=list(calls)),
        )],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def tool_call(call_id, name, args):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=args))


def expect_error(error_type, operation):
    try:
        operation()
    except error_type:
        return
    raise AssertionError(f"Expected {error_type.__name__}")


def test_text_and_structured():
    client = Mock()
    client.chat.completions.create.side_effect = [
        groq_response(" Bonjour. "),
        groq_response('{"skill":"inventory_management"}'),
        groq_response('{"wrong_field":"x"}'),
    ]
    provider = GroqProvider(client=client)
    messages = [{"role": "user", "content": "Test"}]
    assert provider.generate(messages) == "Bonjour."
    result = provider.generate_structured(messages, Routing)
    assert result.skill == "inventory_management"
    assert client.chat.completions.create.call_args.kwargs["response_format"]["json_schema"]["schema"] == Routing.model_json_schema()
    assert provider.last_usage["total_tokens"] == 15
    expect_error(ValidationError, lambda: provider.generate_structured(messages, Routing))


def test_groq_tool_roundtrip():
    client = Mock()
    client.chat.completions.create.side_effect = [
        groq_response(calls=[tool_call("call_A", "check_stock", '{"wine_id":1}'),
                             tool_call("call_B", "check_stock", '{"wine_id":2}')], reason="tool_calls"),
        groq_response("Voici les stocks."),
    ]
    provider = GroqProvider(client=client)
    messages = [{"role": "user", "content": "Compare les stocks."}]
    tools = [{"type": "function", "function": {"name": "check_stock", "parameters": {"type": "object"}}}]
    assistant = provider.chat_with_tools(messages, tools)
    assert assistant.tool_calls[0].function.arguments == {"wine_id": 1}
    # Match the existing workflow's persistent message format.
    messages.append(assistant.model_dump(mode="json", exclude_none=True))
    messages.extend([
        {"role": "tool", "tool_name": "check_stock", "content": '{"stock":9}'},
        {"role": "tool", "tool_name": "check_stock", "content": '{"stock":12}'},
        {"role": "user", "content": "Application: continue."},
    ])
    original = deepcopy(messages)
    final = provider.chat_with_tools(messages, tools)
    assert final.content == "Voici les stocks."
    sent = client.chat.completions.create.call_args.kwargs["messages"]
    assert sent[2]["tool_call_id"] == "call_A"
    assert sent[3]["tool_call_id"] == "call_B"
    assert json.loads(sent[1]["tool_calls"][1]["function"]["arguments"]) == {"wine_id": 2}
    assert messages == original


def test_legacy_history():
    history = [
        {"role": "user", "content": "Stock du vin 1"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "check_stock", "arguments": {"wine_id": 1}}}
        ]},
        {"role": "tool", "tool_name": "check_stock", "content": "9"},
    ]
    converted = to_groq_messages(history)
    assert converted[2]["tool_call_id"] == converted[1]["tool_calls"][0]["id"]
    assert converted == to_groq_messages(history)
    history[1]["tool_calls"][0]["id"] = "call_groq"
    assert "id" not in to_ollama_messages(history)[1]["tool_calls"][0]


def test_invalid_history():
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_A", "function": {"name": "check_stock", "arguments": {"wine_id": 1}}}
    ]}
    expect_error(ProviderProtocolError, lambda: to_groq_messages([call]))
    wrong_result = {"role": "tool", "tool_name": "calculate_margin", "content": "20"}
    expect_error(ProviderProtocolError, lambda: to_groq_messages([call, wrong_result]))
    expect_error(ProviderProtocolError, lambda: to_groq_messages([wrong_result]))
    wrong_id = {"role": "tool", "tool_name": "check_stock", "tool_call_id": "wrong", "content": "9"}
    expect_error(ProviderProtocolError, lambda: to_groq_messages([call, wrong_id]))


def test_invalid_groq_response():
    client = Mock()
    client.chat.completions.create.side_effect = [
        groq_response(calls=[tool_call("call_A", "check_stock", "[]")], reason="tool_calls"),
        groq_response("Truncated", reason="length"),
    ]
    provider = GroqProvider(client=client)
    messages = [{"role": "user", "content": "Test"}]
    expect_error(ProviderProtocolError, lambda: provider.chat_with_tools(messages, []))
    expect_error(ProviderProtocolError, lambda: provider.generate(messages))


def test_ollama_contract():
    client = Mock()
    client.chat.return_value = SimpleNamespace(
        message=SimpleNamespace(content="hidden</think> Bonjour", tool_calls=[
            SimpleNamespace(function=SimpleNamespace(name="check_stock", arguments={"wine_id": 1}))
        ]), prompt_eval_count=10, eval_count=5,
    )
    provider = OllamaProvider(client=client)
    result = provider.chat_with_tools([{"role": "user", "content": "Stock"}], [])
    assert result.content == "Bonjour"
    assert result.tool_calls[0].function.arguments == {"wine_id": 1}
    assert provider.last_usage["total_tokens"] == 15
    assert client.chat.call_args.kwargs["think"] is False


def test_factory():
    with patch("models.llm_provider.GroqProvider") as groq, patch("models.llm_provider.OllamaProvider") as ollama:
        assert build_llm_provider("groq") is groq.return_value
        assert build_llm_provider("ollama") is ollama.return_value
        with patch.dict("os.environ", {"LLM_PROVIDER": "ollama"}):
            assert build_llm_provider() is ollama.return_value
        expect_error(ValueError, lambda: build_llm_provider("unknown"))


def test_bounded_retries():
    operation = Mock(side_effect=[httpx.ReadTimeout("timeout"), "ok"])
    callback = Mock()
    with patch("harness.retry.time.sleep") as sleep:
        assert RetryHandler(max_retries=2, delay=2).execute(operation, callback) == "ok"
        assert operation.call_count == 2
        assert callback.call_count == 1
        sleep.assert_called_once_with(2)
    invalid = Mock(side_effect=ValueError("bad input"))
    expect_error(ValueError, lambda: RetryHandler().execute(invalid))
    assert invalid.call_count == 1


def test_cloud_retry_after():
    # Use actual Groq SDK error types when installed. Otherwise a compatible
    # stand-in tests the retry policy without requiring external dependencies.
    try:
        from groq import APIStatusError
    except ImportError:
        class APIStatusError(Exception):
            def __init__(self, message, *, response, body):
                super().__init__(message)
                self.response = response
                self.status_code = response.status_code
    request = httpx.Request("POST", "https://example.invalid")
    def error(code, retry_after=None):
        headers = {} if retry_after is None else {"retry-after": str(retry_after)}
        response = httpx.Response(code, headers=headers, request=request)
        return APIStatusError("test API error", response=response, body=None)
    with patch("harness.retry.GROQ_STATUS_ERRORS", (APIStatusError,)), patch("harness.retry.time.sleep") as sleep:
        op = Mock(side_effect=[error(429, 12), "ok"])
        assert RetryHandler(delay=2).execute(op) == "ok"
        sleep.assert_called_once_with(12.0)
        for status in (400, 401, 403):
            op = Mock(side_effect=error(status))
            expect_error(APIStatusError, lambda: RetryHandler().execute(op))
            assert op.call_count == 1
        op = Mock(side_effect=error(429, 120))
        expect_error(APIStatusError, lambda: RetryHandler(max_wait=65).execute(op))
        assert op.call_count == 1
        op = Mock(side_effect=[error(503), "ok"])
        assert RetryHandler(delay=0).execute(op) == "ok"


def main():
    tests = [test_text_and_structured, test_groq_tool_roundtrip, test_legacy_history,
             test_invalid_history, test_invalid_groq_response, test_ollama_contract,
             test_factory, test_bounded_retries, test_cloud_retry_after]
    for i, test in enumerate(tests, 1):
        print(f"\nTEST {i} - {test.__name__}")
        test()
        print("PASS")
    print(f"\nAll {len(tests)} provider adapter tests passed!")


if __name__ == "__main__":
    main()
