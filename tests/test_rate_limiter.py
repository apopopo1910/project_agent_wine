"""Offline quota tests: fake clock, no API requests and no real sleeps.

Run: python -m tests.test_rate_limiter
"""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

from harness.rate_limiter import (
    GroqRateLimiter, RateLimitBudgetError, estimate_request_tokens,
    parse_reset_seconds,
)
from harness.retry import RetryHandler, retry_after_seconds
from models.llm_provider import GroqProvider


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, duration):
        self.sleeps.append(duration)
        self.now += duration


def make_limiter(**kwargs):
    clock = FakeClock()
    limiter = GroqRateLimiter(clock=clock.monotonic, sleeper=clock.sleep, **kwargs)
    return clock, limiter


def expect_error(error_type, operation):
    try:
        operation()
    except error_type:
        return
    raise AssertionError(f"Expected {error_type.__name__}")


def test_first_request_and_actual_usage():
    clock, limiter = make_limiter(token_budget=100)
    first, waited = limiter.acquire(80)
    assert waited == 0
    limiter.finish(first, 20)
    second, waited = limiter.acquire(80)
    assert waited == 0
    limiter.finish(second, 80)
    assert clock.sleeps == []


def test_token_window():
    clock, limiter = make_limiter(token_budget=100)
    first, _ = limiter.acquire(75)
    limiter.finish(first, 75)
    second, waited = limiter.acquire(50)
    assert waited == 60.0
    assert clock.sleeps == [60.0]
    limiter.finish(second, 30)


def test_request_window():
    clock, limiter = make_limiter(token_budget=1000, request_budget=2)
    for _ in range(2):
        reservation, waited = limiter.acquire(1)
        assert waited == 0
        limiter.finish(reservation, 1)
    reservation, waited = limiter.acquire(1)
    assert waited == 60.0
    limiter.finish(reservation, 1)


def test_server_headers():
    clock, limiter = make_limiter(token_budget=1000)
    first, _ = limiter.acquire(10)
    limiter.finish(first, 10, {
        "x-ratelimit-remaining-tokens": "15",
        "x-ratelimit-reset-tokens": "10.68s",
        "x-ratelimit-remaining-requests": "1",  # daily, not RPM
    })
    second, waited = limiter.acquire(20)
    assert abs(waited - 10.68) < 1e-8
    limiter.finish(second, 10)
    assert parse_reset_seconds("1m2.5s") == 62.5
    assert parse_reset_seconds("250ms") == 0.25
    assert parse_reset_seconds("invalid") is None


def test_wait_is_bounded():
    clock, limiter = make_limiter(token_budget=100, max_wait=20)
    first, _ = limiter.acquire(100)
    limiter.finish(first, 100)
    expect_error(RateLimitBudgetError, lambda: limiter.acquire(1))
    assert clock.sleeps == []


def test_large_estimate_not_silently_truncated():
    clock, limiter = make_limiter(token_budget=100)
    first, waited = limiter.acquire(500)
    assert waited == 0 and first.tokens == 100
    limiter.finish(first, 90)
    second, waited = limiter.acquire(500)
    assert waited == 60
    limiter.finish(second, 500)


def test_failed_call_retains_reservation():
    clock, limiter = make_limiter(token_budget=100)
    first, _ = limiter.acquire(70)
    limiter.finish(first)  # unknown actual usage
    second, waited = limiter.acquire(40)
    assert waited == 60
    limiter.finish(second, 10)
    expect_error(ValueError, lambda: limiter.finish(second, 10))


def test_estimator_includes_schema_and_completion():
    messages = [{"role": "user", "content": "Stock du vin numéro 1 ?"}]
    plain = estimate_request_tokens(messages, {}, 100)
    with_tools = estimate_request_tokens(messages, {"tools": [
        {"type": "function", "function": {"name": "check_stock", "parameters": {"type": "object"}}}
    ]}, 100)
    assert with_tools > plain
    assert estimate_request_tokens(messages, {}, 200) == plain + 100


def mock_response():
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="OK", tool_calls=[]))],
        usage=SimpleNamespace(prompt_tokens=60, completion_tokens=40, total_tokens=100),
    )


def test_provider_raw_and_shared_admission():
    clock, limiter = make_limiter(token_budget=10000)
    client = Mock()
    raw = SimpleNamespace(headers={"x-ratelimit-remaining-tokens": "1", "x-ratelimit-reset-tokens": "7.5s"},
                          parse=mock_response)
    client.chat.completions.with_raw_response.create.return_value = raw
    a = GroqProvider(client=client, limiter=limiter, use_raw_response=True)
    b = GroqProvider(client=client, limiter=limiter, use_raw_response=True)
    messages = [{"role": "user", "content": "Test"}]
    assert a.generate(messages) == "OK"
    assert a.last_usage["total_tokens"] == 100
    assert b.generate(messages) == "OK"
    assert abs(b.total_rate_limit_wait_seconds - 7.5) < 1e-8
    assert b.total_api_seconds >= 0
    assert client.chat.completions.with_raw_response.create.call_count == 2
    assert client.chat.completions.create.call_count == 0


def test_retry_message_delay():
    try:
        from groq import APIStatusError
    except ImportError:
        class APIStatusError(Exception):
            def __init__(self, message, *, response, body):
                super().__init__(message)
                self.response = response
                self.status_code = response.status_code
    req = httpx.Request("POST", "https://example.invalid")
    def error(code, message, headers=None):
        return APIStatusError(message, response=httpx.Response(code, headers=headers, request=req), body=None)
    limit = error(429, "Please try again in 10.68s.")
    assert retry_after_seconds(limit) == 10.68
    assert retry_after_seconds(error(429, "Please try again in 10.68s.", {"retry-after": "15"})) == 15
    assert retry_after_seconds(error(400, "Please try again in 10.68s.")) is None
    with patch("harness.retry.GROQ_STATUS_ERRORS", (APIStatusError,)), patch("harness.retry.time.sleep") as sleep:
        op = Mock(side_effect=[limit, "ok"])
        assert RetryHandler().execute(op) == "ok"
        sleep.assert_called_once_with(10.68)
        long_wait = Mock(side_effect=error(429, "Please try again in 2 minutes."))
        expect_error(APIStatusError, lambda: RetryHandler().execute(long_wait))
        assert long_wait.call_count == 1


def main():
    tests = [test_first_request_and_actual_usage, test_token_window, test_request_window,
             test_server_headers, test_wait_is_bounded, test_large_estimate_not_silently_truncated,
             test_failed_call_retains_reservation, test_estimator_includes_schema_and_completion,
             test_provider_raw_and_shared_admission, test_retry_message_delay]
    for i, test in enumerate(tests, 1):
        print(f"\nTEST {i} - {test.__name__}")
        test()
        print("PASS")
    print(f"\nAll {len(tests)} rate limiter tests passed!")


if __name__ == "__main__":
    main()
