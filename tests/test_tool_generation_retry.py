
"""Tests for recovery from malformed LLM tool calls."""

import httpx

from groq import BadRequestError

from harness.retry import (
    RetryHandler,
    is_retryable,
    is_tool_generation_error
)


# ==========================================
# SIMULATED GROQ ERROR
# ==========================================

def make_error(code, nested=True):

    details = {
        "message": "Simulated Groq API error",
        "type": "invalid_request_error",
        "code": code
    }

    body = {"error": details} if nested else details

    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions"
    )

    response = httpx.Response(
        status_code=400,
        request=request,
        json=body
    )

    return BadRequestError(
        "Simulated bad request",
        response=response,
        body=body
    )


# ==========================================
# TEST 1: TOOL GENERATION ERROR
# ==========================================

def test_tool_generation_error():

    error = make_error("tool_use_failed")

    assert is_tool_generation_error(error)
    assert is_retryable(error)


# ==========================================
# TEST 2: FLATTENED SDK BODY
# ==========================================

def test_flattened_error_body():

    error = make_error(
        "tool_use_failed",
        nested=False
    )

    assert is_tool_generation_error(error)
    assert is_retryable(error)


# ==========================================
# TEST 3: STANDARD BAD REQUEST
# ==========================================

def test_standard_bad_request():

    error = make_error("invalid_request")

    assert not is_tool_generation_error(error)
    assert not is_retryable(error)


# ==========================================
# TEST 4: RECOVERY AFTER INVALID GENERATION
# ==========================================

def test_successful_recovery():

    handler = RetryHandler(
        max_retries=2,
        delay=0
    )

    attempts = 0
    retries = []

    def operation():

        nonlocal attempts

        attempts += 1

        if attempts == 1:
            raise make_error("tool_use_failed")

        return {
            "tool_name": "search_wines",
            "arguments": {
                "color": "white",
                "max_price": 40,
                "in_stock_only": True
            }
        }

    def on_retry(attempt, error):
        retries.append(attempt)

    result = handler.execute(
        operation,
        on_retry=on_retry
    )

    assert attempts == 2
    assert retries == [1]
    assert result["tool_name"] == "search_wines"

    print("Attempts:", attempts)
    print("Retries:", len(retries))


# ==========================================
# TEST 5: BOUNDED RECOVERY
# ==========================================

def test_retry_limit():

    handler = RetryHandler(
        max_retries=2,
        delay=0
    )

    attempts = 0

    def operation():

        nonlocal attempts

        attempts += 1

        raise make_error("tool_use_failed")

    try:

        handler.execute(operation)

    except BadRequestError as error:

        assert is_tool_generation_error(error)

    else:

        raise AssertionError(
            "Expected BadRequestError."
        )

    assert attempts == 3

    print("Attempts:", attempts)
    print("Retry limit respected.")


# ==========================================
# TEST 6: NO RETRY FOR INVALID REQUEST
# ==========================================

def test_no_retry_for_invalid_request():

    handler = RetryHandler(
        max_retries=2,
        delay=0
    )

    attempts = 0

    def operation():

        nonlocal attempts

        attempts += 1

        raise make_error("invalid_request")

    try:

        handler.execute(operation)

    except BadRequestError:
        pass

    else:

        raise AssertionError(
            "Expected BadRequestError."
        )

    assert attempts == 1

    print("Attempts:", attempts)
    print("Non-retryable error correctly rejected.")


# ==========================================
# RUN TESTS
# ==========================================

def main():

    tests = [
        test_tool_generation_error,
        test_flattened_error_body,
        test_standard_bad_request,
        test_successful_recovery,
        test_retry_limit,
        test_no_retry_for_invalid_request
    ]

    passed = 0

    for index, test in enumerate(tests, 1):

        print(f"\nTEST {index} - {test.__name__}")

        try:

            test()

            passed += 1

            print("PASS")

        except Exception as error:

            print(
                f"FAIL: {type(error).__name__}: {error}"
            )

    print("\nTOOL GENERATION RETRY EVALUATION")

    print(f"Passed: {passed}/{len(tests)}")

    if passed != len(tests):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
