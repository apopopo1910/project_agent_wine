
"""Bounded retries for local inference and cloud API errors."""

import time
import math
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Callable, TypeVar

import httpx

from config import (
    MAX_RETRIES,
    RETRY_DELAY_SECONDS,
    MAX_RETRY_WAIT_SECONDS
)

T = TypeVar("T")

try:
    from groq import APIConnectionError, APIStatusError
except ImportError:
    GROQ_CONNECTION_ERRORS = ()
    GROQ_STATUS_ERRORS = ()
else:
    GROQ_CONNECTION_ERRORS = (APIConnectionError,)
    GROQ_STATUS_ERRORS = (APIStatusError,)


# ==========================================
# RETRYABLE EXCEPTIONS
# ==========================================

RETRYABLE_EXCEPTIONS = (
    httpx.TimeoutException,
    httpx.ConnectError,
    httpx.ReadError,
    TimeoutError,
    ConnectionError,
) + GROQ_CONNECTION_ERRORS


# ==========================================
# TOOL GENERATION ERROR DETECTION — NEW
# ==========================================

def is_tool_generation_error(error: Exception) -> bool:
    """Detect malformed tool calls rejected by Groq."""

    if not isinstance(error, GROQ_STATUS_ERRORS):
        return False

    if error.status_code != 400:
        return False

    body = getattr(error, "body", None)

    if not isinstance(body, dict):
        return False

    # Support both nested and flattened SDK error bodies.
    details = body.get("error", body)

    if not isinstance(details, dict):
        return False

    return details.get("code") == "tool_use_failed"


# ==========================================
# RETRY POLICY
# ==========================================

def is_retryable(error: Exception) -> bool:

    if isinstance(error, RETRYABLE_EXCEPTIONS):
        return True

    if isinstance(error, GROQ_STATUS_ERRORS):

        status = error.status_code

        # NEW: retry malformed LLM tool generations only.
        if status == 400:
            return is_tool_generation_error(error)

        return (
            status in {408, 409, 429}
            or 500 <= status < 600
        )

    return False


# ==========================================
# SERVER RETRY DELAY
# ==========================================

def retry_after_seconds(error: Exception) -> float | None:
    """Use Retry-After or, for 429, Groq's explicit error-message delay."""

    response = getattr(error, "response", None)

    value = (
        response.headers.get("retry-after")
        if response is not None
        else None
    )

    if value is not None:

        try:
            seconds = float(value)

        except (TypeError, ValueError):

            try:
                when = parsedate_to_datetime(value)

                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)

                seconds = (
                    when - datetime.now(timezone.utc)
                ).total_seconds()

            except (TypeError, ValueError, OverflowError):
                seconds = None

        if seconds is not None and math.isfinite(seconds):
            return max(0.0, seconds)

    # Some 429 responses expose the delay only
    # in their message.

    if getattr(error, "status_code", None) == 429:

        match = re.search(
            r"please try again in\s+"
            r"(\d+(?:\.\d+)?)\s*"
            r"(milliseconds?|ms|seconds?|s|"
            r"minutes?|m|hours?|h)\b",
            str(error),
            re.IGNORECASE,
        )

        if match:

            number, unit = match.groups()
            unit = unit.lower()

            factor = (
                0.001
                if unit in {"ms", "millisecond", "milliseconds"}
                else 60
                if unit in {"m", "minute", "minutes"}
                else 3600
                if unit in {"h", "hour", "hours"}
                else 1
            )

            seconds = float(number) * factor

            if math.isfinite(seconds):
                return seconds

    return None


# ==========================================
# RETRY HANDLER
# ==========================================

class RetryHandler:

    def __init__(
        self,
        max_retries: int = MAX_RETRIES,
        delay: float = RETRY_DELAY_SECONDS,
        max_wait: float = MAX_RETRY_WAIT_SECONDS
    ):

        if max_retries < 0 or delay < 0 or max_wait < 0:
            raise ValueError("Invalid retry configuration.")

        self.max_retries = max_retries
        self.delay = delay
        self.max_wait = max_wait

    def execute(
        self,
        operation: Callable[[], T],
        on_retry: Callable | None = None
    ) -> T:

        for attempt in range(self.max_retries + 1):

            try:
                return operation()

            except Exception as error:

                if (
                    not is_retryable(error)
                    or attempt >= self.max_retries
                ):
                    raise

                waiting_time = max(
                    self.delay * (2 ** attempt),
                    retry_after_seconds(error) or 0.0
                )

                if waiting_time > self.max_wait:

                    # No retry earlier than the server's
                    # deadline. Fail safely.
                    raise

                if on_retry is not None:
                    on_retry(attempt + 1, error)

                time.sleep(waiting_time)

        raise RuntimeError("Unexpected retry failure.")
