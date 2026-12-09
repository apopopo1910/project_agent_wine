"""Conservative, process-local admission control for the Groq free tier.

This is not the server's tokenizer or quota algorithm. Keep the RetryHandler
for 429 errors. The shared limiter only coordinates calls in this process.
"""

import json
import math
import re
import time
from dataclasses import dataclass
from threading import Lock
from typing import Callable, Mapping

from config import (
    GROQ_LOCAL_TPM_BUDGET,
    GROQ_LOCAL_RPM_BUDGET,
    GROQ_RATE_WINDOW_SECONDS,
    GROQ_RATE_MAX_WAIT_SECONDS,
)


class RateLimitBudgetError(RuntimeError):
    """The local admission budget cannot be obtained in the allowed time."""

    def __init__(self, message: str, waited_seconds: float):
        super().__init__(message)
        self.waited_seconds = waited_seconds


@dataclass(eq=False)
class Reservation:
    tokens: int
    finished_at: float | None = None


def estimate_request_tokens(messages: list[dict], options: dict, max_tokens: int) -> int:
    """Approximate prompt (including tool schemas) + maximum completion.

    UTF-8 bytes / 3 is a conservative heuristic, not an upper bound or an
    exact tokenizer. A small allowance covers message framing. Reconcile
    the reservation against the actual API usage after a successful call.
    """
    payload = json.dumps(
        {"messages": messages, **options},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return math.ceil(len(payload.encode("utf-8")) / 3) + 128 + max_tokens


def parse_reset_seconds(value: str | None) -> float | None:
    """Parse Groq reset durations, e.g. '7.66s' or '1m2.5s'."""
    if not value:
        return None
    value = value.strip().lower()
    try:
        seconds = float(value)
        return seconds if math.isfinite(seconds) and seconds >= 0 else None
    except ValueError:
        pass
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", value)
    if not parts or "".join(number + unit for number, unit in parts) != value:
        return None
    factors = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    seconds = sum(float(number) * factors[unit] for number, unit in parts)
    return seconds if math.isfinite(seconds) else None


class GroqRateLimiter:
    def __init__(
        self,
        token_budget: int = GROQ_LOCAL_TPM_BUDGET,
        request_budget: int = GROQ_LOCAL_RPM_BUDGET,
        window: float = GROQ_RATE_WINDOW_SECONDS,
        max_wait: float = GROQ_RATE_MAX_WAIT_SECONDS,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ):
        if token_budget <= 0 or request_budget <= 0 or window <= 0 or max_wait < 0:
            raise ValueError("Invalid rate limiter configuration.")
        self.token_budget = token_budget
        self.request_budget = request_budget
        self.window = window
        self.max_wait = max_wait
        self._clock = clock
        self._sleep = sleeper
        self._lock = Lock()
        self._events: list[Reservation] = []
        self._server_remaining: int | None = None
        self._server_reset_at = 0.0

    def acquire(self, estimated_tokens: int) -> tuple[Reservation, float]:
        """Reserve capacity before dispatch; wait without consuming retries.

        An estimate larger than our soft local budget is admitted only in an
        otherwise empty window. Estimates are not proof that Groq will reject
        a request, so do not discard or truncate the user's context.
        """
        if estimated_tokens <= 0:
            raise ValueError("Estimated token count must be positive.")
        start = self._clock()
        cost = min(estimated_tokens, self.token_budget)
        while True:
            with self._lock:
                now = self._clock()
                self._events = [event for event in self._events
                    if event.finished_at is None or now - event.finished_at < self.window]
                if now >= self._server_reset_at:
                    self._server_remaining = None
                tokens = sum(event.tokens for event in self._events)
                local_ok = (tokens + cost <= self.token_budget
                            and len(self._events) < self.request_budget)
                server_ok = self._server_remaining is None or cost <= self._server_remaining
                if local_ok and server_ok:
                    reservation = Reservation(cost)
                    self._events.append(reservation)
                    if self._server_remaining is not None:
                        self._server_remaining = max(0, self._server_remaining - cost)
                    return reservation, now - start

                waits = []
                if not local_ok:
                    # Wait for the next finished reservation to age out. An
                    # in-flight request stays reserved until its completion.
                    expirations = [event.finished_at + self.window - now
                                   for event in self._events if event.finished_at is not None]
                    waits.append(min(expirations) if expirations else 0.1)
                if not server_ok:
                    waits.append(self._server_reset_at - now)
                delay = max(0.001, max(waits))
                elapsed = now - start
                if elapsed + delay > self.max_wait:
                    raise RateLimitBudgetError(
                        "Local Groq quota wait exceeds the configured maximum.", elapsed
                    )
            # Never hold the lock while sleeping.
            self._sleep(delay)

    def finish(
        self,
        reservation: Reservation,
        actual_tokens: int | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        """Reconcile a successful call; keep the estimate if usage is unknown.

        Header feedback also helps account for other clients sharing Groq's
        quota. Requests/day headers are intentionally not treated as RPM.
        """
        with self._lock:
            if reservation not in self._events or reservation.finished_at is not None:
                raise ValueError("Unknown or already completed reservation.")
            now = self._clock()
            if isinstance(actual_tokens, int) and actual_tokens >= 0:
                reservation.tokens = actual_tokens
            reservation.finished_at = now
            if headers is None:
                return
            try:
                remaining = int(headers.get("x-ratelimit-remaining-tokens", ""))
            except (TypeError, ValueError):
                return
            reset = parse_reset_seconds(headers.get("x-ratelimit-reset-tokens"))
            if remaining >= 0 and reset is not None:
                self._server_remaining = remaining
                self._server_reset_at = now + reset


# Shared across the real GroqProvider instances in one Python process.
# Intentionally not persistent across processes, and never shared with Ollama.
shared_groq_rate_limiter = GroqRateLimiter()
