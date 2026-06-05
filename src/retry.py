"""Retry helper for transient Mistral API errors (e.g. 429 capacity exceeded).

The free tier occasionally returns 429 "service tier capacity exceeded"; these
are transient, so we retry a few times with exponential backoff before giving up.
"""

import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

_TRANSIENT_MARKERS = (
    "429",
    "capacity",
    "rate limit",
    "rate_limit",
    "service_tier",
    "too many requests",
)


def call_with_retry(
    fn: Callable[[], T], *, attempts: int = 5, base_delay: float = 2.0
) -> T:
    """Call ``fn`` and retry transient API errors with exponential backoff."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as error:  # noqa: BLE001 - inspect message to classify
            message = str(error).lower()
            if not any(marker in message for marker in _TRANSIENT_MARKERS):
                raise
            last_error = error
            if attempt < attempts - 1:
                time.sleep(base_delay * (2**attempt))
    assert last_error is not None
    raise last_error
