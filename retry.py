"""Retry decorator with exponential backoff."""

import time
from functools import wraps


class RetryableError(Exception):
    """Errors that are safe to retry (network, rate limit, 5xx)."""


def retry(times=3, delay=1.0, backoff=2.0, exceptions=(RetryableError,)):
    """Retry a function on specific exceptions.

    Args:
        times: max attempts (including the first).
        delay: initial wait in seconds.
        backoff: multiplier for wait time after each failure.
        exceptions: tuple of exception types to retry on.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            current_delay = delay
            last_exception = None
            for attempt in range(1, times + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt == times:
                        raise
                    print(f"[retry] {func.__name__} attempt {attempt} failed: {e}. "
                          f"Retrying in {current_delay:.1f}s...")
                    time.sleep(current_delay)
                    current_delay *= backoff
            # unreachable, but explicit
            raise last_exception
        return wrapper
    return decorator