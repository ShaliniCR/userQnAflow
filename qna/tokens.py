"""Cheap, offline token estimates used to keep prompts inside their budgets.

Exact counts would need an API round trip per prompt; ~4 characters per token is close enough to
enforce a budget, and the real counts from each response are recorded for the dashboard.
"""
import math


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Cut text to roughly max_tokens, on a word boundary, marking the cut."""
    if max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    limit = max_tokens * 4
    cut = text[:limit]
    space = cut.rfind(" ")
    if space > limit * 0.6:
        cut = cut[:space]
    return cut.rstrip() + " …"
