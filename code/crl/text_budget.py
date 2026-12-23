"""Local token limits for working memory, inherited notes and teaching.

Uses Google's SDK tokenizer for the configured model; no model generation or
credential is needed. Its first use may download a public tokenizer model.
"""
from functools import lru_cache


@lru_cache(maxsize=4)
def tokenizer(model):
    """Return the official SDK's local text tokenizer for ``model``."""
    from google.genai.local_tokenizer import LocalTokenizer
    return LocalTokenizer(model_name=model)


@lru_cache(maxsize=8192)
def token_count(text, model):
    """Count standalone text tokens (no prompt wrapper or generation call)."""
    if not text:
        return 0
    return int(tokenizer(model).count_tokens(text).total_tokens)


def limit_text(text, budget, model):
    """Return a text prefix with at most ``budget`` model tokens.

    Recount every candidate: prefix token counts need not be monotonic. The
    limit is exact for the configured local tokenizer; it is not a character
    or word approximation. No claim is made to retain the longest valid prefix.
    """
    text = str(text or "")
    budget = max(0, int(budget))
    if not text or budget == 0:
        return ""
    count = token_count(text, model)
    while count > budget:
        length = min(len(text) - 1, max(0, int(len(text) * budget / count)))
        text = text[:length]
        count = token_count(text, model)
    return text
