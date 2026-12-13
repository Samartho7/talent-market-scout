import os
import time
from typing import Callable, Optional
from dotenv import load_dotenv

load_dotenv(override=True)


def _build_gemini_model(model_name: str):
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model_name,
        max_retries=2,
    )


def _build_openai_model(model_name: str, temperature: float = 0.0):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        max_retries=2,
    )


def get_llm_candidates(prefer_fast: bool = False) -> list:
    """
    Returns an ordered list of chat models [primary, fallback1, ...]
    so rate limits or transient outages fail over automatically.
    """
    candidates = []

    if os.getenv("GOOGLE_API_KEY"):
        primary_gemini = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
        fast_gemini = os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")

        if prefer_fast:
            candidates.append(_build_gemini_model(fast_gemini))
            if primary_gemini != fast_gemini:
                candidates.append(_build_gemini_model(primary_gemini))
        else:
            candidates.append(_build_gemini_model(primary_gemini))
            if fast_gemini != primary_gemini:
                candidates.append(_build_gemini_model(fast_gemini))

    if os.getenv("OPENAI_API_KEY"):
        candidates.append(_build_openai_model(os.getenv("OPENAI_MODEL", "gpt-4o-mini")))

    if not candidates:
        raise ValueError(
            "Missing LLM API key. Set GOOGLE_API_KEY or OPENAI_API_KEY in your .env file."
        )

    return candidates


def get_llm(prefer_fast: bool = False):
    """Returns a chat model configured with automatic fallback models."""
    models = get_llm_candidates(prefer_fast=prefer_fast)
    if len(models) > 1:
        return models[0].with_fallbacks(models[1:])
    return models[0]


def get_structured_llm(schema, prefer_fast: bool = False):
    """Returns a Pydantic-bound LLM with automatic model fallbacks."""
    models = get_llm_candidates(prefer_fast=prefer_fast)
    structured = [m.with_structured_output(schema) for m in models]
    if len(structured) > 1:
        return structured[0].with_fallbacks(structured[1:])
    return structured[0]


def get_tool_llm(tools: list):
    """Returns a tool-bound LLM with automatic model fallbacks."""
    models = get_llm_candidates(prefer_fast=False)
    bound = [m.bind_tools(tools) for m in models]
    if len(bound) > 1:
        return bound[0].with_fallbacks(bound[1:])
    return bound[0]


def invoke_with_backoff(
    runnable,
    prompt: str,
    max_attempts: int = 3,
    on_wait: Optional[Callable[[str], None]] = None,
):
    """
    Executes an LLM runnable with exponential backoff on HTTP 429 / transient server errors.
    """
    last_error = None
    for attempt in range(1, max_attempts + 1):
        try:
            return runnable.invoke(prompt)
        except Exception as exc:
            last_error = exc
            err_text = str(exc).lower()
            is_transient = any(
                token in err_text
                for token in ("429", "resource_exhausted", "rate limit", "503", "timeout", "overloaded")
            )
            if not is_transient or attempt == max_attempts:
                raise
            wait_seconds = 2 ** attempt
            if on_wait:
                on_wait(f"API rate limit encountered — retrying in {wait_seconds}s (attempt {attempt}/{max_attempts})...")
            time.sleep(wait_seconds)

    raise last_error