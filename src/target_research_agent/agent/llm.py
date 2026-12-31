"""Chat model factory configured from environment variables."""

import os

import httpx
from langchain_openai import ChatOpenAI


def make_llm(prefix: str = "LLM") -> ChatOpenAI:
    """Build a ChatOpenAI from {prefix}_BASE_URL / _API_KEY / _MODEL env vars."""
    base_url = os.environ.get(f"{prefix}_BASE_URL")
    api_key = os.environ.get(f"{prefix}_API_KEY")
    model = os.environ.get(f"{prefix}_MODEL")
    missing = [
        name
        for name, value in (
            (f"{prefix}_BASE_URL", base_url),
            (f"{prefix}_API_KEY", api_key),
            (f"{prefix}_MODEL", model),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(f"Missing required environment variable(s): {', '.join(missing)}")

    kwargs: dict = {}
    if model.startswith("deepseek"):
        # DeepSeek thinking mode rejects tool calls unless reasoning_content is
        # echoed back, which langchain-openai drops; disable thinking instead.
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

    return ChatOpenAI(
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=0,
        timeout=120,
        max_retries=2,
        # Ignore system/shell proxies (e.g. Clash Verge) so domestic models connect directly.
        http_client=httpx.Client(trust_env=False, timeout=120),
        http_async_client=httpx.AsyncClient(trust_env=False, timeout=120),
        **kwargs,
    )
