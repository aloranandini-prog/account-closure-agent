"""
LLM provider configuration for the Account Closure Agent.

Resolution priority for API keys:
1. Session override provided in the Streamlit sidebar (if any)
2. Streamlit secrets (`st.secrets` / `.streamlit/secrets.toml` on Streamlit Cloud)
3. Environment variables / local `.env` file
"""

import os
from dotenv import load_dotenv

# Load local .env if present (safe no-op on Streamlit Cloud)
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=False)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"


def _read_secret(key: str, default: str = "") -> str:
    """Safely read a key from Streamlit secrets, falling back to environment variables."""
    try:
        import streamlit as st

        if key in st.secrets:
            value = str(st.secrets[key]).strip()
            if value:
                return value
    except Exception:
        pass
    return os.getenv(key, default).strip()


def get_api_keys(
    override_groq_key: str = "",
    override_deepseek_key: str = "",
) -> tuple[str, str]:
    """Return (groq_key, deepseek_key) using session overrides, st.secrets, or env."""
    groq = override_groq_key.strip() or _read_secret("GROQ_API_KEY")
    deepseek = override_deepseek_key.strip() or _read_secret("DEEPSEEK_API_KEY")
    return groq, deepseek


def which_provider(
    override_groq_key: str = "",
    override_deepseek_key: str = "",
) -> str:
    """Return the active LLM provider name: 'Groq', 'DeepSeek', or 'none'."""
    groq, deepseek = get_api_keys(override_groq_key, override_deepseek_key)
    if groq:
        return "Groq"
    if deepseek:
        return "DeepSeek"
    return "none"


def get_model(
    temperature: float = 0.0,
    max_tokens: int = 600,
    override_groq_key: str = "",
    override_deepseek_key: str = "",
):
    """Instantiate the configured chat model."""
    groq, deepseek = get_api_keys(override_groq_key, override_deepseek_key)

    if groq:
        from langchain_groq import ChatGroq

        model_name = _read_secret("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        return ChatGroq(
            model=model_name,
            api_key=groq,
            temperature=temperature,
            max_tokens=max_tokens + 700,
            reasoning_effort="low",
            max_retries=4,
        )

    if deepseek:
        from langchain_deepseek import ChatDeepSeek

        model_name = _read_secret("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL)
        return ChatDeepSeek(
            model=model_name,
            api_key=deepseek,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    raise RuntimeError(
        "No LLM API key configured. Add GROQ_API_KEY or DEEPSEEK_API_KEY to "
        ".streamlit/secrets.toml (Streamlit Cloud Secrets) or .env."
    )
