"""Safe configuration, HTML escaping, and markdown formatting helpers for Medical RAG."""

import html
import os
import re
from typing import Any, Optional

_BULLET_RE = re.compile(r"^\s*[-*•]\s+(.*)$")
_NUMBERED_RE = re.compile(r"^\s*\d+[.)]\s+(.*)$")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_CODE_RE = re.compile(r"`([^`]+)`")

DEFAULT_GROQ_LLM_MODEL = "openai/gpt-oss-20b"


def _get_config_value(key: str, secrets: Optional[Any] = None, default: str = "") -> str:
    """Read a config value from env vars first, then Streamlit secrets safely."""
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val

    if secrets is not None:
        try:
            secret_val = secrets.get(key, "")
            if isinstance(secret_val, str) and secret_val.strip():
                return secret_val.strip()
        except Exception:
            # Streamlit raises StreamlitSecretNotFoundError when secrets.toml is absent locally.
            return default
    return default


def get_groq_api_key(secrets: Optional[Any] = None) -> str:
    """Read GROQ_API_KEY safely from environment variables or Streamlit secrets."""
    return _get_config_value("GROQ_API_KEY", secrets=secrets, default="")


def get_groq_llm_model(secrets: Optional[Any] = None) -> str:
    """Read GROQ_LLM_MODEL safely from env/secrets or fall back to DEFAULT_GROQ_LLM_MODEL."""
    return _get_config_value("GROQ_LLM_MODEL", secrets=secrets, default=DEFAULT_GROQ_LLM_MODEL)


def escape_text(text: str) -> str:
    """Escape untrusted text before embedding inside HTML templates."""
    return html.escape(text or "", quote=True)


def _format_inline(escaped_line: str) -> str:
    """Convert escaped markdown bold and inline code spans into safe HTML tags."""
    formatted = _BOLD_RE.sub(r"<strong>\1</strong>", escaped_line)
    formatted = _CODE_RE.sub(r"<code>\1</code>", formatted)
    return formatted


def render_safe_markdown_html(text: str) -> str:
    """Escape raw HTML and render markdown paragraphs/lists into clean HTML."""
    if not text or not text.strip():
        return "<p>No answer returned.</p>"

    escaped = html.escape(text.strip(), quote=True)
    parts: list[str] = []
    list_tag: Optional[str] = None

    def close_list() -> None:
        nonlocal list_tag
        if list_tag is not None:
            parts.append(f"</{list_tag}>")
            list_tag = None

    for raw_line in escaped.splitlines():
        line = raw_line.strip()
        if not line:
            close_list()
            continue

        bullet_match = _BULLET_RE.match(line)
        numbered_match = _NUMBERED_RE.match(line)

        if bullet_match:
            if list_tag != "ul":
                close_list()
                list_tag = "ul"
                parts.append("<ul>")
            parts.append(f"<li>{_format_inline(bullet_match.group(1))}</li>")
        elif numbered_match:
            if list_tag != "ol":
                close_list()
                list_tag = "ol"
                parts.append("<ol>")
            parts.append(f"<li>{_format_inline(numbered_match.group(1))}</li>")
        else:
            close_list()
            parts.append(f"<p>{_format_inline(line)}</p>")

    close_list()
    return "\n".join(parts)
