"""Unit tests for UI security, secrets fallback, and markdown rendering helpers."""

import os
import unittest
from unittest.mock import patch

from ui_helpers import (
    DEFAULT_GROQ_LLM_MODEL,
    escape_text,
    get_groq_api_key,
    get_groq_llm_model,
    render_safe_markdown_html,
)


class FailingSecrets:
    """Simulates Streamlit secrets.get raising StreamlitSecretNotFoundError."""

    def get(self, key: str, default=None):
        raise FileNotFoundError("No secrets.toml found")


class UIHelpersTests(unittest.TestCase):
    def test_get_groq_api_key_prefers_env_and_survives_missing_secrets(self) -> None:
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_from_env"}):
            self.assertEqual(get_groq_api_key(FailingSecrets()), "gsk_from_env")

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_groq_api_key(FailingSecrets()), "")
            self.assertEqual(get_groq_api_key({"GROQ_API_KEY": "gsk_from_secret"}), "gsk_from_secret")
            self.assertEqual(get_groq_llm_model(FailingSecrets()), DEFAULT_GROQ_LLM_MODEL)
            self.assertEqual(
                get_groq_llm_model({"GROQ_LLM_MODEL": "custom-model"}),
                "custom-model",
            )

    def test_escape_text_escapes_html(self) -> None:
        self.assertEqual(escape_text('<img src=x onerror="alert(1)">'), "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;")

    def test_render_safe_markdown_html_escapes_xss_and_formats_lists(self) -> None:
        raw = (
            "Summary [Smith, 2023]:\n"
            "- **Finding 1**: Improved `EF` by 12%\n"
            "1. Follow-up trial <script>alert(1)</script>"
        )
        rendered = render_safe_markdown_html(raw)
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rendered)
        self.assertIn("<ul>", rendered)
        self.assertIn("<ol>", rendered)
        self.assertIn("<strong>Finding 1</strong>", rendered)
        self.assertIn("<code>EF</code>", rendered)


if __name__ == "__main__":
    unittest.main()
