"""Tests for AI Research Paper Summarizer (app.py + ai_engine.py).

Runs with stdlib unittest only — no Groq key, no network, no Streamlit
install. Streamlit, langchain-groq, langchain-text-splitters and PyPDF2
are stubbed in sys.modules before app.py is imported, so importing the
app only exercises its module-level setup (page config, sidebar, LLM
construction with a fake client), never the real UI or API.

Run from the repo root:  python3 -m unittest discover -s tests -v
"""
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# ---------------------------------------------------------------- stubs
os.environ.setdefault("GROQ_API_KEY", "test-key-for-tests-only")


class _CtxMgr:
    def __enter__(self):
        return _Widget()

    def __exit__(self, *exc):
        return False


class _Widget:
    """Stand-in for a Streamlit element: any call/attribute is harmless."""

    def __call__(self, *args, **kwargs):
        return _CtxMgr()

    def __getattr__(self, name):
        return _Widget()


class _SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value


class _Sidebar:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def title(self, *args, **kwargs):
        return None

    def caption(self, *args, **kwargs):
        return None

    def selectbox(self, label, options, index=0, **kwargs):
        return options[index]

    def slider(self, label, min_value, max_value, value, step=None, **kwargs):
        return value

    def divider(self, *args, **kwargs):
        return None

    def markdown(self, *args, **kwargs):
        return None

    def toggle(self, label, value=False, **kwargs):
        return value


class _StreamlitStub(types.ModuleType):
    def __init__(self):
        super().__init__("streamlit")
        self.session_state = _SessionState()
        self.secrets = {}
        self.sidebar = _Sidebar()

    def set_page_config(self, **kwargs):
        return None

    def markdown(self, *args, **kwargs):
        return None

    def title(self, *args, **kwargs):
        return None

    def caption(self, *args, **kwargs):
        return None

    def error(self, *args, **kwargs):
        return None

    def warning(self, *args, **kwargs):
        return None

    def info(self, *args, **kwargs):
        return None

    def stop(self, *args, **kwargs):
        raise SystemExit("st.stop()")

    def file_uploader(self, *args, **kwargs):
        return None  # no file uploaded -> only the else-branch runs at import

    # Inside `with st.sidebar:` the app still calls st.selectbox etc.
    def selectbox(self, label, options, index=0, **kwargs):
        return options[index]

    def slider(self, label, min_value, max_value, value, step=None, **kwargs):
        return value

    def toggle(self, label, value=False, **kwargs):
        return value

    def divider(self, *args, **kwargs):
        return None

    def cache_resource(self, *args, **kwargs):
        def deco(fn):
            return fn

        return deco


class _FakeChatGroq:
    """Fake ChatGroq: constructs without a key or network."""

    def __init__(self, groq_api_key=None, model_name=None, temperature=None,
                 max_tokens=None, top_p=None, streaming=False):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

    def invoke(self, prompt):
        return SimpleNamespace(content="stub answer")


class _FakeSplitter:
    def __init__(self, *args, **kwargs):
        pass

    def split_text(self, text):
        return [text]


def _install_stubs():
    sys.modules["streamlit"] = _StreamlitStub()
    groq_mod = types.ModuleType("langchain_groq")
    groq_mod.ChatGroq = _FakeChatGroq
    sys.modules["langchain_groq"] = groq_mod
    splitters_mod = types.ModuleType("langchain_text_splitters")
    splitters_mod.RecursiveCharacterTextSplitter = _FakeSplitter
    sys.modules["langchain_text_splitters"] = splitters_mod
    pypdf2_mod = types.ModuleType("PyPDF2")
    pypdf2_mod.PdfReader = object
    sys.modules["PyPDF2"] = pypdf2_mod


_install_stubs()

import ai_engine  # noqa: E402
import app  # noqa: E402

RETIRED_MODELS = (
    "llama-3.3-70b-versatile",
    "llama3-70b-8192",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
)


class _FakeLLM:
    """LLM double: fails with the given error, then answers."""

    def __init__(self, fail_with=None, answer="fallback answer"):
        self.fail_with = fail_with
        self.answer = answer
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        if self.fail_with is not None and self.calls == 1:
            raise Exception(self.fail_with)
        return SimpleNamespace(content=self.answer)


# ------------------------------------------------------------------ tests
class TestModels(unittest.TestCase):
    def test_only_live_models_offered(self):
        self.assertEqual(
            set(app.MODEL_OPTIONS.values()),
            {"openai/gpt-oss-120b", "openai/gpt-oss-20b"},
        )

    def test_no_retired_model_id_in_app_source(self):
        source = (REPO_ROOT / "app.py").read_text()
        for retired in RETIRED_MODELS:
            self.assertNotIn(retired, source,
                             f"retired model {retired} still in app.py")

    def test_fallback_is_the_smaller_live_model(self):
        self.assertEqual(app.FALLBACK_MODEL, "openai/gpt-oss-20b")
        self.assertIn(app.FALLBACK_MODEL, app.MODEL_OPTIONS.values())
        self.assertNotEqual(app.MODEL_OPTIONS["GPT-OSS 120B (Best)"],
                            app.FALLBACK_MODEL)


class TestApiKey(unittest.TestCase):
    def setUp(self):
        self._old_key = app.st.secrets
        self._old_env = os.environ.get("GROQ_API_KEY")

    def tearDown(self):
        app.st.secrets = self._old_key
        if self._old_env is None:
            os.environ.pop("GROQ_API_KEY", None)
        else:
            os.environ["GROQ_API_KEY"] = self._old_env

    def test_env_var_used_when_no_secrets(self):
        app.st.secrets = {}
        os.environ["GROQ_API_KEY"] = "env-key-123"
        self.assertEqual(app.get_api_key(), "env-key-123")

    def test_secrets_win_over_env(self):
        app.st.secrets = {"GROQ_API_KEY": "secret-key-abc"}
        os.environ["GROQ_API_KEY"] = "env-key-123"
        self.assertEqual(app.get_api_key(), "secret-key-abc")

    def test_missing_secrets_file_falls_back_to_env(self):
        class RaisingSecrets(dict):
            def get(self, *args, **kwargs):
                raise FileNotFoundError("no secrets.toml")

        app.st.secrets = RaisingSecrets()
        os.environ["GROQ_API_KEY"] = "env-key-123"
        self.assertEqual(app.get_api_key(), "env-key-123")

    def test_none_when_nowhere(self):
        app.st.secrets = {}
        os.environ.pop("GROQ_API_KEY", None)
        self.assertIsNone(app.get_api_key())


class TestInvokeFallback(unittest.TestCase):
    def setUp(self):
        self._old_llm = app.llm
        self._old_get_llm = app.get_llm
        self._old_model = app.model_name

    def tearDown(self):
        app.llm = self._old_llm
        app.get_llm = self._old_get_llm
        app.model_name = self._old_model

    def test_happy_path_returns_content(self):
        app.llm = _FakeLLM(answer="hello")
        self.assertEqual(app._invoke_llm("hi"), "hello")

    def test_retired_model_falls_back_once(self):
        app.model_name = "openai/gpt-oss-120b"
        app.llm = _FakeLLM(fail_with="404 model_not_found")
        fallback = _FakeLLM(answer="from fallback")
        seen = []

        def fake_get_llm(name, temp, tokens):
            seen.append(name)
            return fallback

        app.get_llm = fake_get_llm
        self.assertEqual(app._invoke_llm("hi"), "from fallback")
        self.assertEqual(seen, [app.FALLBACK_MODEL])

    def test_no_fallback_when_already_on_fallback_model(self):
        app.model_name = app.FALLBACK_MODEL
        app.llm = _FakeLLM(fail_with="404 model_not_found")
        with self.assertRaises(Exception):
            app._invoke_llm("hi")

    def test_non_model_error_is_not_swallowed(self):
        app.llm = _FakeLLM(fail_with="429 rate limit exceeded")
        with self.assertRaises(Exception):
            app._invoke_llm("hi")

    def test_model_decommissioned_also_falls_back(self):
        app.model_name = "openai/gpt-oss-120b"
        app.llm = _FakeLLM(fail_with="400 model_decommissioned")
        app.get_llm = lambda name, temp, tokens: _FakeLLM(answer="ok")
        self.assertEqual(app._invoke_llm("hi"), "ok")


class TestHelpers(unittest.TestCase):
    def setUp(self):
        self._old_llm = app.llm

    def tearDown(self):
        app.llm = self._old_llm

    def test_extract_metadata_returns_content(self):
        app.llm = _FakeLLM(answer="**Title**: Test Paper")
        self.assertIn("Test Paper", app.extract_metadata("some text"))

    def test_extract_metadata_failure_message(self):
        app.llm = _FakeLLM(fail_with="boom")
        self.assertIn("failed", app.extract_metadata("some text").lower())

    def test_structured_analysis_returns_content(self):
        app.llm = _FakeLLM(answer="1. Finding one")
        self.assertIn("Finding one",
                      app.generate_structured_analysis("ctx", "key_findings"))

    def test_structured_analysis_error_is_a_string(self):
        app.llm = _FakeLLM(fail_with="boom")
        result = app.generate_structured_analysis("ctx", "gaps")
        self.assertTrue(result.startswith("Error:"))

    def test_clean_text_collapses_whitespace_and_non_ascii(self):
        self.assertEqual(app.clean_text("a   b\n\nc"), "a b c")
        self.assertEqual(app.clean_text("café — test"), "caf test")

    def test_pdf_too_large(self):
        big = SimpleNamespace(size=10 * 1024 * 1024 + 1)
        small = SimpleNamespace(size=1024)
        nosize = SimpleNamespace()
        self.assertTrue(app.pdf_too_large(big))
        self.assertFalse(app.pdf_too_large(small))
        self.assertFalse(app.pdf_too_large(nosize))
        self.assertEqual(app.MAX_PDF_MB, 10)


class TestAiEngine(unittest.TestCase):
    def test_summary_prompt_contains_text(self):
        prompt = ai_engine.generate_prompts("quantum dots", mode="summary")
        self.assertIn("quantum dots", prompt)
        self.assertIn("summary", prompt.lower())

    def test_rewrite_prompt_contains_text(self):
        prompt = ai_engine.generate_prompts("quantum dots", mode="rewrite")
        self.assertIn("quantum dots", prompt)
        self.assertIn("plagiarism-free", prompt.lower())

    def test_unknown_mode_raises_instead_of_returning_none(self):
        with self.assertRaises(ValueError):
            ai_engine.generate_prompts("text", mode="translate")


class TestRepoHygiene(unittest.TestCase):
    def test_gitignore_covers_secrets(self):
        gitignore = (REPO_ROOT / ".gitignore").read_text()
        self.assertIn(".streamlit/secrets.toml", gitignore)

    def test_readme_documents_new_models_and_tests(self):
        readme = (REPO_ROOT / "README.md").read_text()
        self.assertIn("gpt-oss", readme.lower())
        self.assertIn("Tests", readme)
        for retired in RETIRED_MODELS:
            self.assertNotIn(retired, readme)


if __name__ == "__main__":
    unittest.main()
