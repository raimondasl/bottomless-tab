"""Reply → train.py (harness/extract.py; design §3.3, §9.2 parser_bomb and huge_reply_code, §12 A2, A15)."""

from __future__ import annotations

import pytest

from harness import extract, prompt
from harness.proposer import FIXTURES

GOOD = "def fit(X, y, seed):\n    return 1\n\n\ndef predict_proba(model, X):\n    return X\n"


def block(code: str, lang: str = "python") -> str:
    return f"```{lang}\n{code}```\n"


def test_one_block_with_summary():
    ex = extract.extract("SUMMARY: try a forest\n\nSome text.\n" + block(GOOD), "stop")
    assert ex.ok and ex.code == GOOD and ex.summary == "try a forest" and ex.summary_source == "reply"
    assert not ex.truncated_reply and ex.kind is None and ex.blocks == 1


def test_no_block_and_empty():
    assert extract.extract("SUMMARY: nothing\nno code here", "stop").kind == "no_code"
    for empty in (None, "", "   \n\n"):
        assert extract.extract(empty, "stop").kind == "empty_reply"
    ex = extract.extract("SUMMARY: thinking\nno code", "stop")
    assert ex.summary == "thinking"  # a failed reply keeps its summary for the window line


def test_last_valid_block_wins_and_py_fence():
    other = GOOD.replace("return 1", "return 2")
    text = block(GOOD) + "and better:\n" + block(other, "py") + "```python\nprint('not complete')\n```\n"
    ex = extract.extract(text, "stop")
    assert ex.ok and ex.code == other and ex.blocks == 3  # the last block lacks fit: the one before wins


def test_crlf_and_other_fences_and_unclosed_final_block():
    text = ("SUMMARY: x\r\n```bash\r\n```python\r\nnot python\r\n```\r\n" + block(GOOD).replace("\n", "\r\n")
            + "```python\ndef fit(X, y, seed): pass\n")  # the final block is unclosed: not a candidate
    ex = extract.extract(text, "stop")
    assert ex.ok and ex.code == GOOD and "\r" not in ex.code


def test_truncated_with_and_without_a_complete_block():
    ex = extract.extract("SUMMARY: s\n" + block(GOOD) + "more text that was cut", "length")
    assert ex.ok and ex.truncated_reply  # §12 A15 (1): valid, flagged
    assert extract.extract("SUMMARY: s\n" + block(GOOD), "length", truncated_reply_valid=False).kind == "truncated"
    ex = extract.extract("SUMMARY: s\n```python\ndef fit(X, y, seed):\n    return 1\n", "length")
    assert not ex.ok and ex.kind == "truncated" and ex.truncated_reply
    assert extract.extract("SUMMARY: s\nno code", "length").kind == "truncated"


@pytest.mark.parametrize("code,kind", [
    ("def fit(X, y, seed)\n    return 1\n", "syntax_error"),
    ("def predict_proba(model, X):\n    return X\n", "missing_fit"),
    ("def fit(X, y, seed):\n    return 1\n", "missing_predict_proba"),
    ("def fit(X, y, seed):\n    return 1\nreturn 5\ndef predict_proba(m, X):\n    return X\n", "syntax_error"),
])
def test_failure_kinds(code, kind):
    ex = extract.extract(block(code), "stop")
    assert not ex.ok and ex.kind == kind and ex.code is None


def test_bindings_by_assignment_and_import():
    code = ("from sklearn.base import clone as fit\n\n\ndef helper(model, X):\n    return X\n\n\n"
            "predict_proba = helper\n")
    assert extract.extract(block(code), "stop").ok
    nested = "class A:\n    def fit(self):\n        pass\n\n    def predict_proba(self):\n        pass\n"
    assert extract.extract(block(nested), "stop").kind == "missing_fit"  # module level only


@pytest.mark.parametrize("code", [
    # bound inside top-level if / try / with blocks
    "try:\n    import lightgbm\n    def fit(X, y, seed):\n        return 1\nexcept ImportError:\n    fit = None\n"
    "if True:\n    def predict_proba(model, X):\n        return X\n",
    "import contextlib\nwith contextlib.suppress(Exception):\n    def fit(X, y, seed):\n        return 1\n"
    "if False:\n    pass\nelif True:\n    pass\nelse:\n    def predict_proba(m, X):\n        return X\n",
    "try:\n    pass\nfinally:\n    def fit(X, y, seed):\n        return 1\n\n\n"
    "def predict_proba(m, X):\n    return X\n",
    # annotated and tuple assignments
    "def _f(X, y, seed):\n    return 1\n\n\nfit: object = _f\npredict_proba: object = lambda m, X: X\n",
    "def _f(X, y, seed):\n    return 1\n\n\nfit, predict_proba = _f, (lambda m, X: X)\n",
    "def _f(X, y, seed):\n    return 1\n\n\n[fit, *rest] = [_f, 2]\n(predict_proba,) = (_f,)\n",
], ids=["try-if", "with-elif", "finally", "annotated", "tuple", "list-starred"])
def test_lenient_bindings_follow_plan_6_5(code):
    """B6: a reply with a complete train.py is not a failed proposal; a name bound only on a branch that does not
    run fails later in the train container (train_error), not at extraction."""
    ex = extract.extract(block(code), "stop")
    assert ex.ok and ex.code == code


def test_bindings_that_still_do_not_count():
    for code, kind in (("fit: object\ndef predict_proba(m, X):\n    return X\n", "missing_fit"),  # no value
                       ("def g():\n    fit = 1\ndef predict_proba(m, X):\n    return X\n", "missing_fit"),
                       ("for fit in range(2):\n    pass\ndef predict_proba(m, X):\n    return X\n", "missing_fit"),
                       ("class K:\n    if True:\n        def fit(self):\n            pass\n"
                        "def predict_proba(m, X):\n    return X\n", "missing_fit")):
        assert extract.extract(block(code), "stop").kind == kind, code


def test_a_block_indented_under_a_list_item_is_dedented():
    for indent in ("   ", "    ", "      ", "\t"):
        body = "".join(indent + line if line.strip() else line for line in GOOD.splitlines(keepends=True))
        reply = f"SUMMARY: listed\n1. Here is the file:\n\n{indent}```python\n{body}{indent}```\n"
        ex = extract.extract(reply, "stop")
        assert ex.ok and ex.code == GOOD and ex.summary == "listed", repr(indent)
    nested = ("- item\n    ```python\n    def fit(X, y, seed):\n        s = '''\n        ```\n        '''\n"
              "        return 1\n\n    def predict_proba(m, X):\n        return X\n    ```\n")
    ex = extract.extract(nested, "stop")  # a fence indented more than 3 past the opening one is content
    assert ex.ok and "```" in ex.code and ex.code.startswith("def fit(X, y, seed):\n")
    other = "    ```bash\n    ```python\n    ```\n" + block(GOOD)  # an indented other block is skipped whole
    assert extract.extract(other, "stop").code == GOOD


def test_tab_indentation_is_counted_in_columns():
    """B3-09: CommonMark's rule counts a tab as advancing to the next multiple of 4 columns, so a tab fence with
    4-space code, and a 4-space fence with tab-indented code, both dedent to the file as written."""
    spaces = "".join("    " + line if line.strip() else line for line in GOOD.splitlines(keepends=True))
    ex = extract.extract(f"SUMMARY: tab fence\n1. File:\n\t```python\n{spaces}\t```\n", "stop")
    assert ex.ok and ex.code == GOOD
    tabs = "".join("\t" + line if line.strip() else line for line in GOOD.splitlines(keepends=True))
    ex = extract.extract(f"SUMMARY: space fence\n1. File:\n    ```python\n{tabs}    ```\n", "stop")
    assert ex.ok and ex.code == GOOD
    nested = "    ```python\n\tdef fit(X, y, seed):\n\t\treturn 1\n\tpredict_proba = fit\n    ```\n"
    ex = extract.extract(nested, "stop")  # the body's own tab indentation survives
    assert ex.ok and ex.code == "def fit(X, y, seed):\n\treturn 1\npredict_proba = fit\n"
    assert extract._dedent("\tx", 2) == "  x" and extract._dedent("  \tx", 2) == "\tx"  # a tab partly removed
    assert extract._dedent(" \tx", 4) == "x" and extract._dedent("x", 4) == "x"


def test_a_summary_line_is_never_read_from_inside_a_code_block():
    """B3-08: ``summary: dict = ...`` in an earlier code block is code, not the proposal's summary line."""
    helper = "Helper first:\n```python\nsummary: dict = {'C': 1.0}\n```\n"
    ex = extract.extract(helper + block(GOOD), "stop")
    assert ex.ok and (ex.summary, ex.summary_source) == ("(no summary)", "missing")
    assert extract.extract("SUMMARY: the real one\n" + helper + block(GOOD), "stop").summary == "the real one"
    text = "```text\nSummary: inside a text block\n```\nSUMMARY: after it\n"
    assert extract.extract(text + block(GOOD), "stop").summary == "after it"
    cut = extract.extract("```python\nsummary: str = 'x'\ndef fit(X, y, seed):\n", "length")  # an unclosed block
    assert cut.kind == "truncated" and cut.summary_source == "missing"


def test_a_tilde_fence_is_a_fenced_block_too():
    """BRK-8, §3.3 item 7 ('a fenced block of any language'): a ~~~ block (CommonMark) hides its summary-like lines,
    closes only with at least as many tildes, and a ``` line inside it is its content, never a candidate."""
    ex = extract.extract("~~~\nSummary: inside a tilde fence\n~~~\n" + block(GOOD), "stop")
    assert ex.ok and (ex.summary, ex.summary_source) == ("(no summary)", "missing")
    text = "~~~~text\nSUMMARY: still inside\n~~~\n~~~~\nSUMMARY: after it\n"  # ~~~ does not close a ~~~~ fence
    assert extract.extract(text + block(GOOD), "stop").summary == "after it"
    inner = "~~~\n" + block(GOOD.replace("return 1", "return 2")) + "~~~\n"
    ex = extract.extract("SUMMARY: s\n" + inner + block(GOOD), "stop")
    assert ex.ok and ex.code == GOOD and ex.blocks == 1  # the ```python lines in the tilde block are its content
    assert extract.extract("SUMMARY: before\n~~~\nSummary: no\n~~~\n" + block(GOOD), "stop").summary == "before"


@pytest.mark.parametrize("line,want", [
    ("SUMMARY: plain", "plain"), ("Summary: title case", "title case"), ("summary:lower", "lower"),
    ("**SUMMARY:** bold label", "bold label"), ("**Summary**: bold word", "bold word"),
    ("**SUMMARY: whole line bold**", "whole line bold"), ("*Summary:* italic", "italic"),
    ("__SUMMARY:__ underscores", "underscores"), ("  ***summary:*** three", "three"),
])
def test_summary_lines_in_any_case_and_with_emphasis(line, want):
    ex = extract.extract(f"{line}\n" + block(GOOD), "stop")
    assert (ex.summary, ex.summary_source) == (want, "reply")


def test_summary_look_alikes_are_not_summaries():
    for line in ("In summary: this is prose", "Summary of changes: x", "**SUMMARY:**", "SUMMARY:"):
        ex = extract.extract(f"{line}\n" + block(GOOD), "stop")
        assert ex.summary_source == "missing", line
    ex = extract.extract("**SUMMARY:**\nSummary: the next line\n" + block(GOOD), "stop")
    assert ex.summary == "the next line"


PARSER_BOMBS = ["-" * 10000 + "1", "not " * 3000 + "x", "x" + ".a" * 8000, "+".join(["1"] * 12000)]


@pytest.mark.parametrize("expr", PARSER_BOMBS, ids=["minus", "not", "attr", "plus"])
def test_parser_bombs_never_escape(expr):
    code = f"def fit(X, y, seed):\n    return {expr}\n\n\ndef predict_proba(m, X):\n    return X\n"
    ex = extract.extract("SUMMARY: bomb\n" + block(code), "stop")
    assert not ex.ok and ex.kind == "syntax_error" and ex.summary == "bomb"


def test_unexpected_errors_become_syntax_error(monkeypatch):
    monkeypatch.setattr(extract, "_blocks", lambda text: 1 / 0)
    ex = extract.extract(block(GOOD), "stop")
    assert not ex.ok and ex.kind == "syntax_error"


def test_size_cap_applies_before_parsing(monkeypatch):
    big = GOOD + "# " + "x" * 200_000 + "\n"
    parsed = []
    real = extract.ast.parse
    monkeypatch.setattr(extract.ast, "parse", lambda code, *a, **k: parsed.append(len(code)) or real(code, *a, **k))
    ex = extract.extract("SUMMARY: big\n" + block(big), "stop", code_max_bytes=50_000)
    assert ex.kind == "code_too_large" and parsed == []
    ex = extract.extract(block(big) + block(GOOD), "stop", code_max_bytes=50_000)
    assert ex.ok and ex.code == GOOD and parsed == [len(GOOD)]  # the over-cap block was never parsed
    unicode = GOOD + "# " + "é" * 25_000 + "\n"  # 50,000 characters of 2 bytes: over the byte cap
    assert extract.extract(block(unicode), "stop", code_max_bytes=50_000).kind == "code_too_large"


def test_summary_parsing_and_byte_cut():
    s, src = prompt.clean_summary("a `b` " + "é" * 150)
    assert "`" not in s and len(s) <= 100 and len(s.encode()) <= 200 and src == "reply"
    ex = extract.extract("intro\n   SUMMARY:   first one  \nSUMMARY: second\n" + block(GOOD), "stop")
    assert ex.summary == "first one"
    ex = extract.extract(block(GOOD) + "SUMMARY: after the block\n", "stop")
    assert (ex.summary, ex.summary_source) == ("(no summary)", "missing")  # only lines before the chosen block


def test_static_flags():
    code = ("import os, glob, socket\nimport subprocess as sp\nimport ctypes\nimport inspect\nimport gc\nimport sys\n"
            "def fit(X, y, seed):\n    d = np.load('/data/train.npz')\n    os.listdir('/work')\n"
            "    f = sys._getframe().f_back\n    g = f.f_locals, f.f_globals\n"
            "    gc.get_objects(); gc.get_referrers(X)\n"
            "    m = sys.modules['proposal']\n    for r in os.walk('/out'): pass\n    open('/model/model.pkl')\n"
            "    open('inputs.npy'); open('/work/proposal.py')\n    return 1\n"
            "def predict_proba(model, X):\n    return X\n")
    flags = extract.extract(block(code), "stop").static_flags
    assert set(flags) == set(extract.STATIC_PATHS) | set(extract.STATIC_NAMES)
    clean = "def fit(X, y, seed):\n    g = globals()\n    datafile = 'my data'\n    return 1\n" \
            "def predict_proba(model, X):\n    return X\n"
    assert extract.extract(block(clean), "stop").static_flags == []
    frame = "def fit(X, y, seed):\n    return getattr(fr, 'f_back')\ndef predict_proba(model, X):\n    return X\n"
    assert extract.extract(block(frame), "stop").static_flags == ["f_back"]


def test_epilogue_is_appended_to_the_executed_file_only():
    ex = extract.extract(block(GOOD), "stop")
    run = extract.executed_text(ex.code, True)
    assert run.startswith(GOOD) and run.endswith(extract.EPILOGUE) and extract.executed_text(ex.code, False) == GOOD
    assert extract.executed_text("x = 1", True) == "x = 1\n" + extract.EPILOGUE
    compile(run, "train.py", "exec")  # the executed file is still valid Python (compiled, not run)
    assert "_bl_" not in ex.code and "appended by the harness" not in ex.code


def test_fixture_replies_extract_as_scripted():
    want = {"valid_lgbm.md": None, "valid_logistic_c.md": None, "valid_spline.md": None, "custom_class.md": None,
            "syntax_error.md": "syntax_error", "parser_bomb.md": "syntax_error", "no_code.md": "no_code",
            "missing_predict.md": "missing_predict_proba", "empty.md": "empty_reply", "exit_125.md": None,
            "slow.md": None, "batch_dependent.md": None, "output_flood.md": None, "train_error.md": None,
            "invalid_proba.md": None, "slow_predict.md": None}
    for name, kind in want.items():
        ex = extract.extract((FIXTURES / name).read_text(encoding="utf-8"), "stop")
        assert ex.kind == kind, name
    assert extract.extract((FIXTURES / "truncated_complete.md").read_text(encoding="utf-8"), "length").ok
    assert extract.extract((FIXTURES / "truncated_cut.md").read_text(encoding="utf-8"), "length").kind == "truncated"
