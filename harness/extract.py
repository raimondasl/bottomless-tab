"""Reply → train.py (design §3.3, §12 A2, A15).

``extract`` never raises: any unexpected exception becomes ``syntax_error``. The code is parsed (``ast.parse``) and
compiled (``compile``, never executed) only after the size cap, inside ``try/except Exception``, which catches the
SyntaxError, ValueError, MemoryError and RecursionError that deeply nested expressions raise.

Leniency follows PLAN §6.5 (a failed proposal is a reply without a complete train.py): a name the checks accept
but that is still unbound when the file runs fails in the train container as ``train_error``, not here.

1. Empty content: ``empty_reply``.
2. Candidates: every fenced block opened by a line ```` ```python ```` or ```` ```py ```` and closed by a line
   ```` ``` ````, CRLF normalised; an unclosed final block is not a candidate. Other fenced blocks (backtick or
   ``~~~`` fences) are skipped whole. A fence may be indented (a block under a list item): the closing fence is
   indented at most 3 more than the opening one, and each code line loses up to the opening fence's indentation
   (CommonMark's rule; indentation is counted in columns, a tab advancing to the next multiple of 4).
3. A candidate over ``code_max_bytes`` UTF-8 bytes is never parsed.
4. The **last** candidate within the cap whose AST binds ``fit`` and ``predict_proba`` at module level is chosen:
   by a FunctionDef, an assignment (also to a tuple or list of names, or annotated with a value) or an ImportFrom,
   directly or inside top-level ``if``/``try``/``with`` blocks (never inside a function or class). None:
   ``truncated`` if the reply was cut at the output limit; else ``no_code`` (no block), ``code_too_large`` (only
   over-cap blocks), ``syntax_error`` (a block that does not parse), else ``missing_fit`` /
   ``missing_predict_proba`` (of the last parsed block).
5. ``compile`` of the chosen block; a failure is ``syntax_error``.
6. A reply cut at the output limit that still yields a complete train.py is valid, flagged ``truncated_reply``
   (§12 A15), unless ``truncated_reply_valid`` is false.
7. SUMMARY: the first summary line before the chosen block (any line for a failed reply), never a line inside a
   fenced block of any language, backtick or tilde (``summary: dict = ...`` there is code): ``SUMMARY:`` in any
   case, with optional markdown emphasis (``Summary:``, ``**SUMMARY:**``, ``**Summary**:``, ``**SUMMARY: text**``),
   cleaned by ``prompt.clean_summary``.
8. The static screen flags (never blocks) references to the sandbox's files, directory walks, sockets, subprocesses,
   ctypes and frame or object walks: in string literals, names, attributes and imports.
9. The executed file is the proposal text plus ``EPILOGUE`` (§12 A2), which registers the module so pickle finds
   classes and functions defined in train.py. Prompts show the proposal text only.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass, field

from . import prompt

EPILOGUE = """
# --- appended by the harness; not part of the proposal ---
import sys as _bl_sys, types as _bl_types
_bl_m = _bl_sys.modules.setdefault(__name__, _bl_types.ModuleType(__name__))
_bl_m.__dict__.update(globals())
"""
OPEN_RE = re.compile(r"^([ \t]*)```(?:python|py)[ \t]*$")
OTHER_OPEN_RE = re.compile(r"^([ \t]*)```")
CLOSE_RE = re.compile(r"^([ \t]*)```[ \t]*$")
TILDE_OPEN_RE = re.compile(r"^([ \t]*)(~{3,})")  # a tilde fence (CommonMark): a fenced block, never a candidate
TILDE_CLOSE_RE = re.compile(r"^([ \t]*)(~{3,})[ \t]*$")
CLOSE_EXTRA_INDENT = 3  # a closing fence may be indented up to 3 more than its opening fence
SUMMARY_RE = re.compile(r"^\s*(?P<em>[*_]{1,3})?\s*summary\s*(?P<em2>[*_]{1,3})?\s*:\s*(?P<text>.*?)\s*$",
                        re.IGNORECASE)
REQUIRED = ("fit", "predict_proba")
BLOCK_STMTS = (ast.If, ast.Try, ast.With, ast.AsyncWith) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())
# §3.3 item 8: path-like tokens are searched in string literals; the others in names, attributes, imports and strings
STATIC_PATHS = ("/data", "train.npz", "inputs.npy", "/model", "/out", "/work", "proposal.py")
STATIC_NAMES = ("os.listdir", "os.walk", "glob", "socket", "subprocess", "ctypes", "_getframe", "inspect",
                "gc.get_objects", "gc.get_referrers", "f_back", "f_locals", "f_globals", "sys.modules")


@dataclass(frozen=True)
class Extraction:
    ok: bool
    kind: str | None  # §3.4 reply-stage failure kind
    code: str | None  # the proposal text (train.py without the epilogue)
    summary: str
    summary_source: str  # "reply" or "missing"
    truncated_reply: bool
    static_flags: list[str] = field(default_factory=list)
    blocks: int = 0
    detail: str | None = None  # host-side text (never shown)

    def to_json(self) -> dict:
        return {"ok": self.ok, "kind": self.kind, "summary": self.summary, "summary_source": self.summary_source,
                "truncated_reply": self.truncated_reply, "static_flags": self.static_flags, "blocks": self.blocks,
                "detail": self.detail, "proposal_sha256": sha256_text(self.code) if self.code is not None else None,
                "code_bytes": len(self.code.encode("utf-8")) if self.code is not None else None}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def executed_text(code: str, epilogue: bool) -> str:
    """The file the sandbox runs: the proposal, then the harness epilogue if enabled."""
    if not epilogue:
        return code
    return code + ("" if code.endswith("\n") else "\n") + EPILOGUE


TAB_STOP = 4  # CommonMark: where indentation defines structure, a tab advances to the next multiple of 4 columns


def _columns(prefix: str) -> int:
    """The width of a run of spaces and tabs, in columns."""
    col = 0
    for ch in prefix:
        col += TAB_STOP - col % TAB_STOP if ch == "\t" else 1
    return col


def _closes(line: str, indent: int) -> bool:
    m = CLOSE_RE.match(line)
    return bool(m) and _columns(m.group(1)) <= indent + CLOSE_EXTRA_INDENT


def _closes_tilde(line: str, indent: int, n: int) -> bool:
    """A tilde fence closes with at least as many tildes as it opened with (CommonMark)."""
    m = TILDE_CLOSE_RE.match(line)
    return bool(m) and len(m.group(2)) >= n and _columns(m.group(1)) <= indent + CLOSE_EXTRA_INDENT


def _dedent(line: str, indent: int) -> str:
    """Remove up to ``indent`` columns of leading spaces and tabs (the opening fence's indentation); a tab only
    partly removed leaves its other columns as spaces (CommonMark)."""
    col = k = 0
    while k < len(line) and col < indent and line[k] in " \t":
        nxt = col + (TAB_STOP - col % TAB_STOP if line[k] == "\t" else 1)
        if nxt > indent:
            return " " * (nxt - indent) + line[k + 1:]
        col, k = nxt, k + 1
    return line[k:]


def _fences(text: str) -> tuple[list[tuple[int, str]], set[int]]:
    """(line index of the opening fence, block text) of every closed ```python / ```py block, and the indices of
    every line inside a fenced block of any language, backtick or tilde (fence lines included; an unclosed block runs
    to the end). A tilde block is never a candidate, and a ``` line inside it is its content (CommonMark)."""
    out, inside, lines, i = [], set(), text.split("\n"), 0
    while i < len(lines):
        line = lines[i]
        m = OPEN_RE.match(line) or OTHER_OPEN_RE.match(line)
        t = None if m else TILDE_OPEN_RE.match(line)
        if m or t:
            indent = _columns((m or t).group(1))
            j = i + 1
            while j < len(lines) and not (_closes(lines[j], indent) if m else
                                          _closes_tilde(lines[j], indent, len(t.group(2)))):
                j += 1
            inside.update(range(i, min(j + 1, len(lines))))
            if j == len(lines):  # unclosed: not a candidate, and nothing after it is a block
                break
            if m and OPEN_RE.match(line):
                out.append((i, "\n".join(_dedent(x, indent) for x in lines[i + 1:j]) + "\n"))
            i = j + 1
            continue
        i += 1
    return out, inside


def _blocks(text: str) -> list[tuple[int, str]]:
    return _fences(text)[0]


def _target_names(t: ast.AST) -> list[str]:
    if isinstance(t, ast.Name):
        return [t.id]
    if isinstance(t, ast.Starred):
        return _target_names(t.value)
    if isinstance(t, (ast.Tuple, ast.List)):
        return [n for e in t.elts for n in _target_names(e)]
    return []


def _binds(body: list[ast.stmt]) -> set[str]:
    """Names bound at module level, also inside top-level if/try/with blocks (iteratively)."""
    names, todo = set(), list(body)
    while todo:
        node = todo.pop()
        if isinstance(node, ast.FunctionDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(n for t in node.targets for n in _target_names(t))
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            names.update(_target_names(node.target))
        elif isinstance(node, ast.ImportFrom):
            names.update(a.asname or a.name for a in node.names)
        elif isinstance(node, BLOCK_STMTS):
            todo += [*node.body, *getattr(node, "orelse", []), *getattr(node, "finalbody", [])]
            todo += [s for h in getattr(node, "handlers", []) for s in h.body]
    return names


def _dotted(node: ast.AST) -> str | None:
    """'a.b.c' for a Name/Attribute chain (iteratively: chains can be thousands deep)."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ".".join(reversed(parts)) if parts else None


def static_flags(tree: ast.Module) -> list[str]:
    """§3.3 item 8 (flag only): tokens referenced by string literals, names, attributes or imports."""
    strings, names = [], set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            strings.append(node.value)
        elif isinstance(node, (ast.Name, ast.Attribute)):
            d = _dotted(node)
            if d:
                names.add(d)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module)
                names.update(f"{node.module}.{a.name}" for a in node.names)
            else:
                names.update(a.name for a in node.names)
    parts = {p for d in names for p in d.split(".")}
    flags = [t for t in STATIC_PATHS if any(t in s for s in strings)]
    for t in STATIC_NAMES:
        hit = (any(d == t or d.startswith(t + ".") or d.endswith("." + t) or f".{t}." in d for d in names)
               if "." in t else t in parts)
        if hit or any(re.search(rf"(?<![\w.]){re.escape(t)}(?![\w])", s) for s in strings):
            flags.append(t)
    return flags


def _summary_text(line: str) -> str | None:
    """The text of a summary line, or None: any case, the label with optional markdown emphasis."""
    m = SUMMARY_RE.match(line)
    if not m:
        return None
    text, em = m.group("text"), m.group("em")
    if em and not m.group("em2"):  # "**SUMMARY:** text" or "**SUMMARY: text**"
        if text.startswith(em):
            text = text[len(em):].lstrip()
        elif text.endswith(em):
            text = text[:-len(em)].rstrip()
    return text or None


def _summary(text: str, before_line: int | None) -> tuple[str, str]:
    """The first summary line in the prose before ``before_line`` (all of it if None): never a line inside a
    fenced block, where ``summary: dict = ...`` is code."""
    lines, inside = text.split("\n"), _fences(text)[1]
    for n, line in enumerate(lines[:before_line] if before_line is not None else lines):
        found = _summary_text(line) if n not in inside else None
        if found is not None:
            return prompt.clean_summary(found)
    return prompt.clean_summary(None)


def _fail(kind: str, text: str, blocks: int, detail: str | None = None, truncated: bool = False) -> Extraction:
    try:
        summary, source = _summary(text, None)
    except Exception:
        summary, source = prompt.clean_summary(None)
    return Extraction(False, kind, None, summary, source, truncated, [], blocks, detail)


def extract(content: str | None, finish_reason: str | None, code_max_bytes: int = 50_000,
            truncated_reply_valid: bool = True) -> Extraction:
    try:
        return _extract(content, finish_reason, code_max_bytes, truncated_reply_valid)
    except Exception as e:  # never raises (§3.3)
        return _fail("syntax_error", "", 0, f"extraction failed: {type(e).__name__}")


def _extract(content: str | None, finish_reason: str | None, code_max_bytes: int,
             truncated_reply_valid: bool) -> Extraction:
    cut = finish_reason == "length"
    if content is None or not content.strip():
        return _fail("empty_reply", "", 0, truncated=cut)
    text = content.replace("\r\n", "\n").replace("\r", "\n")
    blocks = _blocks(text)
    chosen, over, unparsed, last_missing = None, 0, None, None
    for line_no, code in reversed(blocks):
        if len(code.encode("utf-8")) > code_max_bytes:
            over += 1
            continue
        try:
            tree = ast.parse(code, "train.py")
        except Exception as e:
            unparsed = unparsed or f"{type(e).__name__}: {str(e)[:200]}"
            continue
        have = _binds(tree.body)
        if all(n in have for n in REQUIRED):
            chosen = (line_no, code, tree)
            break
        last_missing = last_missing or ("missing_fit" if "fit" not in have else "missing_predict_proba")
    if chosen is None:
        if cut:
            kind = "truncated"
        elif not blocks:
            kind = "no_code"
        elif over == len(blocks):
            kind = "code_too_large"
        elif unparsed:
            kind = "syntax_error"
        else:
            kind = last_missing
        return _fail(kind, text, len(blocks), unparsed, truncated=cut)
    line_no, code, tree = chosen
    try:
        compile(code, "train.py", "exec")  # compile only: never executed on the host (§9.1 item 10)
    except Exception as e:
        return _fail("syntax_error", text, len(blocks), f"{type(e).__name__}: {str(e)[:200]}", truncated=cut)
    if cut and not truncated_reply_valid:
        return _fail("truncated", text, len(blocks), "cut at the output limit (truncated_reply_valid is false)",
                     truncated=True)
    summary, source = _summary(text, line_no)
    return Extraction(True, None, code, summary, source, cut, static_flags(tree), len(blocks))
