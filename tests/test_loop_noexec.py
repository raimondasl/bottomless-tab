"""Text derived from a reply is executed only inside a sandbox container (design §9.1 item 10, §11).

A scan of every module under harness/, controls/ and analysis/ for calls that execute or import code from text or a
path (exec, eval, compile, exec_module, runpy, importlib.import_module, __import__), allowing only the listed uses;
HostEvaluator refuses source text; config refuses an LLM proposer with host evaluation; the fake sandbox reads its
directive as data and never runs the proposal.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from bottomless.seeds import REPO_ROOT
from harness import config, evaluator
from harness.evaluator import FakeSandboxEvaluator, HostEvaluator, Job

BUILTINS = {"exec", "eval", "compile", "__import__"}  # as builtins (``re.compile`` is not one)
LOADERS = {"exec_module", "run_path", "run_module", "import_module", "load_module", "spec_from_file_location"}
# (module, call) pairs that are allowed, and why
ALLOWED = {
    ("harness/extract.py", "compile"): "compile-only syntax check of the reply's code (§3.3), never executed",
    ("harness/llm_smoke.py", "compile"): "M0 smoke check: compile only, never executed",
    ("harness/entry.py", "spec_from_file_location"): "runs inside the container only (never imported by the host)",
    ("harness/entry.py", "exec_module"): "runs inside the container only (never imported by the host)",
    # Added 2026-11-09: host analysis scripts that load repository code, never reply text.
    ("analysis/h4_mixed_check.py", "spec_from_file_location"): "loads the repository's own tests/reference_mixed.py "
                                                               "(the independent dense REML) by path",
    ("analysis/h4_mixed_check.py", "exec_module"): "loads the repository's own tests/reference_mixed.py by path",
    ("analysis/h4_mixed_check.py", "__import__"): "reads scipy's version for meta.json",
    # Added 2026-12-07: the blind re-derivation's replay loads the repository's own hash-pinned reference by path.
    ("analysis/rederive/replay.py", "spec_from_file_location"): "loads the repository's own tests/reference_replay.py "
                                                                "(sha256-pinned) by path",
    ("analysis/rederive/replay.py", "exec_module"): "loads the repository's own tests/reference_replay.py by path",
    ("analysis/h1h2_memory/realshape.py", "__import__"): "imports harness.extract's static lists (a hash-pinned "
                                                         "memory-figure script, left unchanged)",
    # Added 2026-12-12: window 15's blind second reader (sha256-pinned in the decisions log, left unchanged).
    ("analysis/rederive/cv_gate_screen_online_blind.py", "import_module"): "imports the repository's own "
                                                                           "harness.extract and harness.records "
                                                                           "by name and checks each file's path",
}
# Archived M0 audit and probe scripts: they load repository source (current or from git history) by path to compare
# versions; no reply text ever reaches them.
ALLOWED_FOLDERS = ("analysis/oracle_audit/", "analysis/generator_panel/")


def _calls(path: Path) -> list[tuple[str, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in BUILTINS | LOADERS:
                out.append((f.id, node.lineno))
            elif isinstance(f, ast.Attribute) and (f.attr in LOADERS or (
                    f.attr in BUILTINS and isinstance(f.value, ast.Name) and f.value.id == "builtins")):
                out.append((f.attr, node.lineno))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            if any(m and m.split(".")[0] == "runpy" for m in mods):
                out.append(("runpy", node.lineno))
    return out


def test_no_module_executes_text():
    found = {}
    for folder in ("harness", "controls", "analysis"):
        for path in sorted((REPO_ROOT / folder).rglob("*.py")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel.startswith(ALLOWED_FOLDERS):
                continue
            for name, line in _calls(path):
                if (rel, name) not in ALLOWED:
                    found.setdefault(rel, []).append(f"{name} (line {line})")
    assert found == {}, found


def test_the_scan_catches_what_it_should(tmp_path):
    p = tmp_path / "bad.py"
    p.write_text("import runpy\nimport importlib\nexec('x')\neval('1')\ncompile('x', 'f', 'exec')\n"
                 "importlib.import_module('os')\n__import__('os')\nspec.loader.exec_module(m)\n", encoding="utf-8")
    assert sorted(n for n, _ in _calls(p)) == ["__import__", "compile", "eval", "exec", "exec_module",
                                               "import_module", "runpy"]
    p.write_text("s = 'exec(eval(compile))'\n# exec('x')\nre.compile('x')\n", encoding="utf-8")
    assert _calls(p) == []  # text in strings, comments and re.compile are not calls that run code
    p.write_text("import builtins\nbuiltins.exec('x')\n", encoding="utf-8")
    assert [n for n, _ in _calls(p)] == ["exec"]


def _job(**kw) -> Job:
    base = dict(label="t", a=1, seed=1, train=None, n_classes=2, stream=None, limits={"train_seconds": 5},
                predict_time={"overhead_s": 30, "per_million_rows_s": 270, "floor_s": 60}, cv_seconds=10,
                artifact_dir=Path("unused"))
    base.update(kw)
    return Job(**base)


def test_host_evaluator_refuses_source_text():
    ev = HostEvaluator()
    for job in (_job(code="def fit(X, y, seed): ..."), _job(code="x", factory="logistic"), _job()):
        with pytest.raises(TypeError):
            ev.begin(job, None)
    with pytest.raises(KeyError):
        ev.begin(_job(factory="not-registered"), None)
    with pytest.raises(ValueError):
        evaluator.register_factory("lambda", lambda p, s: None)  # not importable by reference

    def nested(p, s):
        return None

    with pytest.raises(ValueError):
        evaluator.register_factory("nested", nested)


def test_config_refuses_llm_or_scripted_proposers_on_the_host():
    base = {"experiment": "x", "namespace": "pilot", "draws": [0], "instances": ["pool-000"], "n_val": [200],
            "arms": ["F1"], "K": 5, "max_usd": 1.0}
    for p in ({"label": "ds", "kind": "llm", "provider": "deepinfra", "model": "m", "tier": "default",
               "max_tokens": 10, "eval_mode": "host"}, {"label": "fake", "kind": "scripted", "eval_mode": "host"}):
        with pytest.raises(config.ConfigError):
            config.parse_config({**base, "proposer": p})


def test_the_fake_sandbox_never_runs_the_proposal(tmp_path):
    marker = tmp_path / "marker.txt"
    code = (f"# fake-sandbox: {{\"model\": \"logistic\"}}\nopen({str(marker)!r}, 'w').write('ran')\n"
            "def fit(X, y, seed):\n    raise SystemExit(3)\n\ndef predict_proba(model, X):\n    return X\n")

    class Rows:
        X = np.random.default_rng(0).normal(size=(60, 3))
        y = np.array([0, 1] * 30)

    ev = FakeSandboxEvaluator()
    h = ev.begin(_job(code=code, train=Rows, artifact_dir=tmp_path / "a0001"), None)
    assert ev.fit(h).status == "ok" and not marker.exists()  # the directive decided; the text never ran
    ev.end(h, keep_artifact=False)
    assert not (tmp_path / "a0001").exists()
    with pytest.raises(evaluator.FakeSandboxError):
        ev.begin(_job(code="def fit(X, y, seed): pass\ndef predict_proba(m, X): pass\n", train=Rows), None)
    with pytest.raises(TypeError):
        ev.begin(_job(factory="logistic"), None)  # a sandbox evaluator takes train.py text, not a factory
