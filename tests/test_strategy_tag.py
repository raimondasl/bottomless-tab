"""The strategy tagger (analysis/strategy_tag.py; PREREG section 6.4) on synthetic records only: two scripted F1 loops
on the public test key (``gate_fakes.source_run``), run by the loop harness on the fake sandbox. Every request goes to a
scripted ``urlopen`` (``loop_fakes.FakeAPI``); an autouse fixture refuses any real one, no key is read, and the
repository's costs.csv is never opened for writing. No real loop record is read.

- what PREREG pins: the twelve tags, the model, the committed settings;
- the input: every attempt with extracted code and no other, the diff against the harness's own, the redaction of the
  scores the loop showed, nothing but the diff and the summary line in a pack, a message or an output;
- the reply parser;
- the pack: refusals, the pack / place round trip, tampering, a dangling link, the reply failures' count;
- the paid run: every refusal before any request or file, the committed approval, the finished smoke a real run names,
  what makes records test data, resume without paying twice, the run's own cap before every try, the planning guard,
  sessions (a STOP file and a refusal between them), one costs.csv row per session, Haiku on Anthropic's API;
- the printed output of every command, the smoke's fixed sample and its pack, the spot-read;
- the spot-read as the researcher approved it on 2026-11-29, on packs written by hand (``hand_pack``, ``hand_run``:
  made-up lines and tags, no loop record): its 50 loops tagged first and the rest in the old order, the smoke's sample
  unchanged, 10 drawn attempts per loop, the row ids, the verdict file (never overwritten) and ``spotcount`` (its
  counts, each refusal, no note in its output).

The approval constant is set to these texts' version for every test (``approved``), and its committed value checked:
it is the version the researcher approved (2026-11-29), so any change to the prompt's wording fails a test.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from analysis import strategy_tag as st
from analysis.prereg_freeze_record import canonical
from bottomless.seeds import REPO_ROOT
from gate_fakes import design_config, h285_spec, source_run
from gates import common, judge, paid, prompts
from harness import llm, records
from loop_fakes import DS_MODEL, FAKE_KEY, HAIKU, FakeAPI, chat_body, messages_body

K = 8
MODEL = paid.ModelSetting(provider="deepinfra", model=DS_MODEL, reasoning_effort="medium", max_tokens=4000)
SCOPE = dict(proposer_kinds=("scripted",), Ks=(K,), proposer_models=None)
S = st.TagSettings(model=MODEL, **SCOPE)
CLEAN = {"git_commit": "test", "git_dirty_tracked": False, "git_untracked_code": False}
REAL_COSTS = REPO_ROOT / "results" / "costs.csv"
REPLY = "PRIMARY: 2\nTAGS: 2, 8"
COMMITTED_APPROVAL = st.APPROVED_PROMPT_VERSION  # before any fixture sets it
# the version the researcher approved on 2026-11-29 (approval page section 21, item 1), written out
APPROVED_LITERAL = "44afcc06aac5a3ad20f9f20b984283872aee9d0e44e67691f151d4e616a3bad9"
SETTINGS_SHA256 = "1ebb76138aa01bd1ff6627a87e7e49bcdc9111d6d03d7e9627e422c50a64acaa"  # unchanged by the approval
TEST_FP = st.fingerprint(st.PUBLIC_TEST_KEY)


@pytest.fixture(autouse=True)
def approved(monkeypatch):
    monkeypatch.setattr(st, "APPROVED_PROMPT_VERSION", st.PROMPT_VERSION)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried a real request")

    def digest() -> str | None:
        return hashlib.sha256(REAL_COSTS.read_bytes()).hexdigest() if REAL_COSTS.exists() else None

    monkeypatch.setattr(llm.urllib.request, "urlopen", refuse)
    for name in ("DEEPINFRA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    before = digest()
    yield
    assert digest() == before, "the repository's costs.csv changed"


@pytest.fixture(scope="module")
def kit(loop_data, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tag")
    k = source_run(tmp, loop_data, K)
    k.design = design_config(tmp / "design1" / "config.json", K, draws=[0])  # exactly the two loops that ran
    return k


@pytest.fixture
def roots(kit, tmp_path):
    shutil.copytree(kit.roots.raw / "r1", tmp_path / "raw" / "r1")
    (tmp_path / "runs").mkdir()
    return replace(kit.roots, raw=tmp_path / "raw", local=tmp_path / "LOCAL", runs_dirs=(tmp_path / "runs",),
                   costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env")


@pytest.fixture
def api(monkeypatch):
    fake = FakeAPI(default=("body", chat_body(content=REPLY)))
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    return fake


def made(kit, roots, out: Path, s=S) -> st.Pack:
    st.pack("r1", kit.design, out, s, roots=roots, git=CLEAN)
    return st.Pack(out / st.pack_names("r1")[1])


def go(roots, packs, out, **kw) -> dict:
    base = dict(roots=roots, out_root=out, allow_paid=True, approved_prompt=st.PROMPT_VERSION, git=CLEAN,
                sleep=lambda x: None)
    return st.run(kw.pop("run_id", "t1"), packs, kw.pop("settings", S), **{**base, **kw})


def loop_dirs(roots) -> list[Path]:
    return sorted((roots.raw / "r1" / "loops").iterdir())


def files(*folders: Path) -> list[Path]:
    return [p for f in folders if f.exists() for p in ([f] if f.is_file() else f.rglob("*")) if p.is_file()]


def shown(recs: list[dict]) -> set[str]:
    return set(common.shown_scores(recs, 4))


# what PREREG pins -----------------------------------------------------------------------------------------------------
def test_the_tags_are_preregs_twelve_verbatim():
    text = (REPO_ROOT / "PREREG.md").read_text(encoding="utf-8")
    assert len(st.TAGS) == 12 == len(set(st.TAGS))
    assert "; ".join(st.TAGS) + "." in text  # PREREG section 6.4's own list, in its order and words
    sent = st.system_text()
    assert all(f"\n{i}. {t}\n" in sent for i, t in enumerate(st.TAGS, 1))
    assert not any(re.search(r"\d", t) for t in st.TAGS)  # the parser reads tags by number


def test_the_settings_are_the_judges_model_and_the_frozen_scope():
    raw = st.SETTINGS_FILE.read_bytes()
    s = st.read_settings()
    assert s == st.PINNED == st.TagSettings() and raw == canonical(common.settings_dict(s))
    gates_cfg = REPO_ROOT / "harness" / "configs" / "gates" / "m3-real-judge-settings.json"
    j = judge.settings_from_json(json.loads(gates_cfg.read_text(encoding="utf-8")))
    assert s.model == j.model == paid.HAIKU and s.score_strings == j.score_strings == "redact"
    assert (s.model.model, s.model.reasoning_effort) == ("claude-haiku-5-5", "medium")
    assert (s.arms, s.proposer_kinds, s.Ks, s.proposer_models) == (j.arms, j.proposer_kinds, j.Ks, j.proposer_models)
    assert s.disclosures == ("D1", "D2")
    st.check_pinned(s, "x")
    for change in (dict(model=replace(paid.HAIKU, reasoning_effort="low")), dict(run_cap_usd=50.0), dict(Ks=(300,)),
                   dict(disclosures=("D1",))):
        with pytest.raises(SystemExit, match="pins the tagger's settings"):
            st.check_pinned(replace(s, **change), "x")
    with pytest.raises(SystemExit, match="unknown keys"):
        st.settings_from_json({"temperature": 1})
    with pytest.raises(ValueError):
        st.TagSettings(score_strings="keep")


def test_the_scope_configs_are_the_whole_grid_and_d2():
    grid, _ = st.design_loops(st.CONFIGS / "m2-f1-grid.json", st.PINNED)
    d2, _ = st.design_loops(st.CONFIGS / "m2-d2.json", st.PINNED)
    assert len(grid) == 360 and {x.disclosure for x in grid} == {"D1"} and {x.namespace for x in grid} == {"main"}
    assert len(d2) == 40 and {x.disclosure for x in d2} == {"D2"} and {x.namespace for x in d2} == {"main"}
    assert st.SCOPE_RUNS == ("m2-f1-grid", "m2-d2")
    small, _ = st.design_loops(st.SMOKE_CONFIG, st.PINNED, st.SMOKE_LOOPS)
    assert len(small) == 4 and {x.namespace for x in small} == {"pilot"}
    with pytest.raises(SystemExit, match="SCM loops"):
        st.design_loops(st.CONFIGS / "m3-real-greedy.json", st.PINNED)
    with pytest.raises(SystemExit, match="no loop in the tagger's scope"):
        st.design_loops(st.CONFIGS / "m2-k300.json", st.PINNED)


# the input ------------------------------------------------------------------------------------------------------------
def test_every_attempt_with_code_valid_or_failed_and_only_its_diff_and_summary(kit, roots, tmp_path):
    p = made(kit, roots, tmp_path / "pk")
    kinds = set()
    assert sorted(e["loop_id"] for e in p.loops) == sorted(s.loop_id for s in kit.specs)
    for spec in kit.specs:
        recs = kit.records(spec)
        e = next(x for x in p.loops if x["loop_id"] == spec.loop_id)
        lines = p.lines(e)
        reply = [r["a"] for r in recs if r["a"] > 0 and r["status"] == "failed" and r["failure_stage"] == "reply"]
        want = [r["a"] for r in recs if r["a"] > 0 and r["a"] not in reply]
        assert list(lines) == want == e["attempts"] and reply  # the syntax error has no code
        assert e["reply_failures"] == len(reply) == len(recs) - 1 - len(want)
        kinds |= {recs[a]["status"] for a in want}
        for a, x in lines.items():
            assert set(x) == {"a", "diff", "summary", "redactions"}
            logged = (kit.loop_dir(spec) / recs[a]["diff_path"]).read_text(encoding="utf-8")
            head = f"--- a{recs[a]['parent_attempt']:04d}/train.py\n+++ a{a:04d}/train.py\n"
            mine, _ = prompts.redact(logged.replace(head, "--- old/train.py\n+++ new/train.py\n"), shown(recs))
            assert x["diff"] == mine  # the harness's own diff, with neutral file names and the shown scores redacted
            assert x["summary"] == prompts.redact(recs[a]["summary"], shown(recs))[0]
    assert kinds == {"valid", "failed"}


def test_the_loops_shown_scores_are_redacted_and_reach_no_pack(kit, roots, tmp_path):
    """Stand-in: an attempt whose code comment and summary line carry a score the loop showed."""
    d = loop_dirs(roots)[0]
    recs = records.read_jsonl(d / "proposals.jsonl")
    r = next(x for x in recs if x["a"] > 0 and x["status"] == "valid")
    sc = sorted(shown(recs))[0]
    code = (d / r["code_path"]).read_text(encoding="utf-8") + f"# best so far {sc}; not 1{sc}9\n"
    (d / r["code_path"]).write_bytes(code.encode("utf-8"))
    r.update(proposal_sha256=hashlib.sha256(code.encode("utf-8")).hexdigest(), summary=f"beat {sc} with C")
    (d / "proposals.jsonl").write_bytes("".join(records.dumps(x) + "\n" for x in recs).encode("utf-8"))
    p = made(kit, roots, tmp_path / "pk")
    e = next(x for x in p.loops if x["loop_id"] == d.name)
    x = p.lines(e)[r["a"]]
    assert x["redactions"] == 2 and x["summary"] == f"beat {prompts.REDACTED_SCORE} with C"
    assert f"+# best so far {prompts.REDACTED_SCORE}; not 1{sc}9" in x["diff"]  # whole numbers only, as the judge's
    with zipfile.ZipFile(p.zip_path) as z:
        every = "".join(z.read(n).decode("utf-8") for n in z.namelist())
    for s in shown(recs):  # no shown score anywhere in the pack, its manifest included
        assert not re.search(rf"(?<![\d.]){re.escape(s)}(?!\d)", every)
        assert not re.search(rf"(?<![\d.]){re.escape(s)}(?!\d)", p.path.read_text(encoding="utf-8"))
    man = json.loads(p.path.read_text(encoding="utf-8"))
    assert set(man["loops"][0]) == {"loop_id", "file", "sha256", "bytes", "attempts", "reply_failures", "namespace",
                                    "instance_id", "draw", "n_val", "disclosure"}


def test_the_messages_hold_the_tags_the_diff_and_the_summary_only():
    m = st.messages("--- old/train.py\n+++ new/train.py\n@@ -1 +1 @@\n-x = {1}\n+x = {2}\n", "smaller {C}")
    assert [x["role"] for x in m] == ["system", "user"] and m[0]["content"] == st.system_text()
    assert m[1]["content"] == ("THE CHANGE (its author's one-line summary: smaller {C})\n```diff\n--- old/train.py\n"
                               "+++ new/train.py\n@@ -1 +1 @@\n-x = {1}\n+x = {2}\n```\n\nReply in the format above.")
    assert "{" not in st.system_text() and prompts.REDACTED_SCORE in st.system_text()
    assert st.EMPTY_DIFF in st.messages("", "no change")[1]["content"]
    again = hashlib.sha256("\n\x00".join(f"{k}\n{v}" for k, v in sorted(st.TEXTS.items())).encode()).hexdigest()
    assert st.PROMPT_VERSION == st.prompt_version(st.TEXTS) == again
    # the version pins the text as sent, not only the templates: the rendered system message and user messages
    assert st.TEXTS["SENT_SYSTEM"] == st.system_text()
    assert st.TEXTS["SENT_USER"] == st.messages(st.SAMPLE_DIFF, st.SAMPLE_SUMMARY)[1]["content"]
    assert st.TEXTS["SENT_USER_EMPTY_DIFF"] == st.messages("", st.SAMPLE_SUMMARY)[1]["content"]
    assert st.SAMPLE_DIFF.rstrip("\n") in st.TEXTS["SENT_USER"] and st.EMPTY_DIFF in st.TEXTS["SENT_USER_EMPTY_DIFF"]
    for k, v in (("SYSTEM", st.SYSTEM + " "), ("SENT_SYSTEM", st.system_text().replace("\n1. ", "\n1) ")),
                 ("SENT_USER", st.TEXTS["SENT_USER"].rstrip("\n") + "\n")):
        assert st.prompt_version(dict(st.TEXTS, **{k: v})) != st.PROMPT_VERSION, k


def test_the_prompt_is_the_version_the_researcher_approved():
    """2026-11-29, approval page section 21, item 1: the prompt as written. Any change to its wording, numbering or
    fills changes PROMPT_VERSION and fails here; the settings file stays byte-identical."""
    assert COMMITTED_APPROVAL == APPROVED_LITERAL  # the committed constant, before any fixture
    assert st.PROMPT_VERSION == COMMITTED_APPROVAL == APPROVED_LITERAL
    assert st.prompt_version(st.TEXTS) == APPROVED_LITERAL
    assert hashlib.sha256(st.SETTINGS_FILE.read_bytes()).hexdigest() == SETTINGS_SHA256
    st.check_approved(APPROVED_LITERAL, "x")
    st.check_approved(APPROVED_LITERAL[:12], "x")


# the reply ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,want", [
    ("PRIMARY: 2\nTAGS: 2, 8", ("ok", 2, (2, 8), False)),
    ("**PRIMARY:** 2\n**TAGS:** 2, 8, 2", ("ok", 2, (2, 8), False)),
    ("Primary: 10 (family identification)\ntags: 10", ("ok", 10, (10,), False)),
    ("PRIMARY: 7. preprocessing, scaling or encoding\nTAGS: 7 (preprocessing, scaling or encoding), 5",
     ("ok", 7, (5, 7), False)),
    ("PRIMARY: 3\nTAGS: 4, 5", ("ok", 3, (3, 4, 5), True)),  # the primary tag is one of the tags
    ("- PRIMARY: 12\n- TAGS: 12\nBecause ...", ("ok", 12, (12,), False)),
    ("TAGS: 2, 8", ("no primary", None, (), False)),
    ("PRIMARY: hyperparameters\nTAGS: 2", ("no primary", None, (), False)),
    ("PRIMARY: 2, 3\nTAGS: 2, 3", ("several primaries", None, (), False)),
    ("PRIMARY: 2", ("no tags", None, (), False)),
    ("PRIMARY: 2\nTAGS: none", ("no tags", None, (), False)),
    ("PRIMARY: 13\nTAGS: 13", ("unknown tag", None, (), False)),
    ("PRIMARY: 2\nTAGS: 2, 0", ("unknown tag", None, (), False)),
    ("I would rather not say.", ("no primary", None, (), False)),
    ("", ("no primary", None, (), False)),
    (None, ("no primary", None, (), False)),
])
def test_the_parser(text, want):
    p = st.parse_tags(text)
    assert (p.parse, p.primary, p.tags, p.primary_added) == want
    assert p.parse == "ok" or p.parse in st.PARSE_FAILURES


# the pack -------------------------------------------------------------------------------------------------------------
def test_pack_and_place_round_trip(kit, roots, tmp_path):
    src, dest = tmp_path / "usb", tmp_path / "packs"
    res = st.pack("r1", kit.design, src, S, roots=roots, git=CLEAN)
    assert set(res) == {"source_run", "files", "bytes", "zip_sha256", "manifest_sha256"} and res["files"] == 2
    assert sorted(p.name for p in src.iterdir()) == sorted(st.pack_names("r1"))  # two files, no leftover
    got = st.place(src / st.pack_names("r1")[1], res["manifest_sha256"], kit.design, dest, S)
    assert got == {**res, "check": "ok"}
    for n in st.pack_names("r1"):
        assert (dest / n).read_bytes() == (src / n).read_bytes()
    a, b = st.Pack(src / st.pack_names("r1")[1]), st.Pack(dest / st.pack_names("r1")[1])
    assert a.identity() == b.identity() and [i.unit for i in a.items()] == [i.unit for i in b.items()]
    again = st.place(dest / st.pack_names("r1")[1], res["manifest_sha256"], kit.design, dest, S)  # a check in place
    assert again["check"] == "ok" and not list(dest.glob("*.part"))
    with pytest.raises(SystemExit, match="already in the packs' folder"):
        st.place(src / st.pack_names("r1")[1], res["manifest_sha256"], kit.design, dest, S)
    with pytest.raises(SystemExit, match="already there"):
        st.pack("r1", kit.design, src, S, roots=roots, git=CLEAN)
    # the same records give the same loop files (the zip's bytes hold no time)
    other = st.pack("r1", kit.design, tmp_path / "again", S, roots=roots, git=CLEAN)
    assert other["zip_sha256"] == res["zip_sha256"]


def test_a_changed_pack_is_refused(kit, roots, tmp_path):
    src = tmp_path / "usb"
    res = st.pack("r1", kit.design, src, S, roots=roots, git=CLEAN)
    man, zf = src / st.pack_names("r1")[1], src / st.pack_names("r1")[0]
    with pytest.raises(SystemExit, match="not the one given"):
        st.place(man, "0" * 64, kit.design, tmp_path / "packs", S)
    good = zf.read_bytes()
    zf.write_bytes(good + b"x")
    with pytest.raises(SystemExit, match="zip is missing or is not"):
        st.place(man, res["manifest_sha256"], kit.design, tmp_path / "packs", S)
    zf.unlink()
    with pytest.raises(SystemExit, match="zip is missing or is not"):
        st.Pack(man)
    zf.write_bytes(good)
    with pytest.raises(SystemExit, match="not the pack of every loop"):  # a config with a draw that never ran
        st.place(man, res["manifest_sha256"], design_config(tmp_path / "d2" / "c.json", K), tmp_path / "packs", S)
    obj = json.loads(man.read_text(encoding="utf-8"))
    obj["loops"][0]["sha256"] = "0" * 64
    man.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(SystemExit, match="file is not the one the manifest names"):
        st.place(man, hashlib.sha256(man.read_bytes()).hexdigest(), kit.design, tmp_path / "packs", S)
    man.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="not a readable pack manifest"):
        st.Pack(man)
    assert not (tmp_path / "packs").exists()


def test_a_missing_unfinished_or_damaged_loop_is_refused_never_skipped(kit, roots, tmp_path):
    out = tmp_path / "pk"

    def refused(match, exc=SystemExit):
        with pytest.raises(exc, match=match):
            st.pack("r1", kit.design, out, S, roots=roots, git=CLEAN)
        assert not files(out)

    with pytest.raises(SystemExit, match="2 of the design config's 4 loops"):  # draw 1 never ran
        st.pack("r1", design_config(tmp_path / "d2" / "c.json", K), out, S, roots=roots, git=CLEAN)
    d = loop_dirs(roots)[0]
    info = (d / "loop.json").read_bytes()
    (d / "loop.json").write_text(json.dumps({**json.loads(info), "done": False}), encoding="utf-8")
    refused("1 of the design config's 2 loops")
    (d / "loop.json").write_bytes(info)
    recs = (d / "proposals.jsonl").read_bytes()
    lines = recs.splitlines(keepends=True)
    (d / "proposals.jsonl").write_bytes(b"".join(lines[:2] + lines[3:]))
    refused("attempts are not 0, 1, 2", common.EditDamaged)
    (d / "proposals.jsonl").write_bytes(recs)
    # an attempt without code must be a reply failure, and a reply failure must have no code
    rows = records.read_jsonl(d / "proposals.jsonl")
    reply = next(r for r in rows if r["a"] > 0 and st.is_reply_failure(r))
    valid = next(r for r in rows if r["a"] > 0 and r.get("code_path") and not st.is_reply_failure(r))
    for rec, change, match in ((reply, dict(failure_stage="train"), "no train.py, and not a reply failure"),
                               (valid, dict(status="failed", failure_stage="reply"), "a reply failure that records")):
        changed = [{**r, **change} if r["a"] == rec["a"] else r for r in rows]
        (d / "proposals.jsonl").write_bytes("".join(records.dumps(x) + "\n" for x in changed).encode("utf-8"))
        refused(match, common.EditDamaged)
    (d / "proposals.jsonl").write_bytes(recs)
    code = d / "attempts" / "a0001" / "train.py"
    good = code.read_bytes()
    code.write_bytes(good + b"# changed\n")
    refused("not the one its record names", common.EditDamaged)
    code.unlink()  # a clean refusal, not a traceback (the CLI prints it as REFUSED)
    refused("its train.py is missing or unreadable", common.EditDamaged)
    code.write_bytes(good)
    moved = d.with_name("elsewhere")
    d.rename(moved)  # as a dangling link reads: the loop's path holds no spec.json
    refused("1 of the design config's 2 loops")
    with pytest.raises(SystemExit, match="lists no loop"):
        st.pack("r1", kit.design, out, replace(S, Ks=(100,)), roots=roots, git=CLEAN)


def test_a_loop_behind_a_link_is_packed(kit, roots, tmp_path):
    """The archive drive's links: a loop folder that is a junction (elsewhere a symlink) is read through."""
    import subprocess
    import sys

    d = loop_dirs(roots)[0]
    target = tmp_path / "drive" / d.name
    target.parent.mkdir()
    shutil.move(str(d), str(target))
    if sys.platform == "win32":
        subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(d), str(target)], check=True, capture_output=True)
    else:
        d.symlink_to(target, target_is_directory=True)
    p = made(kit, roots, tmp_path / "pk")
    assert len(p.loops) == 2 and all(p.lines(e) for e in p.loops)
    target.rename(target.with_name("gone"))  # the drive is away: the link dangles
    with pytest.raises(SystemExit, match="1 of the design config's 2 loops"):
        st.pack("r1", kit.design, tmp_path / "pk2", S, roots=roots, git=CLEAN)


# the paid run ---------------------------------------------------------------------------------------------------------
def test_every_refusal_comes_before_any_request_or_run_folder(kit, roots, tmp_path, monkeypatch, api):
    out = tmp_path / "tags"
    p = made(kit, roots, tmp_path / "pk")

    def refused(match, packs=None, **kw):
        with pytest.raises(SystemExit, match=match):
            go(roots, packs or [p], out, **kw)
        assert api.requests == [] and not (out / kw.get("run_id", "t1")).exists()

    refused("--paid", allow_paid=False)
    for v in (None, "", st.PROMPT_VERSION[:11], "0" * 64, prompts.PROMPT_VERSION):
        refused("--approved-prompt", approved_prompt=v)
    refused("clean tree", git={**CLEAN, "git_dirty_tracked": True, "dirty_reasons": ["x"]})
    refused("clean tree", git={**CLEAN, "git_untracked_code": True})
    refused("no model is chosen", settings=replace(S, model=None))
    refused("strategy-tagger", settings=replace(S, model=paid.ModelSetting("deepinfra", "no-such/model")))
    refused("workers must be 1-3", workers=4)
    refused("loop run", run_id="r1")
    refused("one pack per source run", packs=[p, p])
    refused("would pass", max_usd=1e-6)  # the planning guard
    held = paid.budget.take_paid_lock(roots.raw, run_id="someone-else")
    try:
        refused("paid")
    finally:
        paid.budget.release_paid_lock(held)
    monkeypatch.delenv("DEEPINFRA_API_KEY")
    refused("DEEPINFRA_API_KEY")


def test_paid_calls_need_the_committed_approval(kit, roots, tmp_path, monkeypatch, api):
    """The gates' rule: the approved version is a committed constant, which only a PR the researcher merges sets."""
    assert COMMITTED_APPROVAL == st.PROMPT_VERSION == APPROVED_LITERAL
    out, p = tmp_path / "tags", made(kit, roots, tmp_path / "pk")
    smoke = dict(source_run="r1", design_config=kit.design, only_file=None, per_loop=2, roots=roots, out_root=out,
                 pack_root=tmp_path / "smoke", git=CLEAN, allow_paid=True, approved_prompt=st.PROMPT_VERSION)
    for v in (None, "0" * 64):
        monkeypatch.setattr(st, "APPROVED_PROMPT_VERSION", v)
        with pytest.raises(SystemExit, match="prompt is not approved"):
            go(roots, [p], out)  # --approved-prompt names these texts' version: not enough
        with pytest.raises(SystemExit, match="prompt is not approved"):
            st.smoke("s1", S, **smoke)
    assert api.requests == [] and not out.exists() and not (tmp_path / "smoke").exists()


def test_test_data_is_only_test_named_runs_on_the_test_key(kit, roots, tmp_path, api):
    """A manifest's claim of the public test key does not exempt a run the tagger reads for real, or main loops."""
    out, t = tmp_path / "tags", made(kit, roots, tmp_path / "pk")
    assert t.key_fingerprint == TEST_FP and st.check_packs([t], ("x",), "x") is True
    assert st.REAL_RUNS == ("m2-f1-grid", "m2-d2", "pilot-luna-20261010")
    for name in st.REAL_RUNS:
        q = st.Pack(t.path)
        q.source_run = name
        with pytest.raises(SystemExit, match="fixes what is read"):
            st.check_packs([q], ("x",), "x")
    q = st.Pack(t.path)
    q.loops[0]["namespace"] = "main"
    with pytest.raises(SystemExit, match="fixes what is read"):
        st.check_packs([q], ("x",), "x")
    q = st.Pack(t.path)
    q.source_run = st.SMOKE_RUN
    with pytest.raises(SystemExit, match="pins the tagger's settings"):  # so a real run's checks apply
        go(roots, [q], out, smoke_per_loop=2)
    assert api.requests == [] and not out.exists()


def test_real_records_need_the_frozen_prereg_the_pinned_settings_and_the_named_runs(kit, roots, tmp_path, api,
                                                                                    monkeypatch):
    """On any key but the public test key's (stand-in: the manifest names another key)."""
    out = tmp_path / "tags"
    folder = tmp_path / "pk"
    made(kit, roots, folder)
    man = folder / st.pack_names("r1")[1]
    obj = json.loads(man.read_text(encoding="utf-8"))
    obj["key_fingerprint"] = "another-key"
    man.write_text(json.dumps(obj), encoding="utf-8")
    real = st.Pack(man)
    for kw, match in ((dict(), r"the packs of \['m2-f1-grid', 'm2-d2'\]"),
                      (dict(smoke_per_loop=2), r"the packs of \['pilot-luna-20261010'\]")):
        with pytest.raises(SystemExit, match=match):
            go(roots, [real], out, settings=st.PINNED, **kw)
    real.source_run = st.SMOKE_RUN
    with pytest.raises(SystemExit, match="pins the tagger's settings"):
        go(roots, [real], out, smoke_per_loop=2)
    with pytest.raises(SystemExit, match="frozen PREREG"):
        go(roots, [real], out, settings=st.PINNED, smoke_per_loop=2)
    two = []
    for name in st.SCOPE_RUNS:
        p = st.Pack(man)
        p.source_run = name
        two.append(p)
    with pytest.raises(SystemExit, match="not the pack of every loop of m2-"):  # the grid's and D2's own configs
        go(roots, two, out, settings=st.PINNED)
    monkeypatch.setattr(st, "check_design", lambda *a, **k: None)  # past the configs: the smoke comes first
    for name, match in ((None, "--smoke-run"), ("no-such-smoke", "is not this tagger's cost smoke")):
        with pytest.raises(SystemExit, match=match):
            go(roots, two, out, settings=st.PINNED, smoke_run=name)
    with pytest.raises(SystemExit, match="all of one data key"):
        st.check_packs([real, made(kit, roots, tmp_path / "pk2")], st.SCOPE_RUNS, "x")
    assert api.requests == [] and not out.exists()


def test_a_run_resumes_pays_nothing_twice_and_counts_an_unparsable_reply(kit, roots, tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    replies = iter([REPLY, "I would rather not say.", "PRIMARY: 13\nTAGS: 13"])
    fake = FakeAPI(default=lambda req: ("body", chat_body(content=next(replies, REPLY))))
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    out, p = tmp_path / "tags", made(kit, roots, tmp_path / "pk")
    items = st.ordered([p])
    n = len(items)
    assert n > 6 and len({i.unit for i in items}) == n

    class Kill(BaseException):
        pass

    real_append, seen = common.GateRun.append_unit, []

    def crash(self, rec):
        if len(seen) == 3:
            raise Kill  # a hard kill after the response was stored and before its unit was
        seen.append(rec["unit"])
        real_append(self, rec)

    monkeypatch.setattr(common.GateRun, "append_unit", crash)
    with pytest.raises(Kill):
        go(roots, [p], out)
    monkeypatch.setattr(common.GateRun, "append_unit", real_append)
    assert len(fake.requests) == 4 and len(common.read_units(out / "t1")) == 3
    res = go(roots, [p], out, max_units=2)
    assert (res["exit_reason"], res["done"], res["left"]) == ("completed", 2, n - 5)
    assert len(fake.requests) == 5  # the fourth attempt's stored response was used, not paid again
    res = go(roots, [p], out)
    assert (res["exit_reason"], res["left"]) == ("completed", 0) and len(fake.requests) == n
    assert go(roots, [p], out)["session_units"] == 0 and len(fake.requests) == n
    units = common.read_units(out / "t1")
    assert list(units) == [i.unit for i in items] and len(records.read_jsonl(out / "t1" / "units.jsonl")) == n
    vals = list(units.values())
    assert [u["parse"] for u in vals[:3]] == ["ok", "no primary", "unknown tag"]
    assert all(u["primary"] is None and u["tags"] == [] for u in vals[1:3])  # and no second call for either
    assert vals[0]["primary"] == 2 and vals[0]["tags"] == [2, 8] and vals[0]["model_returned"] == DS_MODEL
    assert {u["tag_prompt_version"] for u in vals} == {st.PROMPT_VERSION}
    for it, r in zip(items, fake.requests):  # whole loops in the fixed order, each with the pack's own text
        x = p.text(it)
        assert r["payload"]["messages"] == st.messages(x["diff"], x["summary"])
    # costs: one row per session with calls, nothing per loop; the ledger's total; the key in no written file
    rows = llm.csv_rows(roots.costs_csv)
    assert {r["experiment"] for r in rows} == {"gate-strategy-tag"} and {r["arm"] for r in rows} == {"strategy-tagger"}
    assert {(r["instance_id"], r["n_val"], r["draw"]) for r in rows} == {("", "", "")} and len(rows) == 3
    assert {r["milestone"] for r in rows} == {"M2"} and sum(int(r["n_calls"]) for r in rows) == n
    led = [r for r in records.read_jsonl(roots.raw / "t1" / "ledger.jsonl") if r.get("type") == "call"]
    assert sum(float(r["cost_usd_billed_est"]) for r in rows) == pytest.approx(sum(r["cost_usd"] for r in led))
    for f in files(out, roots.raw / "t1", roots.costs_csv):
        assert FAKE_KEY.encode() not in f.read_bytes(), f
    meta = records.read_json(out / "t1" / "meta.json")
    assert meta["params"]["packs"] == [p.identity()] and len(meta["sessions"]) == 4
    with pytest.raises(SystemExit, match="other settings or sources"):  # fixed by a run's first session
        go(roots, [p], out, settings=replace(S, run_cap_usd=1.0))


def test_the_runs_own_cap_stops_it_to_ask(kit, roots, tmp_path, api):
    out, p = tmp_path / "tags", made(kit, roots, tmp_path / "pk")
    res = go(roots, [p], out, settings=replace(S, run_cap_usd=1e-6))
    assert res["exit_reason"] == "stopped: run cap" and api.requests == [] and res["done"] == 0
    # a cap that holds three calls of $0.01 each: the next call's bound counts before it is sent
    api.default = ("body", chat_body(content=REPLY, cost=0.01))
    spec = MODEL.proposer("x")
    texts = [p.text(it) for it in st.ordered([p])]
    bounds = [st.budget.guard_bound_usd(spec, paid.prompt_bytes(st.messages(x["diff"], x["summary"]))) for x in texts]
    assert max(bounds) - min(bounds) < 0.005
    s = replace(S, run_cap_usd=max(bounds) + 0.025)
    res = go(roots, [p], out, run_id="t2", settings=s)
    assert res["exit_reason"] == "stopped: run cap" and res["done"] == 3 < res["units"] and len(api.requests) == 3
    assert st.operational("t2", roots=roots, out_root=out)["cost_usd"] == pytest.approx(0.03) and 0.03 <= s.run_cap_usd
    # a later session counts what the earlier one spent
    assert go(roots, [p], out, run_id="t2", settings=s)["done"] == 0 and len(api.requests) == 3
    # before every try (a retry included), in front of the gates' guard: the ledger's spend (every try, worst cases
    # included), the tries in flight (the guard's own register) and the try's bound
    class Guard:  # stand-in for budget.Budget: its ledger, its register of tries in flight, its hard guard
        def __init__(self, spent):
            self.ledger = SimpleNamespace(all_calls=lambda: [{"type": "call", "cost_usd": spent},
                                                             {"type": "call_failed", "cost_usd": 0.0}])
            self.flight, self.calls = {}, 0

        def in_flight(self):
            return sum(self.flight.values())

        def before_call(self, cs, a, i, nbytes):
            self.calls += 1
            self.flight[(a, i)] = st.budget.guard_bound_usd(cs.proposer, nbytes)
            return self.flight[(a, i)]

    b, one = st.budget.guard_bound_usd(spec, 100), SimpleNamespace(proposer=spec)
    g = Guard(0.5)
    cap = st.RunCap(0.5 + 2 * b + 1e-9, g)
    assert g.before_call(one, 1, 0, 100) == b and g.before_call(one, 1, 1, 100) == b and g.calls == 2
    with pytest.raises(common.GateStopped, match="run cap"):
        g.before_call(one, 2, 0, 100)
    assert g.calls == 2 and cap.spent() == 0.5  # the guard was not reached
    g.flight.pop((1, 0))  # a try ended
    assert g.before_call(one, 2, 0, 100) == b and g.calls == 3


def test_sessions_run_back_to_back_until_nothing_is_left_or_a_stop(kit, roots, tmp_path, api, monkeypatch):
    out, p = tmp_path / "tags", made(kit, roots, tmp_path / "pk")
    n = len(p.items())
    kw = dict(roots=roots, out_root=out, allow_paid=True, approved_prompt=st.PROMPT_VERSION, git=CLEAN,
              sleep=lambda x: None)
    res = st.run_sessions(2, "t1", [p], S, max_units=3, **kw)
    assert [r["done"] for r in res] == [3, 3] and res[-1]["left"] == n - 6
    res = st.run_sessions(99, "t1", [p], S, max_units=n, **kw)
    assert len(res) == 1 and res[0]["left"] == 0 and len(llm.csv_rows(roots.costs_csv)) == 3
    assert len(st.run_sessions(5, "t2", [p], replace(S, run_cap_usd=1e-6), **kw)) == 1  # any other exit ends the series
    late = st.run_sessions(2, "t3", [p], S, max_minutes=-1.0, **kw)  # the time limit is read between units
    assert [r["exit_reason"] for r in late] == ["time limit", "time limit"] and late[-1]["left"] == n
    # a STOP file between two sessions ends the series, and stays (the next session's start would delete it)
    real_run = st.run

    def then_stop(*a, **k):
        r = real_run(*a, **k)
        (out / "t4" / "STOP").write_text("", encoding="utf-8")
        return r

    monkeypatch.setattr(st, "run", then_stop)
    res = st.run_sessions(3, "t4", [p], S, max_units=2, **kw)
    assert [r["exit_reason"] for r in res] == ["completed", "stopped by request"] and (out / "t4" / "STOP").exists()
    assert (res[-1]["done"], res[-1]["left"], res[-1]["costs_rows"]) == (0, n - 2, 0)
    # a later session's refusal (its planning guard's: the recipe's --max-usd too small) ends the series cleanly
    first = iter([True])

    def refuse_later(*a, **k):
        if next(first, False):
            return real_run(*a, **k)
        raise common.Refused("recorded spend $1.0000 + this session's reservation $2.0000 would pass")

    monkeypatch.setattr(st, "run", refuse_later)
    res = st.run_sessions(3, "t5", [p], S, max_units=2, **kw)
    assert [r["exit_reason"] for r in res] == ["completed", "refused"] and "reservation" in res[-1]["detail"]
    assert res[0]["done"] == 2 and res[-1]["left"] == n - 2
    with pytest.raises(SystemExit, match="reservation"):  # the first session's refusal is raised, as run's
        st.run_sessions(3, "t6", [p], S, max_units=2, **kw)


def test_the_tagger_is_haiku_on_anthropics_api(kit, roots, tmp_path, monkeypatch):
    s = replace(st.PINNED, **SCOPE)
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    fake = FakeAPI(default=("body", messages_body(text=REPLY, inp=1500, out=400, thinking=380)))
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    out, p = tmp_path / "tags", made(kit, roots, tmp_path / "pk", s)
    res = go(roots, [p], out, settings=s, workers=3)
    assert res["exit_reason"] == "completed" and len(fake.requests) == res["units"]
    req = fake.requests[0]
    assert req["url"].endswith("/v1/messages") and req["payload"]["model"] == HAIKU
    assert req["payload"]["max_tokens"] == 8000 and req["payload"]["output_config"] == {"effort": "medium"}
    op = st.operational("t1", roots=roots, out_root=out, packs=[p])
    per = (1500 * 0.10 + 400 * 0.50) / 1e6
    assert op["cost_usd"] == pytest.approx(per * res["units"], abs=1e-6) and op["models_returned"] == [HAIKU]
    assert op["reservation_usd_per_call"] == pytest.approx(0.0124 * 1.1, rel=0.02)  # the judge's figure (decisions)


# what is printed ------------------------------------------------------------------------------------------------------
def test_the_operational_output_holds_no_tag_and_no_text(kit, roots, tmp_path, api, monkeypatch, capsys):
    monkeypatch.setattr(st, "TAG_RAW", tmp_path / "tags")
    out, p = tmp_path / "tags", made(kit, roots, tmp_path / "pk")
    capsys.readouterr()
    go(roots, [p], out)
    op = st.operational("t1", roots=roots, out_root=out, packs=[p])
    path = st.write_record("t1", roots=roots, out_root=out, committed=tmp_path / "committed", git=CLEAN)
    rec = records.read_json(path)
    assert rec["operational"]["units_done"] == op["units_done"] == op["units"] and op["units_left"] == 0
    assert op["parse_failures"] == 0 and op["calls"] == op["units"] and op["state"] == "done"
    text = json.dumps({k: v for k, v in rec.items() if k != "tags"})
    units = common.read_units(out / "t1")
    assert len(units) == op["units"]
    for word in ('"primary"', "train.py", "SUMMARY", "Logistic", "accepted"):
        assert word not in text and word not in json.dumps(op)
    allowed = {"run_id", "state", "updated_utc", "sessions", "exit_reasons", "units_done", "calls",
               "calls_unknown_cost", "calls_failed_unbilled", "input_tokens", "output_tokens", "reasoning_tokens",
               "cost_usd", "usd_per_unit", "parse_failures", "parse_failure_kinds", "models_returned",
               "tier_mismatches", "prompt_version", "files", "units", "units_left", "reply_failures_left_out",
               "reservation_usd_per_call", "run_cap_usd"}
    assert set(op) == allowed
    assert op["reply_failures_left_out"] == sum(e["reply_failures"] for e in p.loops) > 0
    assert capsys.readouterr().out == ""  # the functions print nothing themselves
    assert sorted(x.name for x in path.parent.iterdir()) == ["meta.json"]


def test_the_cli(kit, roots, tmp_path, api, monkeypatch, capsys):
    monkeypatch.setattr(st, "read_settings", lambda path=None: S)
    assert st.main(["prompt"]) == 0
    text = capsys.readouterr().out
    assert st.PROMPT_VERSION in text and st.system_text() in text and st.USER in text
    folder = tmp_path / "pk"
    assert st.main(["pack", "--source-run", "r1", "--design-config", str(kit.design), "--out", str(folder)],
                   roots=roots) == 0
    res = json.loads(capsys.readouterr().out)
    assert set(res) == {"source_run", "files", "bytes", "zip_sha256", "manifest_sha256"}
    man = str(folder / st.pack_names("r1")[1])
    assert st.main(["place", "--manifest", man, "--manifest-sha256", res["manifest_sha256"], "--design-config",
                    str(kit.design), "--dest", str(tmp_path / "packs")]) == 0
    assert json.loads(capsys.readouterr().out)["check"] == "ok"
    monkeypatch.setattr(common, "git_info", lambda: CLEAN)
    monkeypatch.setattr(st, "TAG_RAW", tmp_path / "tags")  # every command's run folder
    code = st.main(["run", "--run-id", "t1", "--pack", man, "--paid", "--approved-prompt", st.PROMPT_VERSION,
                    "--max-units", "2", "--sessions", "2", "--max-usd", "400"], roots=roots)
    res = json.loads(capsys.readouterr().out)
    assert code == 0 and len(res) == 2 and all(set(r) == {"exit_reason", "units", "session_units", "done", "left",
                                                          "costs_rows"} for r in res)
    assert (tmp_path / "tags" / "t1" / "units.jsonl").is_file()
    assert st.main(["status", "--run-id", "t1", "--pack", man], roots=roots) == 0
    assert json.loads(capsys.readouterr().out)["units_done"] == 4


# the smoke and the spot-read ------------------------------------------------------------------------------------------
def test_the_smoke_runs_a_fixed_pilot_sample_and_reports_costs_only(kit, roots, tmp_path, api):
    out = tmp_path / "tags"
    kw = dict(source_run="r1", design_config=kit.design, only_file=None, per_loop=2, roots=roots, out_root=out,
              pack_root=tmp_path / "smoke", git=CLEAN, sleep=lambda x: None)
    for bad in (dict(), dict(allow_paid=True), dict(approved_prompt=st.PROMPT_VERSION)):
        with pytest.raises(SystemExit):
            st.smoke("s1", S, **kw, **bad)
    assert api.requests == [] and not files(out, tmp_path / "smoke")
    ok = dict(allow_paid=True, approved_prompt=st.PROMPT_VERSION)
    res = st.smoke("s1", S, **kw, **ok)
    assert set(res) == {"exit_reason", "units", "units_done", "calls", "calls_unknown_cost", "calls_failed_unbilled",
                        "input_tokens", "output_tokens", "reasoning_tokens", "cost_usd", "usd_per_unit",
                        "parse_failures", "parse_failure_kinds", "models_returned"}
    assert res["exit_reason"] == "completed" and res["units"] == res["calls"] == 4 == len(api.requests)
    p = st.Pack(tmp_path / "smoke" / st.pack_names("r1")[1])
    want = {i.unit for i in st.smoke_sample(p.items(), 2)}
    assert set(common.read_units(out / "s1")) == want and len(want) == 4
    assert st.smoke("s1", S, **kw, **ok)["calls"] == 4 == len(api.requests)  # run again: nothing left to pay
    by_hand = sorted(p.items(), key=lambda i: st._rank(st.SMOKE_SEED, "r1", i.loop["loop_id"], i.a))
    first = {}
    for i in by_hand:
        first.setdefault(i.loop["loop_id"], []).append(i.unit)
    assert want == {u for v in first.values() for u in v[:2]}
    # a pack already there must be of the smoke's config and loop list, or it would set the fixed sample
    stale = design_config(tmp_path / "d2" / "c.json", K)  # another config (draws 0 and 1)
    with pytest.raises(SystemExit, match="not the pack of every loop of c.json"):
        st.smoke("s3", S, **{**kw, "design_config": stale}, **ok)
    assert len(api.requests) == 4 and not (out / "s3").exists()
    p.source_run = st.SMOKE_RUN  # as the real smoke's pack, with main loops
    for e in p.loops:
        e["namespace"] = "main"
    with pytest.raises(SystemExit, match="pilot proposals only"):
        go(roots, [p], out, run_id="s2", smoke_per_loop=2, settings=st.PINNED)


def test_a_run_on_real_records_names_its_finished_smoke(kit, roots, tmp_path, api, monkeypatch):
    out = tmp_path / "tags"
    kw = dict(source_run="r1", design_config=kit.design, only_file=None, per_loop=2, out_root=out)
    for name, match in ((None, "--smoke-run"), ("", "--smoke-run"), ("s1", "not this tagger's cost smoke")):
        with pytest.raises(SystemExit, match=match):
            st.check_smoke(name, S, TEST_FP, "x", **kw)
    st.smoke("s1", S, source_run="r1", design_config=kit.design, only_file=None, per_loop=2, roots=roots,
             out_root=out, pack_root=tmp_path / "smoke", git=CLEAN, sleep=lambda x: None, allow_paid=True,
             approved_prompt=st.PROMPT_VERSION)
    assert st.check_smoke("s1", S, TEST_FP, "x", **kw) == {"run_id": "s1", "units": 4}
    for s, fp, over in ((replace(S, run_cap_usd=1.0), TEST_FP, {}), (S, "another-key", {}),
                        (S, TEST_FP, {"per_loop": 3}), (S, TEST_FP, {"source_run": st.SMOKE_RUN}),
                        (S, TEST_FP, {"design_config": design_config(tmp_path / "d2" / "c.json", K)}),
                        (S, TEST_FP, {"only_file": st.SMOKE_LOOPS})):
        with pytest.raises(SystemExit, match="not this tagger's cost smoke"):
            st.check_smoke("s1", s, fp, "x", **{**kw, **over})
    # a smoke that did not tag the whole fixed sample
    p = st.Pack(tmp_path / "smoke" / st.pack_names("r1")[1])
    go(roots, [p], out, run_id="s2", smoke_per_loop=2, max_units=1)
    with pytest.raises(SystemExit, match="1 of the fixed sample's 4 attempts"):
        st.check_smoke("s2", S, TEST_FP, "x", **kw)
    go(roots, [p], out, run_id="t1")  # a tagging run of the same pack is no smoke
    with pytest.raises(SystemExit, match="not this tagger's cost smoke"):
        st.check_smoke("t1", S, TEST_FP, "x", **kw)
    monkeypatch.setattr(st, "PROMPT_VERSION", "f" * 64)  # other texts
    with pytest.raises(SystemExit, match="not this tagger's cost smoke"):
        st.check_smoke("s1", S, TEST_FP, "x", **kw)
    assert len(api.requests) == 5 + len(p.items())


def test_the_spot_read_is_a_fixed_draw_with_no_score_or_outcome(kit, roots, tmp_path, api, capsys):
    out, p = tmp_path / "tags", made(kit, roots, tmp_path / "pk")
    go(roots, [p], out, max_units=1)
    with pytest.raises(SystemExit, match="are not tagged yet"):
        st.spotread("t1", [p], out_root=out, drafts=tmp_path / "drafts")
    assert not (tmp_path / "drafts").exists()
    go(roots, [p], out)
    res = st.spotread("t1", [p], out_root=out, drafts=tmp_path / "drafts", size=1)
    assert set(res) == {"file", "trajectories", "attempts", "verdicts", "verdicts_file"} and res["trajectories"] == 1
    assert res["verdicts"] == "strategy-tag-spotread-t1.verdicts.csv" and res["verdicts_file"] == "written"
    drawn = st.spot_loops([p], 1)[0][1]["loop_id"]
    assert drawn == min((e["loop_id"] for e in p.loops), key=lambda i: st._rank(st.SPOT_SEED, "r1", i))
    page = (tmp_path / "drafts" / "strategy-tag-spotread-t1.html").read_text(encoding="utf-8")
    spec = next(s for s in kit.specs if s.loop_id == drawn)
    other = next(s for s in kit.specs if s.loop_id != drawn)
    recs = kit.records(spec)
    assert drawn in page and other.loop_id not in page
    with_code = [r["a"] for r in recs if st.has_code(r)]
    assert len(with_code) <= st.SPOT_ATTEMPTS  # K = 8: every attempt with code is shown
    assert page.count("<details>") == res["attempts"] == len(with_code)
    assert page.count("2. hyperparameters within a model class") == res["attempts"] + 1  # each row, and the list above
    assert all(f'<tr id="r1/{drawn}/a{a:04d}">' in page for a in with_code)
    sheet = (tmp_path / "drafts" / res["verdicts"]).read_bytes().decode("utf-8")
    assert sheet == "row_id,run,loop_id,attempt,verdict,note\n" + "".join(
        f"r1/{drawn}/a{a:04d},r1,{drawn},{a},,\n" for a in with_code)
    for s in shown(recs):
        assert not re.search(rf"(?<![\d.]){re.escape(s)}(?!\d)", page)
    for word in ("accepted</td>", "V_ll", "T_ll", "label</td>"):
        assert word not in page
    with pytest.raises(SystemExit, match="tagged other packs"):
        st.spotread("t1", [made(kit, roots, tmp_path / "pk3", replace(S, disclosures=("D1",)))], out_root=out,
                    drafts=tmp_path / "drafts")
    assert len(st.spot_loops([p])) == 2 and st.SPOT_TRAJECTORIES == 50


# the spot-read as approved (2026-11-29), on packs written by hand -----------------------------------------------------
def hand_pack(folder: Path, run: str, loops: dict[str, list[int]], text: str = "change") -> st.Pack:
    """A pack written by hand, with no loop record behind it: per loop, a made-up line for each attempt number given
    (``text`` varies the lines' content only)."""
    folder.mkdir(parents=True, exist_ok=True)
    zname, mname = st.pack_names(run)
    entries = []
    with zipfile.ZipFile(folder / zname, "w") as z:
        for loop_id, attempts in loops.items():
            body = "".join(json.dumps({"a": a, "diff": f"--- old/train.py\n+++ new/train.py\n@@ -1 +1 @@\n-C = {a}\n"
                                                    f"+C = {a + 1}\n", "summary": f"{text} {a}", "redactions": 0},
                                      separators=(",", ":")) + "\n" for a in attempts).encode("utf-8")
            z.writestr(f"{loop_id}.jsonl", body)
            entries.append({"loop_id": loop_id, "file": f"{loop_id}.jsonl", "sha256": hashlib.sha256(body).hexdigest(),
                            "bytes": len(body), "attempts": list(attempts), "reply_failures": 0, "namespace": "pilot",
                            "instance_id": "inst", "draw": 0, "n_val": 200, "disclosure": "D1"})
    zb = (folder / zname).read_bytes()
    man = {"version": st.PACK_VERSION, "source_run": run, "key_fingerprint": TEST_FP,
           "design_config": {"path": "c.json", "sha256": "0" * 64}, "only_file": None,
           "zip": {"name": zname, "sha256": hashlib.sha256(zb).hexdigest(), "bytes": len(zb)}, "loops": entries}
    (folder / mname).write_text(json.dumps(man), encoding="utf-8")
    return st.Pack(folder / mname)


def hand_run(out: Path, run_id: str, packs: list[st.Pack], tagged) -> Path:
    """A tagging run's folder written by hand: meta.json names the packs, units.jsonl a made-up tag for each unit of
    ``tagged`` (``Item`` objects; the first in its loop's order does not parse)."""
    d = out / run_id
    d.mkdir(parents=True, exist_ok=True)
    ids = [p.identity() for p in sorted(packs, key=lambda p: p.source_run)]
    (d / "meta.json").write_text(json.dumps({"gate": st.TAGGER, "params": {"packs": ids}, "sessions": []}),
                                 encoding="utf-8")
    rows = [{"unit": it.unit, "parse": "ok", "primary": 3, "tags": [3, 5]} for it in tagged]
    if rows:
        rows[0].update(parse="no primary", primary=None, tags=[])
    (d / "units.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return d


def attempts_of(n: int, gaps=()) -> list[int]:
    return [a for a in range(1, n + 1) if a not in gaps]


@pytest.fixture
def two_packs(tmp_path):
    """70 loops in two runs (more than the 50 drawn): most with 12-30 attempts with code, some with fewer than 10."""
    ra = {f"la{i:02d}": attempts_of(12 + i % 19, gaps=(2, 7)) if i % 5 else attempts_of(4 + i % 3) for i in range(40)}
    rb = {f"lb{i:02d}": attempts_of(15 + i % 11, gaps=(1,)) if i % 4 else attempts_of(9) for i in range(30)}
    return hand_pack(tmp_path / "pa", "ra", ra), hand_pack(tmp_path / "pb", "rb", rb)


def old_ordered(packs: list[st.Pack]) -> list[st.Item]:
    """The order before the approval (every loop by sha256(ORDER_SEED | run | loop)), written out again."""
    return sorted((it for p in packs for it in p.items()),
                  key=lambda it: (st._rank(st.ORDER_SEED, it.pack.source_run, it.loop["loop_id"]), it.unit))


def loop_seq(items: list[st.Item]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for it in items:
        k = (it.pack.source_run, it.loop["loop_id"])
        if not out or out[-1] != k:
            out.append(k)
    return out


def test_the_run_tags_the_spot_reads_loops_first_and_the_rest_in_the_old_order(two_packs, tmp_path):
    pa, pb = two_packs
    items = st.ordered([pa, pb])
    seq = loop_seq(items)
    assert len(seq) == len(set(seq)) == 70  # whole loops, each once
    assert sorted(i.unit for i in items) == sorted(i.unit for i in pa.items() + pb.items())
    drawn = [(p.source_run, e["loop_id"]) for p, e in st.spot_loops([pa, pb])]
    assert len(drawn) == st.SPOT_TRAJECTORIES == 50
    by_hand = sorted(((p.source_run, e["loop_id"]) for p in (pa, pb) for e in p.loops),
                     key=lambda k: st._rank(st.SPOT_SEED, *k))[:50]
    assert seq[:50] == drawn == by_hand  # the drawn loops first, in the draw's order
    old = [k for k in loop_seq(old_ordered([pa, pb])) if k not in set(drawn)]
    assert seq[50:] == old and len(old) == 20  # every other loop keeps its old relative order
    assert old != sorted(old)  # (the old order is no plain sort)
    for k in seq:  # each loop's attempts in order
        got = [i.a for i in items if (i.pack.source_run, i.loop["loop_id"]) == k]
        assert got == sorted(got)
    # the order depends on the design only: not on the packs' order, nor on the lines' content, nor on any record
    assert [i.unit for i in st.ordered([pb, pa])] == [i.unit for i in items]
    qa = hand_pack(tmp_path / "qa", "ra", {e["loop_id"]: e["attempts"] for e in pa.loops}, text="other text")
    qb = hand_pack(tmp_path / "qb", "rb", {e["loop_id"]: e["attempts"] for e in pb.loops}, text="other text")
    assert qa.manifest_sha256 != pa.manifest_sha256
    assert [i.unit for i in st.ordered([qa, qb])] == [i.unit for i in items]


def test_the_smokes_fixed_sample_is_unchanged_by_the_new_order(two_packs):
    pa, pb = two_packs
    for packs in ([pa], [pa, pb]):
        new = [i.unit for i in st.smoke_sample(st.ordered(packs))]
        assert new == [i.unit for i in st.smoke_sample(old_ordered(packs))]
        assert new == [i.unit for i in st.smoke_sample([i for p in packs for i in p.items()])]
        by_hand = sorted(f"t/{p.source_run}/{e['loop_id']}/a{a:04d}" for p in packs for e in p.loops for a in sorted(
            e["attempts"], key=lambda a: st._rank(st.SMOKE_SEED, p.source_run, e["loop_id"], a))[:st.SMOKE_PER_LOOP])
        assert new == by_hand
    assert (st.SMOKE_SEED, st.SMOKE_PER_LOOP) == ("bottomless-strategy-tag-smoke-v1", 10)


def test_each_drawn_loop_shows_ten_attempts_drawn_by_their_own_seed(two_packs, tmp_path):
    pa, pb = two_packs
    assert (st.SPOT_ATTEMPTS, st.SPOT_ATTEMPT_SEED) == (10, "bottomless-strategy-tag-spotread-attempts-v1")
    rows = st.spot_rows([pa, pb])
    drawn = st.spot_loops([pa, pb])
    assert [(p.source_run, e["loop_id"]) for p, e in drawn] == loop_seq([st.Item(p, e, a) for p, e, a in rows])
    few, firsts = 0, []
    for p, e in drawn:
        got = st.spot_attempts(p, e)
        want = sorted(sorted(e["attempts"], key=lambda a: st._rank(st.SPOT_ATTEMPT_SEED, p.source_run, e["loop_id"],
                                                                   a))[:10])
        assert got == want == [a for q, f, a in rows if (q, f) == (p, e)]  # listed in attempt order
        if len(e["attempts"]) <= 10:
            few += 1
            assert got == e["attempts"]  # a loop with fewer shows them all
        else:
            assert len(got) == 10
            firsts.append(got == e["attempts"][:10])
    assert few and len(rows) == sum(min(10, len(e["attempts"])) for _, e in drawn)
    assert firsts.count(False) > len(firsts) // 2  # a draw, not the first ten
    assert st.row_id(pa, pa.loops[3], 7) == "ra/la03/a0007"
    # the attempt draw does not depend on the trajectory draw's seed, nor on the lines' content
    p, e = drawn[0]
    q = hand_pack(tmp_path / "q", p.source_run, {e["loop_id"]: e["attempts"]}, text="other")
    assert st.spot_attempts(q, q.loops[0]) == st.spot_attempts(p, e)


def test_spotread_needs_the_drawn_attempts_tagged_only_and_keeps_a_verdict_file(two_packs, tmp_path):
    pa, pb = two_packs
    out, drafts = tmp_path / "tags", tmp_path / "drafts"
    rows = st.spot_rows([pa, pb])
    drawn_items = [st.Item(p, e, a) for p, e, a in rows]
    hand_run(out, "t1", [pa, pb], drawn_items[:-1])
    with pytest.raises(SystemExit, match=f"1 of the spot-read's {len(rows)} drawn attempts are not tagged yet"):
        st.spotread("t1", [pa, pb], out_root=out, drafts=drafts)
    assert not drafts.exists()
    # every drawn attempt tagged, and none of the drawn loops' other attempts: enough
    hand_run(out, "t1", [pa, pb], drawn_items)
    res = st.spotread("t1", [pb, pa], out_root=out, drafts=drafts)
    assert res == {"file": "strategy-tag-spotread-t1.html", "trajectories": 50, "attempts": len(rows),
                   "verdicts": "strategy-tag-spotread-t1.verdicts.csv", "verdicts_file": "written"}
    assert 400 <= len(rows) <= 500
    page = (drafts / res["file"]).read_text(encoding="utf-8")
    ids = re.findall(r'<tr id="([^"]+)"><td>([^<]+)</td>', page)
    assert [a for a, b in ids] == [b for a, b in ids] == [st.row_id(p, e, a) for p, e, a in rows]
    drawn_loops = {(p.source_run, e["loop_id"]) for p, e, a in rows}
    shown = {st.row_id(p, e, a) for p, e, a in rows}
    hidden = [st.row_id(p, e, a) for p in (pa, pb) for e in p.loops if (p.source_run, e["loop_id"]) in drawn_loops
              for a in e["attempts"] if st.row_id(p, e, a) not in shown]
    assert hidden and not any(h in page for h in hidden)
    assert page.count("<details>") == len(rows) and "(no tags: the reply did not parse: no primary)" in page
    assert "<code>agree</code> or <code>disagree</code>" in page and "a free-text\nnote is optional" in page
    assert "Only you open that file" in page and st.SPOT_ATTEMPT_SEED in page
    raw = (drafts / res["verdicts"]).read_bytes()
    assert b"\r" not in raw and raw.decode("utf-8").splitlines()[0] == "row_id,run,loop_id,attempt,verdict,note"
    lines = raw.decode("utf-8").split("\n")
    assert lines[-1] == "" and lines[1:-1] == [f"{st.row_id(p, e, a)},{p.source_run},{e['loop_id']},{a},,"
                                               for p, e, a in rows]
    # never overwritten: a filled-in file stays as it is, and the CLI says it was kept
    filled = raw.replace(b",,\n", b",agree,looks right\n", 3)
    (drafts / res["verdicts"]).write_bytes(filled)
    again = st.spotread("t1", [pa, pb], out_root=out, drafts=drafts)
    assert again["verdicts_file"].startswith("kept") and (drafts / res["verdicts"]).read_bytes() == filled
    assert not list(drafts.glob("*.part"))
    with pytest.raises(SystemExit, match="tagged other packs"):
        st.spotread("t1", [pa], out_root=out, drafts=drafts)
    with pytest.raises(SystemExit, match="no strategy tagging run"):
        st.spotread("t9", [pa, pb], out_root=out, drafts=drafts)


NOTE = "SECRET-NOTE-ab12, with a comma-zq and \"quote-zq\"\nand second-line-zq"


def filled_verdicts(path: Path, verdicts: list[str], notes: dict[int, str] | None = None) -> list[list[str]]:
    """The verdict file spotread wrote, with ``verdicts`` filled in row by row (and the notes at their row)."""
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    for j, v in enumerate(verdicts):
        rows[1 + j][4] = v
    for j, n in (notes or {}).items():
        rows[1 + j][5] = n
    return rows


def write_csv(path: Path, rows: list[list[str]], crlf: bool = False, bom: bool = False) -> None:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\r\n" if crlf else "\n").writerows(rows)
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + buf.getvalue().encode("utf-8"))


def test_spotcount_counts_the_verdicts_and_writes_no_note(two_packs, tmp_path):
    pa, pb = two_packs
    out, drafts, committed = tmp_path / "tags", tmp_path / "drafts", tmp_path / "committed"
    rows = st.spot_rows([pa, pb])
    hand_run(out, "t1", [pa, pb], [st.Item(p, e, a) for p, e, a in rows])
    vfile = drafts / st.spotread("t1", [pa, pb], out_root=out, drafts=drafts)["verdicts"]
    n = len(rows)
    kw = dict(out_root=out, drafts=drafts, committed=committed, git=CLEAN)
    # the file as written: every row blank
    assert st.spotcount("t1", [pa, pb], **kw) == {"rows": n, "agree": 0, "disagree": 0, "blank": n,
                                                  "file": "spotread_counts.json"}
    # filled in: case and spaces do not matter; notes are free text (commas, quotes, a line break)
    verdicts = ["agree", " Agree ", "DISAGREE", "", "disagree ", "agree"] * (n // 6) + ["agree"] * (n % 6)
    write_csv(vfile, filled_verdicts(vfile, verdicts, {0: NOTE, 2: NOTE, 3: "a note on a blank row"}), crlf=True,
              bom=True)  # as a spreadsheet program may save it
    want = {"agree": sum(v.strip().lower() == "agree" for v in verdicts),
            "disagree": sum(v.strip().lower() == "disagree" for v in verdicts), "blank": verdicts.count("")}
    assert sum(want.values()) == n and all(want.values())
    res = st.spotcount("t1", [pb, pa], **kw, command="spotcount --run-id t1")
    assert res == {"rows": n, **want, "file": "spotread_counts.json"}
    path = committed / "t1" / "spotread_counts.json"
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["format"] == "bottomless-strategy-tag-spotcount-v1" and rec["run_id"] == "t1"
    assert (rec["spot_seed"], rec["spot_attempt_seed"]) == (st.SPOT_SEED, st.SPOT_ATTEMPT_SEED)
    assert (rec["spot_trajectories"], rec["spot_attempts"], rec["rows"]) == (50, 10, n)
    assert {k: rec[k] for k in want} == want
    assert rec["verdicts_sha256"] == hashlib.sha256(vfile.read_bytes()).hexdigest()
    assert rec["verdicts_path"] == vfile.name and rec["git_commit"] == "test" and rec["git_dirty_tracked"] is False
    assert rec["run_meta_sha256"] == hashlib.sha256((out / "t1" / "meta.json").read_bytes()).hexdigest()
    assert rec["run_meta_path"] == "meta.json"  # (outside the repository here: its name alone)
    assert rec["prereg_sha256"] == hashlib.sha256((REPO_ROOT / "PREREG.md").read_bytes()).hexdigest()
    assert "exploratory" in rec["role"] and [x["source_run"] for x in rec["packs"]] == ["ra", "rb"]
    assert sorted(x.name for x in path.parent.iterdir()) == ["spotread_counts.json"]
    text = path.read_text(encoding="utf-8")
    for word in ("SECRET-NOTE", "comma-zq", "quote-zq", "second-line-zq", "a note on", "agree,", "change 1", "+C =",
                 "la0", "lb0", '"primary"', "tags\""):
        assert word not in text, word  # no note, no row's content, no row id, no tag
    assert ":\\" not in text and "C:/" not in text and str(tmp_path.parent) not in text  # no absolute path


def test_spotcount_refuses_a_missing_unknown_or_duplicate_row_or_another_verdict(two_packs, tmp_path):
    pa, pb = two_packs
    out, drafts, committed = tmp_path / "tags", tmp_path / "drafts", tmp_path / "committed"
    rows = st.spot_rows([pa, pb])
    hand_run(out, "t1", [pa, pb], [st.Item(p, e, a) for p, e, a in rows])
    vfile = drafts / st.spotread("t1", [pa, pb], out_root=out, drafts=drafts)["verdicts"]
    kw = dict(out_root=out, drafts=drafts, committed=committed, git=CLEAN)
    good = filled_verdicts(vfile, ["agree"] * len(rows), {20: NOTE})  # (after the rows whose line numbers are read)
    head, body = good[0], good[1:]

    def refused(match, table, **over):
        write_csv(vfile, table)
        with pytest.raises(SystemExit, match=match) as e:
            st.spotcount("t1", [pa, pb], **{**kw, **over})
        assert "SECRET" not in str(e.value) and "maybe" not in str(e.value)  # no note or verdict text is printed
        assert not committed.exists()  # nothing was written

    refused(r"1 drawn row id\(s\) missing \(first: " + re.escape(body[5][0]), [head, *body[:5], *body[6:]])
    refused(r"1 row id\(s\) that are not drawn \(first at line 3\)", [head, body[0], ["ra/nosuch/a0001", "", "", "",
                                                                                     "agree", "SECRET"], *body[1:]])
    hidden = next(st.row_id(p, e, a) for p, e, _ in rows for a in e["attempts"] if a not in st.spot_attempts(p, e))
    refused(r"1 row id\(s\) that are not drawn", [*good, [hidden, "", "", "", "", ""]])  # a drawn loop's other attempt
    refused(r"1 duplicate row\(s\) \(first at line 4\)", [head, body[0], body[1], body[1], *body[2:]])
    refused(r"1 duplicate row\(s\)", [*good, [body[7][0], "", "", "", "agree", ""]])  # even with the same verdict
    for v in ("maybe", "agreed", "yes", "1"):
        refused(r"1 verdict\(s\) other than agree, disagree or empty \(first at line 4\)",
                [head, *body[:2], [*body[2][:4], v, "SECRET"], *body[3:]])
    refused("no single row_id and verdict column", [["id", "run", "loop_id", "attempt", "verdict", "note"], *body])
    refused(r"4 drawn row id\(s\) missing.*1 row id\(s\) that are not drawn.*1 duplicate.*1 verdict",
            [head, ["x", "", "", "", "", ""], body[2], body[2], [*body[3][:4], "maybe", ""], *body[6:]])
    write_csv(vfile, good)
    vfile.write_bytes(vfile.read_bytes() + "\u00e9".encode("latin-1"))
    with pytest.raises(SystemExit, match="not UTF-8"):
        st.spotcount("t1", [pa, pb], **kw)
    with pytest.raises(SystemExit, match="missing or unreadable"):
        st.spotcount("t1", [pa, pb], **kw, verdicts=tmp_path / "nowhere.csv")
    with pytest.raises(SystemExit, match="tagged other packs"):
        st.spotcount("t1", [pb], **kw)
    with pytest.raises(SystemExit, match="run id"):
        st.spotcount("../t1", [pa, pb], **kw)
    assert not committed.exists()
    # a blank line, and a line of empty fields, are no rows
    write_csv(vfile, [head, *body[:3], [], ["", " ", "", "", "", ""], *body[3:]])
    assert st.spotcount("t1", [pa, pb], **kw)["agree"] == len(rows)


def test_the_spot_read_commands(two_packs, tmp_path, monkeypatch, capsys):
    pa, pb = two_packs
    monkeypatch.setattr(st, "TAG_RAW", tmp_path / "tags")
    monkeypatch.setattr(st, "DRAFTS", tmp_path / "drafts")
    monkeypatch.setattr(st, "COMMITTED", tmp_path / "committed")
    monkeypatch.setattr(common, "git_info", lambda: CLEAN)
    rows = st.spot_rows([pa, pb])
    hand_run(tmp_path / "tags", "t1", [pa, pb], [st.Item(p, e, a) for p, e, a in rows])
    packs = ["--pack", str(pa.path), "--pack", str(pb.path)]
    capsys.readouterr()
    assert st.main(["spotread", "--run-id", "t1", *packs]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["attempts"] == len(rows) and res["verdicts_file"] == "written"
    vfile = tmp_path / "drafts" / res["verdicts"]
    write_csv(vfile, filled_verdicts(vfile, ["disagree", "agree", "Agree"], {0: NOTE}))
    assert st.main(["spotcount", "--run-id", "t1", *packs]) == 0
    printed = capsys.readouterr().out
    assert printed == f"rows: {len(rows)}\nagree: 2\ndisagree: 1\nblank: {len(rows) - 3}\n"
    rec = json.loads((tmp_path / "committed" / "t1" / "spotread_counts.json").read_text(encoding="utf-8"))
    assert rec["command"] == f"spotcount --run-id t1 --pack {pa.path.name} --pack {pb.path.name}"
    other = tmp_path / "elsewhere.csv"
    other.write_bytes(vfile.read_bytes())
    assert st.main(["spotcount", "--run-id", "t1", *packs, "--verdicts", str(other)]) == 0
    assert capsys.readouterr().out == printed
    rec = json.loads((tmp_path / "committed" / "t1" / "spotread_counts.json").read_text(encoding="utf-8"))
    assert rec["verdicts_path"] == "elsewhere.csv" and rec["command"].endswith("--verdicts elsewhere.csv")
    assert "SECRET" not in json.dumps(rec)


def test_a_285h_spec_is_read_as_any_other(kit, roots, tmp_path):
    """The grid's loops ran on the 285H: their specs carry its machine fields."""
    d = loop_dirs(roots)[0]
    spec = next(s for s in kit.specs if s.loop_id == d.name)
    stored = records.read_json(d / "spec.json")
    pinned = st.config.LoopSpec.from_json(stored)
    (d / "spec.json").write_text(json.dumps(h285_spec(pinned).to_json()), encoding="utf-8")
    p = made(kit, roots, tmp_path / "pk")
    assert {e["loop_id"] for e in p.loops} == {s.loop_id for s in kit.specs} and spec.loop_id == d.name
