r"""analysis/disk_links.py, the controls' archive links and their presence check (results/decisions.md, 2026-11-09
(afternoon), items 1(c) and 2).

Every link and guard test builds its own raw root, drive folder and registry folder under tmp_path, all on this
machine's one volume, so the volume check (``check_volumes``) and the junctions' target base (``junction_base``) are
replaced through the module-level hooks, except where a test uses the real ones: the real volume check refuses the
raw volume, and one test makes real ``mklink /J`` junctions to the volume GUID path of C: itself. The git check
(``_committed``) is replaced by a stand-in that knows which bytes of the test's registry folder the test "committed"
(any other path counts as committed; plan's own input check is tested with the real hook), the expected registries
(``EXPECTED_RUNS``) by the test's own runs, and the drive's free space (``_free_bytes``) by a figure. Junctions are
always made with the real ``mklink /J`` and removed with ``os.rmdir`` (which removes the link only). The registries
come from the real ``plan`` on a copy of the committed m2-c5-mixes.json. The CPU slot folder is replaced as in
tests/test_disk_archive.py.
"""

from __future__ import annotations

import ast
import hashlib
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("_winapi")  # Windows only: off Windows the whole module is skipped at collection

from analysis import disk_archive as da  # noqa: E402
from analysis import disk_links as dl  # noqa: E402
from bottomless.seeds import REPO_ROOT  # noqa: E402
from harness import config as hc  # noqa: E402
from harness import records  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="the links are made on Windows (the 285H)")

REAL_CHECK_VOLUMES = dl.check_volumes
REAL_JUNCTION_BASE = dl.junction_base
REAL_COMMITTED = dl._committed
REAL_EXPECTED_RUNS = dl.EXPECTED_RUNS
RUN = "t-run"
DEST = "<DEST>"  # replaced by the kit's drive folder in the argument tests
CFG_SRC = REPO_ROOT / "harness/configs/m2-c5-mixes.json"
FAIL_RE = re.compile(r"^FAIL: (" + "|".join(re.escape(r) for r in dl.FAIL_RULES)
                     + r"|error [A-Za-z_][A-Za-z0-9_]*)$")
CONTROL_RUNS = {  # run id: (plan arguments, loops expected)
    "m2-controls": (["--config", "harness/configs/m2-controls.json",
                     "--started-file", "harness/configs/m2-controls-session1.txt",
                     "--started-file", "harness/configs/m2-controls-session2.txt"], 952),
    "m2-controls-c3r-2k-20k": (["--config", "harness/configs/m2-controls-c3r-2k-20k.json"], 240),
    "m2-c5-f0f3": (["--config", "harness/configs/m2-c5-f0f3.json",
                    "--only-file", "harness/configs/m2-c5-f0f3-f3.txt"], 120),
    "m2-c5-mixes": (["--config", "harness/configs/m2-c5-mixes.json"], 24),
}


@pytest.fixture(autouse=True)
def _own_fallback_log(tmp_path, monkeypatch):
    """plan's log (and link's or guard's without a raw root) goes to tmp_path, never to the system temp folder."""
    monkeypatch.setattr(dl, "FALLBACK_LOG_DIR", tmp_path / "fallback-log")
    (tmp_path / "fallback-log").mkdir()


def check_contract(code: int, out: str, err: str) -> list[str]:
    """Exactly one line from the fixed set, nothing on stderr, exit 0 exactly for ok."""
    assert err == ""
    lines = out.splitlines()
    assert out.endswith("\n") and len(lines) == 1, out
    assert lines[0] in dl.OK_LINES or FAIL_RE.match(lines[0]), lines[0]
    assert code == (0 if lines[0].startswith("ok: ") else 1)
    return lines


def runbook(run: str, k: int, cfg_rel: str) -> list[str]:
    """The four runbook lines a part file's header must give (guard, link --part, guard --part, the runner)."""
    cli, dest = "uv run python -m analysis.disk_links", "<the drive's archive folder>"
    return [f"#   1. {cli} guard --dest {dest} --run {run}",
            f"#   2. {cli} link --dest {dest} --run {run} --part {k}",
            f"#   3. {cli} guard --dest {dest} --run {run} --part {k}",
            f"#   4. the runner, with --config {cfg_rel} --run-id {run}",
            f"#      --only-file harness/configs/disk-links/{run}-part{k}.txt"]


def header_steps(text: str) -> list[str]:
    return [x for x in text.splitlines() if x.startswith("#   ")]


def tree(root: Path, skip: tuple[str, ...] = ()) -> dict[str, tuple]:
    """Every entry under ``root``, never following a link: folders, links (with their target) and files (sha256)."""
    out = {}

    def walk(d: Path, rel: str) -> None:
        with os.scandir(d) as it:
            for e in it:
                r = f"{rel}/{e.name}" if rel else e.name
                if r.startswith(skip):
                    continue
                st = e.stat(follow_symlinks=False)
                if e.is_symlink() or e.is_junction() or st.st_file_attributes & 0x400:
                    out[r] = ("link", dl._norm(os.readlink(e.path)))
                elif e.is_dir(follow_symlinks=False):
                    out[r] = ("dir",)
                    walk(Path(e.path), r)
                else:
                    out[r] = ("file", hashlib.sha256(Path(e.path).read_bytes()).hexdigest())

    walk(Path(root), "")
    return out


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class FakeGit:
    """``_committed`` for the tests: a file of the test's registry folder is committed when the test committed
    exactly those bytes; any other path (plan's inputs) counts as committed."""

    def __init__(self, reg: Path):
        self.reg, self.blobs = Path(reg), {}

    @staticmethod
    def key(p: Path) -> str:
        return os.path.normcase(str(Path(p).resolve()))

    def commit(self, *paths: Path) -> None:
        for p in paths:
            self.blobs[self.key(p)] = _sha(p)

    def commit_folder(self) -> None:
        self.commit(*(p for p in self.reg.iterdir() if p.is_file()))

    def __call__(self, paths) -> bool:
        for p in paths:
            p = Path(p)
            if os.path.normcase(str(p.resolve().parent)) != self.key(self.reg):
                continue
            if not p.is_file() or self.blobs.get(self.key(p)) != _sha(p):
                return False
        return True


class Kit:
    def __init__(self, tmp_path: Path, monkeypatch, capsys):
        self.root, self.capsys, self.mp = tmp_path, capsys, monkeypatch
        self.raw = tmp_path / "raw"
        (self.raw / "loops").mkdir(parents=True)
        self.dest = tmp_path / "dest"
        self.dest.mkdir()
        self.vu = str(uuid.uuid4())
        (self.dest / da.MARKER).write_text(json.dumps({"volume_uuid": self.vu, "created_utc": "t",
                                                        "purpose": da.PURPOSE}), encoding="utf-8")
        self.reg = tmp_path / "reg"
        self.junctions: list[Path] = []
        self.git = FakeGit(self.reg)
        monkeypatch.setattr(dl, "REGISTRY_DIR", self.reg)
        monkeypatch.setattr(dl, "DEFAULT_RAW", self.raw)
        monkeypatch.setattr(dl, "check_volumes", lambda dest, raw: None)
        monkeypatch.setattr(dl, "junction_base", lambda dest: str(Path(dest).absolute()))
        monkeypatch.setattr(dl, "_committed", self.git)
        monkeypatch.setattr(dl, "_free_bytes", lambda p: 10 ** 15)
        self.expect(RUN)
        monkeypatch.setattr(da, "SLOTS_ROOT", tmp_path / "slots")
        cfg_dir = tmp_path / "cfg"
        cfg_dir.mkdir()
        self.cfg = cfg_dir / "m2-c5-mixes.json"
        shutil.copyfile(CFG_SRC, self.cfg)
        self.loops = [s.loop_id for s in hc.load_config(self.cfg).loops][:4]
        self.sel = cfg_dir / "sel.txt"
        self.sel.write_text("# four loops\n" + "\n".join(self.loops) + "\n", encoding="utf-8")
        self.sel2 = cfg_dir / "sel2.txt"
        self.sel2.write_text("\n".join(self.loops[:2]) + "\n", encoding="utf-8")
        assert self.plan(RUN) == [dl.OK_PLAN]  # 2 parts of 2 loops (about 0.14 GB each, cap 0.3 GB)

    def expect(self, *runs: str) -> None:
        self.mp.setattr(dl, "EXPECTED_RUNS", tuple(runs))

    def cli(self, *argv: str) -> list[str]:
        code = dl.main(list(argv))
        got = self.capsys.readouterr()
        return check_contract(code, got.out, got.err)

    def plan(self, run: str, *extra: str, sel: Path | None = None, cap: str = "0.3", commit: bool = True) -> list[str]:
        out = self.cli("plan", "--run", run, "--config", str(self.cfg), "--only-file", str(sel or self.sel),
                       "--max-part-gb", cap, *extra)
        if commit and out == [dl.OK_PLAN]:
            self.git.commit_folder()
        return out

    def link(self, part: int, run: str = RUN) -> str:
        return self.cli("link", "--dest", str(self.dest), "--run", run, "--part", str(part), "--raw", str(self.raw))[0]

    def link_all(self, run: str = RUN) -> None:
        reg = json.loads((self.reg / f"{run}.json").read_text(encoding="utf-8"))
        for p in reg["parts"]:
            assert self.link(p["part"], run) == dl.OK_LINK

    def guard(self, *extra: str, run: str | None = RUN) -> str:
        sel = ["--run", run] if run is not None else []
        return self.cli("guard", "--dest", str(self.dest), *sel, "--raw", str(self.raw), *extra)[0]

    def c(self, loop: str, run: str = RUN) -> Path:
        return self.raw / "loops" / run / "loops" / loop

    def d(self, loop: str, run: str = RUN) -> Path:
        return self.dest / "live" / run / "loops" / loop

    def record(self, run: str = RUN) -> Path:
        return self.raw / "archive" / f"disk_links-{run}-started.json"

    def started(self, loop: str, run: str = RUN) -> Path:
        """A loop that started on C:: a real folder with spec.json."""
        p = self.c(loop, run)
        p.mkdir(parents=True)
        (p / "spec.json").write_text("{}", encoding="utf-8")
        (p / "proposals.jsonl").write_text("{}\n", encoding="utf-8")
        return p

    def junction(self, link: Path, target: Path) -> None:
        target.mkdir(parents=True, exist_ok=True)
        link.parent.mkdir(parents=True, exist_ok=True)
        dl.make_junction(link, str(target))
        self.junctions.append(link)
        assert os.path.isjunction(link)

    def live(self, loop: str, run: str = RUN, vu: str | None = None) -> dict:
        return {"run_id": run, "loop_id": loop, "volume_uuid": self.vu if vu is None else vu}

    def snapshot(self) -> dict:
        """The whole tree, the started records included; only the archive folder itself and the log are left out
        (a refusal with a detail logs)."""
        t = tree(self.root)
        t.pop("raw/archive", None)
        t.pop(f"raw/archive/{dl.LOG}", None)
        return t

    def cleanup(self) -> None:
        loops = self.raw / "loops"
        found = list(self.junctions)
        if loops.is_dir() and not os.path.isjunction(loops):
            for run in os.scandir(loops):
                if run.is_junction():
                    found.append(Path(run.path))
                    continue
                inner = Path(run.path) / "loops"
                if run.is_dir(follow_symlinks=False) and inner.is_dir() and not os.path.isjunction(inner):
                    found += [Path(e.path) for e in os.scandir(inner) if e.is_junction() or e.is_symlink()]
        for j in reversed(found):
            if os.path.lexists(j) and (os.path.isjunction(j) or os.path.islink(j)):
                os.rmdir(j)  # removes the link only, never its target's contents


@pytest.fixture
def kit(tmp_path, monkeypatch, capsys):
    k = Kit(tmp_path, monkeypatch, capsys)
    try:
        yield k
    finally:
        k.cleanup()


@pytest.fixture
def linked(kit):
    kit.link_all()
    assert kit.guard() == dl.OK_GUARD
    return kit


# plan ---------------------------------------------------------------------------------------------------------------
def test_plan_of_the_four_control_runs_reproduces_the_committed_registries(tmp_path, monkeypatch, capsys):
    """The committed registries and part lists are exactly what plan writes from the committed configs and session
    lists, with the counts the configs give independently, and each part's header gives its runbook."""
    assert REAL_EXPECTED_RUNS == tuple(CONTROL_RUNS)
    out = tmp_path / "reg"  # its own folder (tmp_path also holds the fallback log folder)
    monkeypatch.setattr(dl, "REGISTRY_DIR", out)
    for run, (args, n) in CONTROL_RUNS.items():
        code = dl.main(["plan", "--run", run, *args])
        got = capsys.readouterr()
        assert check_contract(code, got.out, got.err) == [dl.OK_PLAN], run
        reg = json.loads((out / f"{run}.json").read_text(encoding="utf-8"))
        # the count, re-derived from the config and the lists alone, in the runner's order (RunConfig.select)
        a = dict(zip(args[::2], args[1::2]))
        cfg = hc.load_config(REPO_ROOT / a["--config"])
        sel = hc.read_selection(REPO_ROOT / a["--only-file"]) if "--only-file" in a else None
        started = set()
        for i, x in enumerate(args):
            if x == "--started-file":
                started |= set(hc.read_selection(REPO_ROOT / args[i + 1]))
        want = [s.loop_id for s in cfg.select(sel) if s.loop_id not in started]
        assert len(want) == n == reg["n_loops"] == len(reg["loops"]), run
        assert [e["loop_id"] for e in reg["loops"]] == want
        assert all(e["target"] == f"live/{run}/loops/{e['loop_id']}" for e in reg["loops"])
        parts = [hc.read_selection(out / p["file"]) for p in reg["parts"]]
        assert list(itertools.chain(*parts)) == want  # contiguous, every loop once
        assert all(p["projected_bytes"] <= 100e9 for p in reg["parts"])
        assert sum(p["projected_bytes"] for p in reg["parts"]) == reg["projected_bytes_total"]
        for p in reg["parts"]:
            text = (out / p["file"]).read_text(encoding="utf-8")
            assert header_steps(text) == runbook(run, p["part"], a["--config"]), (run, p["part"])
            assert "Do not run parts of different control runs at once" in text
    committed = REPO_ROOT / "harness/configs/disk-links"
    names = sorted(p.name for p in out.iterdir())
    assert names == sorted(p.name for p in committed.iterdir())
    for name in names:
        assert (out / name).read_bytes() == (committed / name).read_bytes(), name
    assert {r: json.loads((out / f"{r}.json").read_text(encoding="utf-8"))["n_loops"]
            for r in CONTROL_RUNS} == {r: n for r, (_, n) in CONTROL_RUNS.items()}


def test_the_projection_is_the_runners_own(tmp_path):
    from harness import runner

    assert dl.FLOOR_GB == runner.DISK_FLOOR_GB and dl.RUN_ID_RE.pattern == runner.RUN_ID_RE.pattern
    cfg = hc.load_config(REPO_ROOT / "harness/configs/m2-controls.json")
    data = runner.CardData(key=b"")
    reg = json.loads((REPO_ROOT / "harness/configs/disk-links/m2-controls.json").read_text(encoding="utf-8"))
    by = {e["loop_id"]: e["projected_bytes"] for e in reg["loops"]}
    fake = SimpleNamespace(raw=tmp_path / "no-run")  # a loop with no records
    seen = set()
    for s in cfg.loops:
        if s.loop_id not in by or (s.n_val, s.proposer.kind) in seen:
            continue
        seen.add((s.n_val, s.proposer.kind))
        rem = runner.Session._remaining(fake, s)
        assert dl.fresh_remaining(s) == rem == (s.max_attempts + 1, s.K)
        want = runner.projected_bytes(s, *rem, data.layout, data.instance(s.instance_id).n_classes)
        assert by[s.loop_id] == want
    assert len(seen) >= 3
    assert not (tmp_path / "no-run").exists()


def _best_max(sizes: list[int], k: int) -> int:
    """The smallest possible largest part over every split into k contiguous parts (brute force)."""
    best = None
    for cuts in itertools.combinations(range(1, len(sizes)), k - 1):
        b = (0,) + cuts + (len(sizes),)
        m = max(sum(sizes[b[i]:b[i + 1]]) for i in range(k))
        best = m if best is None else min(best, m)
    return best


def test_split_is_contiguous_minimal_and_balanced():
    rng = random.Random(7)
    for _ in range(300):
        sizes = [rng.randint(1, 50) for _ in range(rng.randint(1, 9))]
        cap = rng.randint(max(sizes), sum(sizes) + 5)
        parts = dl.split(sizes, cap)
        assert list(itertools.chain(*parts)) == list(range(len(sizes)))
        k = len(parts)
        assert all(sum(sizes[i] for i in p) <= cap for p in parts)
        # no split into fewer contiguous parts fits the cap
        assert k == 1 or _best_max(sizes, k - 1) > cap
        assert max(sum(sizes[i] for i in p) for p in parts) == _best_max(sizes, k)
    with pytest.raises(dl.Fail) as e:
        dl.split([5, 11, 3], 10)
    assert e.value.rule == "part size"


def test_plan_writes_parts_under_the_cap_and_is_idempotent(kit):
    reg = json.loads((kit.reg / f"{RUN}.json").read_text(encoding="utf-8"))
    assert [p["n_loops"] for p in reg["parts"]] == [2, 2]
    assert [e["loop_id"] for e in reg["loops"]] == kit.loops
    before = tree(kit.reg)
    assert kit.plan(RUN) == [dl.OK_PLAN]
    assert tree(kit.reg) == before
    for k in (1, 2):
        text = (kit.reg / f"{RUN}-part{k}.txt").read_text(encoding="utf-8")
        assert header_steps(text) == runbook(RUN, k, str(kit.cfg.resolve()))
    assert hc.read_selection(kit.reg / f"{RUN}-part2.txt") == kit.loops[2:]


def test_plan_refusals_write_nothing(kit, monkeypatch, tmp_path):
    before = tree(kit.reg)
    bad = kit.root / "cfg/bad.txt"
    bad.write_text("main-no-such-loop\n", encoding="utf-8")
    assert kit.plan("x-run", "--started-file", str(bad)) == ["FAIL: selection"]
    assert kit.plan("x-run", sel=bad) == ["FAIL: selection"]
    every = kit.root / "cfg/every.txt"
    shutil.copyfile(kit.sel, every)
    assert kit.plan("x-run", "--started-file", str(every)) == ["FAIL: selection"]  # nothing left
    assert kit.plan("x-run", cap="0.1") == ["FAIL: part size"]
    assert kit.plan("bad run") == ["FAIL: arguments"]
    assert kit.plan("x-run", "--started-file", str(kit.sel), sel=kit.sel) == ["FAIL: inputs"]  # named twice
    assert kit.plan(RUN, cap="1") == ["FAIL: outputs"]  # the registry would change
    monkeypatch.setattr(dl, "_committed", REAL_COMMITTED)
    assert kit.plan("x-run") == ["FAIL: inputs"]  # not files of this checkout
    assert tree(kit.reg) == before
    assert not list(kit.reg.glob("x-run*"))


def test_a_stale_part_file_refuses(kit):
    assert kit.plan("s-run") == [dl.OK_PLAN]
    for name in ("s-run.json", "s-run-part1.txt"):
        (kit.reg / name).unlink()  # the test's own files (as if a person removed them)
    before = tree(kit.reg)
    assert kit.plan("s-run", cap="1") == ["FAIL: outputs"]  # s-run-part2.txt would be left stale
    assert tree(kit.reg) == before


def test_plan_refuses_paid_loops(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dl, "REGISTRY_DIR", tmp_path / "reg")
    code = dl.main(["plan", "--run", "m2-f1-grid", "--config", "harness/configs/m2-f1-grid.json",
                    "--only-file", "harness/configs/m2-f1-grid-draws-0-1.txt"])
    got = capsys.readouterr()
    assert check_contract(code, got.out, got.err) == ["FAIL: not controls"]
    assert not (tmp_path / "reg").exists()


# link ---------------------------------------------------------------------------------------------------------------
def test_link_by_part_and_the_guard_before_and_after_each_part(kit):
    """link --part K makes only part K's junctions; the guard without --part passes while a part is not yet linked,
    and --part K passes only once part K is linked."""
    p1, p2 = kit.loops[:2], kit.loops[2:]
    assert kit.guard() == dl.OK_GUARD  # nothing linked yet: no loop has a path, and no part is linked
    assert kit.guard("--part", "1") == kit.guard("--part", "2") == "FAIL: missing"
    assert kit.guard("--all", run=None) == dl.OK_GUARD_ALL
    before = kit.snapshot()
    assert kit.link(1) == dl.OK_LINK
    after = kit.snapshot()
    assert {k: after[k] for k in before} == before  # nothing removed or changed
    assert set(after) - set(before) == (
        {f"raw/loops/{RUN}", f"raw/loops/{RUN}/loops", f"raw/archive/disk_links-{RUN}-started.json",
         "dest/live", f"dest/live/{RUN}", f"dest/live/{RUN}/loops"}
        | {f"raw/loops/{RUN}/loops/{x}" for x in p1} | {f"dest/live/{RUN}/loops/{x}" for x in p1}
        | {f"dest/live/{RUN}/loops/{x}/LIVE.json" for x in p1})
    for x in p1:
        assert os.path.isjunction(kit.c(x)) and dl._norm(os.readlink(kit.c(x))) == dl._norm(str(kit.d(x)))
        assert json.loads((kit.d(x) / "LIVE.json").read_text(encoding="utf-8")) == kit.live(x)
        assert sorted(os.listdir(kit.c(x))) == ["LIVE.json"]  # Loop.run starts in this folder
    assert not any(os.path.lexists(kit.c(x)) or os.path.lexists(kit.d(x)) for x in p2)  # part 2 not made
    rec = json.loads(kit.record().read_text(encoding="utf-8"))
    assert set(rec) == set(dl.STARTED_KEYS) and (rec["version"], rec["run_id"], rec["started"]) == (1, RUN, [])
    assert kit.guard() == kit.guard("--part", "1") == dl.OK_GUARD
    assert kit.guard("--part", "2") == "FAIL: missing"
    assert kit.guard("--all", run=None) == dl.OK_GUARD_ALL
    assert kit.link(2) == dl.OK_LINK
    assert all(os.path.isjunction(kit.c(x)) for x in kit.loops)
    assert kit.guard() == kit.guard("--part", "1") == kit.guard("--part", "2") == dl.OK_GUARD
    assert kit.guard("--all", run=None) == dl.OK_GUARD_ALL
    log = kit.raw / "archive" / dl.LOG
    logged = log.read_text(encoding="utf-8")
    entries = logged.split("--- ")[1:]
    assert len(entries) == 3 and all(x.split("\n")[1] == "FAIL: missing" for x in entries)  # the refusals only
    done = kit.snapshot()
    assert kit.link(1) == kit.link(2) == dl.OK_LINK  # idempotent: nothing changes
    assert kit.snapshot() == done
    assert log.read_text(encoding="utf-8") == logged  # an ok run logs nothing


def test_a_loop_started_on_c_before_the_first_link_is_recorded_once(kit):
    started = kit.started(kit.loops[3])  # a loop of part 2, started on C: before any link
    assert kit.guard() == dl.OK_GUARD  # before the run's first link, a real folder with spec.json passes
    assert kit.link(1) == dl.OK_LINK
    body = kit.record().read_bytes()
    assert json.loads(body)["started"] == [kit.loops[3]]  # the whole run's real folders, at the first link
    assert kit.guard() == dl.OK_GUARD
    before = kit.snapshot()
    assert kit.link(2) == dl.OK_LINK
    after = kit.snapshot()
    assert {k: after[k] for k in before} == before  # nothing removed or changed, the record included
    assert os.path.isjunction(kit.c(kit.loops[2]))
    assert not os.path.isjunction(started) and not os.path.lexists(kit.d(kit.loops[3]))
    assert sorted(os.listdir(started)) == ["proposals.jsonl", "spec.json"]
    assert kit.guard("--part", "2") == kit.guard() == dl.OK_GUARD
    assert kit.record().read_bytes() == body  # read by later links, never rewritten
    with pytest.raises(dl.Fail) as e:  # created with O_EXCL: a second write refuses and changes nothing
        dl._write_started(kit.raw, RUN, [])
    assert e.value.rule == "live runner" and kit.record().read_bytes() == body
    os.rename(started / "spec.json", kit.root / "spec.json")  # a recorded loop without spec.json
    assert kit.guard() == "FAIL: replaced"
    os.rename(kit.root / "spec.json", started / "spec.json")
    # the record lost after linking: no real folder passes, and link writes no new record
    os.rename(kit.record(), kit.root / "record.json")
    assert kit.guard() == kit.guard("--part", "2") == "FAIL: unlinked start"
    before = kit.snapshot()
    assert kit.link(2) == "FAIL: unlinked start"
    assert kit.snapshot() == before and not kit.record().exists()


def test_a_started_record_found_is_read_and_never_rewritten(kit):
    kit.started(kit.loops[3])
    (kit.raw / "archive").mkdir()
    rec = {"version": 1, "run_id": RUN, "started": [], "written_utc": "t"}
    kit.record().write_text(json.dumps(rec), encoding="utf-8")
    assert kit.guard() == "FAIL: unlinked start"  # the record does not list the real folder
    before = kit.snapshot()
    assert kit.link(1) == "FAIL: unlinked start"
    assert kit.snapshot() == before  # nothing made, the record unchanged
    bad = [b"{", json.dumps({**rec, "started": ["main-not-registered"]}).encode(),
           json.dumps({**rec, "run_id": "other-run"}).encode(), json.dumps({**rec, "version": True}).encode(),
           json.dumps({**rec, "extra": 1}).encode(), json.dumps({**rec, "started": [kit.loops[3]] * 2}).encode(),
           json.dumps([rec]).encode()]
    for body in bad:
        kit.record().write_bytes(body)
        before = kit.snapshot()
        assert kit.guard() == "FAIL: raw tree"
        assert kit.link(2) == "FAIL: raw tree"
        assert kit.snapshot() == before
    kit.record().unlink()  # the test's own file
    kit.record().mkdir()
    assert kit.guard() == kit.link(2) == "FAIL: raw tree"  # not a regular file
    kit.record().rmdir()
    kit.record().write_text(json.dumps({**rec, "started": [kit.loops[3]]}), encoding="utf-8")
    body = kit.record().read_bytes()
    assert kit.guard() == dl.OK_GUARD
    assert kit.link(2) == dl.OK_LINK
    assert kit.guard("--part", "2") == dl.OK_GUARD
    assert kit.record().read_bytes() == body


def test_a_skipped_link_is_caught_as_an_unlinked_start(kit):
    """After the run's first link, a part launched without its link starts its loops on C:; every guard and link
    then fails, and link makes nothing."""
    assert kit.link(1) == dl.OK_LINK
    kit.started(kit.loops[2])
    for args in ((), ("--part", "1"), ("--part", "2")):
        assert kit.guard(*args) == "FAIL: unlinked start"
    assert kit.guard("--all", run=None) == "FAIL: unlinked start"
    before = kit.snapshot()
    assert kit.link(2) == "FAIL: unlinked start"
    assert kit.link(1) == "FAIL: unlinked start"
    assert kit.snapshot() == before


def test_link_makes_the_run_folders_of_a_run_never_started(kit):
    assert not (kit.raw / "loops" / RUN).exists()
    assert kit.link(1) == dl.OK_LINK
    assert da._real_dir(kit.raw / "loops" / RUN) and da._real_dir(kit.raw / "loops" / RUN / "loops")
    assert all(os.path.isjunction(kit.c(x)) for x in kit.loops[:2])
    assert not any(os.path.lexists(kit.c(x)) for x in kit.loops[2:])


@pytest.mark.parametrize("step", ["folder", "live", "junction"])
def test_link_resumes_after_a_crash_at_each_step(kit, monkeypatch, step):
    real = dl.make_junction
    calls = []

    def crash(link, target):
        calls.append(link)
        if len(calls) == 2:  # the second loop: its drive folder and LIVE.json are made, its junction is not
            if step == "folder":  # the hook's base is the plain path, so the target is the drive folder
                os.remove(Path(target) / "LIVE.json")
            elif step == "junction":
                real(link, target)
            raise RuntimeError("crash")
        real(link, target)

    monkeypatch.setattr(dl, "make_junction", crash)
    assert kit.link(1) == "FAIL: error RuntimeError"
    assert os.path.isjunction(kit.c(kit.loops[0])) and not os.path.lexists(kit.c(kit.loops[2]))
    assert os.path.isjunction(kit.c(kit.loops[1])) == (step == "junction")
    if step != "junction":
        assert kit.guard() == "FAIL: missing"  # part 1 is linked, one of its loops has no path
    monkeypatch.setattr(dl, "make_junction", real)
    assert kit.link(1) == dl.OK_LINK
    assert kit.guard("--part", "1") == dl.OK_GUARD
    assert kit.link(2) == dl.OK_LINK
    assert kit.guard() == dl.OK_GUARD
    assert all(json.loads((kit.d(x) / "LIVE.json").read_text(encoding="utf-8")) == kit.live(x) for x in kit.loops)


def test_link_refuses_before_making_anything(kit, monkeypatch):
    def refuses(rule: str, part: int = 2) -> None:
        before = kit.snapshot()
        assert kit.link(part) == f"FAIL: {rule}"
        assert kit.snapshot() == before
        assert not kit.record().exists()  # not even the started record

    # the last loop's drive folder holds other files (no LIVE.json): checked before the first loop is made
    kit.d(kit.loops[3]).mkdir(parents=True)
    (kit.d(kit.loops[3]) / "proposals.jsonl").write_text("{}\n", encoding="utf-8")
    refuses("dest tree")
    refuses("missing", part=1)  # part 2 has a drive folder, so it counts as linked, and its loops have no path
    os.remove(kit.d(kit.loops[3]) / "proposals.jsonl")
    (kit.d(kit.loops[3]) / "LIVE.json").write_text(json.dumps(kit.live(kit.loops[2])), encoding="utf-8")
    refuses("live marker")  # a resumed folder's LIVE.json names another loop
    os.remove(kit.d(kit.loops[3]) / "LIVE.json")
    # a loop that started on C: while the drive already holds its folder
    kit.started(kit.loops[3])
    refuses("replaced")
    os.remove(kit.c(kit.loops[3]) / "spec.json")
    os.remove(kit.c(kit.loops[3]) / "proposals.jsonl")
    os.rmdir(kit.c(kit.loops[3]))
    # a live runner (a run.lock this process holds)
    lock = kit.raw / "loops/other/run.lock"
    assert records.take_lock(lock, purpose="test")
    try:
        refuses("live runner")
    finally:
        records.release_lock(lock)
    # a path cmd would interpret or split on, the three delimiters included
    for ch in ("&", ";", ",", "="):
        monkeypatch.setattr(dl, "junction_base", lambda dest, ch=ch: str(dest) + ch + "x")
        refuses("unsafe path")
    monkeypatch.setattr(dl, "junction_base", lambda dest: str(Path(dest).absolute()))
    # the volume, the marker, the registry, the part, the raw root
    monkeypatch.setattr(dl, "check_volumes", REAL_CHECK_VOLUMES)
    refuses("same volume")
    monkeypatch.setattr(dl, "check_volumes", lambda dest, raw: None)
    marker = (kit.dest / da.MARKER).read_bytes()
    (kit.dest / da.MARKER).write_text("{}", encoding="utf-8")
    refuses("marker")
    (kit.dest / da.MARKER).write_bytes(marker)
    refuses("arguments", part=3)
    assert kit.link(1, "no-registry") == "FAIL: registry"
    assert kit.cli("link", "--dest", str(kit.dest), "--run", RUN, "--part", "1", "--raw", str(kit.root / "no-raw")) \
        == ["FAIL: raw tree"]
    assert not (kit.root / "no-raw").exists()
    assert kit.link(2) == dl.OK_LINK  # and with every cause gone, it links
    assert kit.link(1) == dl.OK_LINK


def test_an_existing_wrong_junction_is_never_recreated(kit):
    other = kit.root / "elsewhere"
    kit.junction(kit.c(kit.loops[2]), other)
    (other / "LIVE.json").write_text(json.dumps(kit.live(kit.loops[2])), encoding="utf-8")
    before = kit.snapshot()
    assert kit.link(2) == "FAIL: wrong target"
    assert kit.link(1) == "FAIL: wrong target"  # another part's wrong junction refuses too
    assert kit.snapshot() == before
    assert dl._norm(os.readlink(kit.c(kit.loops[2]))) == dl._norm(str(other))


def test_a_loop_style_start_through_the_junction_writes_on_the_drive(linked):
    """Loop.run's first steps (harness/loop.py): mkdir(exist_ok), lock.json, spec.json through the loop's tmp,
    proposals.jsonl, all through the junction, land in the drive folder."""
    kit, loop = linked, linked.loops[0]
    d = kit.c(loop)
    d.mkdir(parents=True, exist_ok=True)
    lock = d / "lock.json"
    assert records.take_lock(lock, purpose="loop", run_id=RUN, loop_id=loop)
    assert not (d / "spec.json").exists()
    records.write_json(d / "spec.json", {"loop_id": loop}, d / "tmp")
    records.open_jsonl(d / "proposals.jsonl")
    records.append_jsonl(d / "proposals.jsonl", {"a": 0, "status": "valid"})
    records.close_jsonl(d / "proposals.jsonl")
    assert records.release_lock(lock)
    t = kit.d(loop)
    assert json.loads((t / "spec.json").read_text(encoding="utf-8")) == {"loop_id": loop}
    assert records.read_jsonl(t / "proposals.jsonl") == [{"a": 0, "status": "valid"}]
    assert (t / "tmp").is_dir() and not (t / "lock.json").exists()
    assert os.path.isjunction(d) and not any(p.is_file() for p in (kit.raw / "loops" / RUN).iterdir())
    assert kit.guard() == dl.OK_GUARD  # a drive folder with records still checks


def test_real_mklink_to_the_volume_guid_path(kit, monkeypatch):
    """The real target base: the GUID path of C: itself (the N100 has one volume; the volume check is replaced)."""
    monkeypatch.setattr(dl, "junction_base", REAL_JUNCTION_BASE)
    base = REAL_JUNCTION_BASE(kit.dest)
    assert base.startswith("\\\\?\\Volume{") and base.casefold().endswith("\\dest")
    kit.link_all()
    for loop in kit.loops:
        got = os.readlink(kit.c(loop))
        assert got.startswith("\\\\?\\Volume{") and dl._norm(got) == dl._norm(f"{base}\\live\\{RUN}\\loops\\{loop}")
    d = kit.c(kit.loops[0])
    d.mkdir(parents=True, exist_ok=True)
    records.write_json(d / "spec.json", {"x": 1}, d / "tmp")
    assert (kit.d(kit.loops[0]) / "spec.json").is_file()
    assert kit.guard() == kit.guard("--part", "2") == dl.OK_GUARD
    # a junction made by drive letter to the right folder is not the recorded GUID target
    os.rmdir(kit.c(kit.loops[1]))
    kit.junction(kit.c(kit.loops[1]), kit.d(kit.loops[1]))
    assert kit.guard() == "FAIL: wrong target"


def test_mklink_paths_with_spaces_unsafe_characters_and_failure(tmp_path):
    target = tmp_path / "a folder" / "t"
    target.mkdir(parents=True)
    link = tmp_path / "b folder" / "j"
    link.parent.mkdir()
    dl.make_junction(link, str(target))
    try:
        assert os.path.isjunction(link) and dl._norm(os.readlink(link)) == dl._norm(str(target))
        (link / "x").write_text("y", encoding="utf-8")
        assert (target / "x").read_text(encoding="utf-8") == "y"
    finally:
        os.rmdir(link)
    assert (target / "x").exists()
    for bad in ("&echo", "|x", ">x", "^x", "%x%", '"x', "!x", ",x", ";x", "=x"):
        for lk, tg in ((tmp_path / "c", str(target) + bad), (tmp_path / ("c" + bad), str(target))):
            with pytest.raises(dl.Fail) as e:
                dl.make_junction(lk, tg)
            assert e.value.rule == "unsafe path"
            assert not os.path.lexists(lk)
    with pytest.raises(dl.Fail) as e:  # onto an existing folder: mklink refuses, nothing is replaced
        dl.make_junction(target, str(tmp_path))
    assert e.value.rule == "link" and (target / "x").exists() and not os.path.isjunction(target)


def test_target_normalisation():
    assert dl._norm("\\\\?\\C:\\a\\B\\") == dl._norm("c:/a/b") == "c:\\a\\b"
    assert dl._norm("\\??\\Volume{X}\\a") == dl._norm("\\\\?\\volume{x}\\A") == "\\\\?\\volume{x}\\a"
    assert dl._norm("\\\\?\\Volume{X}\\a") != dl._norm("C:\\a")
    assert dl._target("\\\\?\\Volume{X}\\arch\\", "r", "l") == "\\\\?\\Volume{X}\\arch\\live\\r\\loops\\l"


# guard --------------------------------------------------------------------------------------------------------------
def _dangling(kit):
    os.rename(kit.d(kit.loops[0]), kit.root / "moved")


def _wrong_target(kit):
    os.rmdir(kit.c(kit.loops[0]))
    other = kit.root / "other"
    kit.junction(kit.c(kit.loops[0]), other)
    (other / "LIVE.json").write_text(json.dumps(kit.live(kit.loops[0])), encoding="utf-8")


def _no_live(kit):
    os.remove(kit.d(kit.loops[0]) / "LIVE.json")


def _live_names(**kw):
    def f(kit):
        rec = {**kit.live(kit.loops[0]), **kw}
        (kit.d(kit.loops[0]) / "LIVE.json").write_text(json.dumps(rec), encoding="utf-8")
    return f


def _other_volume_uuid(kit):
    rec = json.loads((kit.dest / da.MARKER).read_text(encoding="utf-8"))
    rec["volume_uuid"] = str(uuid.uuid4())
    (kit.dest / da.MARKER).write_text(json.dumps(rec), encoding="utf-8")


def _unregistered(kit):
    kit.junction(kit.c("main-extra-loop"), kit.root / "x")


def _unregistered_symlink(kit):
    try:
        os.symlink(kit.root / "dest", kit.c("main-extra-link"), target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot make symlinks")
    kit.junctions.append(kit.c("main-extra-link"))


def _replaced_empty(kit):
    os.rmdir(kit.c(kit.loops[0]))
    os.mkdir(kit.c(kit.loops[0]))


def _replaced_started(kit):
    os.rmdir(kit.c(kit.loops[0]))
    kit.started(kit.loops[0])


def _unlinked_start(kit):
    """The junction and its empty drive folder gone, and the loop started on C: (a part run without its link)."""
    os.rmdir(kit.c(kit.loops[0]))
    os.rename(kit.d(kit.loops[0]), kit.root / "moved")
    kit.started(kit.loops[0])


def _bad_record(kit):
    kit.record().write_text("{", encoding="utf-8")


def _removed(kit):
    os.rmdir(kit.c(kit.loops[0]))


def _no_dest(kit):
    os.rename(kit.dest, kit.root / "dest-gone")


def _bad_marker(kit):
    (kit.dest / da.MARKER).write_text("{not json", encoding="utf-8")


def _stray_drive_folder(kit):
    (kit.dest / "live" / RUN / "loops" / "main-not-registered").mkdir()


def _part_file_edited(kit):
    p = kit.reg / f"{RUN}-part1.txt"
    p.write_text(p.read_text(encoding="utf-8").replace(kit.loops[0], kit.loops[0] + "x"), encoding="utf-8")


def _config_edited(kit):
    kit.cfg.write_bytes(kit.cfg.read_bytes() + b" ")


def _run_folder_is_a_junction(kit):
    run = kit.raw / "loops" / RUN
    os.rename(run, kit.raw / "loops" / "elsewhere")
    kit.junction(run, kit.raw / "loops" / "elsewhere")


def _symlinked_loop(kit):
    os.rmdir(kit.c(kit.loops[0]))
    try:
        os.symlink(kit.d(kit.loops[0]), kit.c(kit.loops[0]), target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot make symlinks")
    kit.junctions.append(kit.c(kit.loops[0]))


def _file_in_place(kit):
    os.rmdir(kit.c(kit.loops[0]))
    kit.c(kit.loops[0]).write_bytes(b"x")


GUARD_FAILS = [
    ("dangling", _dangling, "dangling"),
    ("wrong target", _wrong_target, "wrong target"),
    ("missing LIVE.json", _no_live, "live marker"),
    ("LIVE.json names another loop", _live_names(loop_id="main-other"), "live marker"),
    ("LIVE.json names another run", _live_names(run_id="other-run"), "live marker"),
    ("LIVE.json names another volume", _live_names(volume_uuid=str(uuid.uuid4())), "live marker"),
    ("LIVE.json with another key", _live_names(extra=1), "live marker"),
    ("VOLUME.json of another volume", _other_volume_uuid, "live marker"),
    ("unregistered junction", _unregistered, "unregistered junction"),
    ("unregistered symlink", _unregistered_symlink, "unregistered junction"),
    ("junction replaced by a real empty folder", _replaced_empty, "replaced"),
    ("junction replaced by a started loop", _replaced_started, "replaced"),
    ("loop started on C: without its link", _unlinked_start, "unlinked start"),
    ("started record malformed", _bad_record, "raw tree"),
    ("junction removed", _removed, "missing"),
    ("missing dest", _no_dest, "marker"),
    ("malformed VOLUME.json", _bad_marker, "marker"),
    ("stray drive folder", _stray_drive_folder, "dest tree"),
    ("part file edited", _part_file_edited, "registry"),
    ("config edited", _config_edited, "registry"),
    ("run folder is a junction", _run_folder_is_a_junction, "raw tree"),
    ("loop is a symlink", _symlinked_loop, "wrong target"),
    ("loop is a file", _file_in_place, "raw tree"),
]


@pytest.mark.parametrize("name,make,rule", GUARD_FAILS, ids=[g[0] for g in GUARD_FAILS])
def test_every_guard_failure_mode(linked, name, make, rule):
    kit = linked
    make(kit)
    before = kit.snapshot()
    assert kit.guard() == f"FAIL: {rule}"
    assert kit.guard("--part", "1") == f"FAIL: {rule}"
    assert kit.guard("--part", "2") == f"FAIL: {rule}"
    assert kit.snapshot() == before  # the guard changes nothing (beyond its log)
    log = kit.raw / "archive" / dl.LOG  # written only when there is a detail (as in disk_archive)
    if log.exists():
        assert log.read_text(encoding="utf-8").rsplit("\n--- ", 1)[-1].split("\n")[1] == f"FAIL: {rule}"


def test_wrong_device(linked, monkeypatch):
    kit, real = linked, dl._st_dev
    monkeypatch.setattr(dl, "_st_dev", lambda p: real(p) + (1 if os.path.isjunction(p) else 0))
    assert kit.guard() == "FAIL: wrong device"


def test_dest_space_counts_the_part_and_live_control_runners(linked, monkeypatch):
    kit = linked
    reg = json.loads((kit.reg / f"{RUN}.json").read_text(encoding="utf-8"))
    need = reg["parts"][1]["projected_bytes"] + int(30e9)
    free = {"bytes": need - 1}
    seen = []

    def free_bytes(p):
        seen.append(p)
        return free["bytes"]

    monkeypatch.setattr(dl, "_free_bytes", free_bytes)
    assert kit.guard("--part", "2") == "FAIL: dest space"
    assert kit.guard() == dl.OK_GUARD and kit.guard("--all", run=None) == dl.OK_GUARD_ALL  # no space check
    free["bytes"] = need
    assert kit.guard("--part", "2") == dl.OK_GUARD
    # a live runner of another registry run (a control part running at the same time) adds its projection
    assert kit.plan("t-two", sel=kit.sel2) == [dl.OK_PLAN]
    kit.expect(RUN, "t-two")
    me = records.self_identity()
    status = kit.raw / "loops" / "t-two" / "status.json"
    status.parent.mkdir(parents=True)

    def write_status(path: Path, rec) -> None:
        path.write_text(rec if isinstance(rec, str) else json.dumps(rec), encoding="utf-8")

    write_status(status, {"pid": me["pid"], "created": me["created"], "runner": {"projected_remaining_gb": 2.5}})
    assert kit.guard("--part", "2") == "FAIL: dest space"
    free["bytes"] = need + int(2.5e9)
    assert kit.guard("--part", "2") == dl.OK_GUARD
    # this run's own live runner counts too
    own = kit.raw / "loops" / RUN / "status.json"
    write_status(own, {"pid": me["pid"], "created": me["created"], "runner": {"projected_remaining_gb": 1.0}})
    assert kit.guard("--part", "2") == "FAIL: dest space"
    free["bytes"] = need + int(3.5e9)
    assert kit.guard("--part", "2") == dl.OK_GUARD
    # a runner that has ended (another creation time) counts nothing
    write_status(status, {"pid": me["pid"], "created": me["created"] + 1, "runner": {"projected_remaining_gb": 9}})
    write_status(own, {"pid": me["pid"], "created": me["created"] + 1, "runner": {"projected_remaining_gb": 9}})
    free["bytes"] = need
    assert kit.guard("--part", "2") == dl.OK_GUARD
    # a live runner of a run with no registry (a paid run on C:) is not counted
    paid = kit.raw / "loops" / "m2-f1-grid" / "status.json"
    paid.parent.mkdir(parents=True)
    write_status(paid, {"pid": me["pid"], "created": me["created"], "runner": {"projected_remaining_gb": 500}})
    assert kit.guard("--part", "2") == dl.OK_GUARD
    # a registry run's status.json that cannot be read, or a live runner's figure that cannot: fail closed
    unreadable = ["{not json", {"created": me["created"]}, {"pid": me["pid"], "created": me["created"]},
                  {"pid": me["pid"], "created": me["created"], "runner": {"projected_remaining_gb": "lots"}},
                  {"pid": me["pid"], "created": me["created"], "runner": {"projected_remaining_gb": -1}},
                  {"pid": me["pid"], "created": me["created"], "runner": []}, [1]]
    for rec in unreadable:
        write_status(status, rec)
        assert kit.guard("--part", "2") == "FAIL: dest space", rec
        assert kit.guard() == dl.OK_GUARD  # a reader's guard has no space check
    status.unlink()  # the test's own file
    status.mkdir()
    assert kit.guard("--part", "2") == "FAIL: dest space"  # not a regular file
    status.rmdir()
    assert kit.guard("--part", "2") == dl.OK_GUARD
    assert seen and all(Path(p) == kit.dest for p in seen)
    log = kit.raw / "archive" / dl.LOG
    text = log.read_text(encoding="utf-8") if log.exists() else ""
    for figure in (need, need - 1, need + int(2.5e9), need + int(3.5e9), int(2.5e9), int(500e9)):
        assert str(figure) not in text  # no free-space or projection figure is logged


def test_the_registries_must_be_committed(linked, monkeypatch):
    kit = linked
    reg_path = kit.reg / f"{RUN}.json"
    body = reg_path.read_bytes()
    reg_path.write_bytes(body + b"\n")  # an edit that leaves the registry consistent: only git sees it
    assert kit.guard() == kit.guard("--part", "1") == "FAIL: registry"
    assert kit.guard("--all", run=None) == "FAIL: registry"
    assert kit.link(1) == "FAIL: registry"
    reg_path.write_bytes(body)
    assert kit.guard() == dl.OK_GUARD
    # a part file edited and its sha256 updated in the registry: consistent, but not what was committed
    part = kit.reg / f"{RUN}-part2.txt"
    new = part.read_bytes().replace(b"# Part 2", b"# Part 2 (edited)", 1)
    part.write_bytes(new)
    reg = json.loads(body)
    reg["parts"][1]["sha256"] = hashlib.sha256(new).hexdigest()
    reg_path.write_text(json.dumps(reg, indent=1) + "\n", encoding="utf-8")
    assert kit.guard() == kit.guard("--part", "2") == "FAIL: registry"
    assert kit.guard("--all", run=None) == "FAIL: registry"
    kit.git.commit(part, reg_path)  # once committed, it is the registry
    assert kit.guard() == kit.guard("--part", "2") == dl.OK_GUARD
    # a fresh registry that was never committed
    assert kit.plan("t-new", sel=kit.sel2, commit=False) == [dl.OK_PLAN]
    kit.expect(RUN, "t-new")
    assert kit.guard(run="t-new") == "FAIL: registry"
    assert kit.link(1, "t-new") == "FAIL: registry"
    assert kit.guard("--all", run=None) == "FAIL: registry"
    assert kit.guard("--part", "1") == "FAIL: registry"  # the space check reads every registry run
    assert kit.guard() == dl.OK_GUARD  # this run's own registry is committed
    # with the real hook, these test registries are not files of this checkout
    monkeypatch.setattr(dl, "_committed", REAL_COMMITTED)
    assert kit.guard() == "FAIL: registry"


def test_guard_all_checks_exactly_the_expected_registries(linked):
    kit = linked
    assert kit.guard("--all", run=None) == dl.OK_GUARD_ALL
    assert kit.plan("t-two", sel=kit.sel2) == [dl.OK_PLAN]
    assert kit.guard("--all", run=None) == "FAIL: registry"  # a registry that is not expected
    kit.expect(RUN, "t-two")
    assert kit.guard("--all", run=None) == dl.OK_GUARD_ALL  # t-two is not linked yet: no path is fine
    assert kit.link(1, "t-two") == dl.OK_LINK
    assert kit.guard("--all", run=None) == dl.OK_GUARD_ALL
    os.rmdir(kit.c(kit.loops[1], "t-two"))
    assert kit.guard("--all", run=None) == "FAIL: missing"
    assert kit.guard() == dl.OK_GUARD  # the other run is fine
    kit.expect(RUN, "t-two", "t-three")
    assert kit.guard("--all", run=None) == "FAIL: registry"  # an expected registry is missing
    assert kit.guard("--part", "1") == "FAIL: registry"
    kit.expect(RUN, "t-two")
    for p in list(kit.reg.iterdir()):
        os.rename(p, kit.root / p.name)
    assert kit.guard("--all", run=None) == "FAIL: registry"


def test_guard_all_fails_on_a_junction_under_a_paid_runs_loops(linked):
    """Approved item 1(b): a run with no registry (a paid run) keeps its loops on C:; --all judges the direct
    children of its loops folder by lstat."""
    kit = linked
    paid = kit.raw / "loops" / "m2-f1-grid" / "loops"
    (paid / "main-a-real-loop").mkdir(parents=True)
    (kit.raw / "loops" / "m2-d2").mkdir()  # a run folder with no loops folder yet
    assert kit.guard("--all", run=None) == dl.OK_GUARD_ALL
    kit.junction(paid / "main-a-linked-loop", kit.root / "paid-target")
    before = kit.snapshot()
    assert kit.guard("--all", run=None) == "FAIL: unregistered junction"
    assert kit.guard() == kit.guard("--part", "1") == dl.OK_GUARD  # a run's own guard looks at that run only
    assert kit.snapshot() == before
    os.rmdir(paid / "main-a-linked-loop")
    assert kit.guard("--all", run=None) == dl.OK_GUARD_ALL
    kit.junction(kit.raw / "loops" / "m2-k300", kit.root / "elsewhere-run")  # a paid run folder that is a junction
    assert kit.guard("--all", run=None) == "FAIL: raw tree"
    os.rmdir(kit.raw / "loops" / "m2-k300")
    kit.junction(kit.raw / "loops" / "m2-d2" / "loops", kit.root / "elsewhere-loops")  # its loops folder
    assert kit.guard("--all", run=None) == "FAIL: raw tree"
    assert (kit.root / "paid-target").is_dir()  # nothing followed or removed


# the output contract and the module's own rules -----------------------------------------------------------------------
@pytest.mark.parametrize("argv", [
    [], ["--help"], ["-h"], ["nope"], ["plan"], ["plan", "--run", "x"], ["plan", "--run", "x", "--config", ""],
    ["plan", "--run", "x", "--config", "c", "--max-part-gb", "0"],
    ["plan", "--run", "x", "--config", "c", "--max-part-gb", "nan"],
    ["link", "--dest", "x"], ["link", "--run", RUN], ["link", "--dest", DEST, "--run", RUN],  # no --part
    ["link", "--dest", "", "--run", RUN, "--part", "1"],
    ["link", "--dest", "x", "--run", RUN, "--part", "1", "--raw", ""],
    ["link", "--dest", "x", "--run", "a b", "--part", "1"],
    ["link", "--dest", DEST, "--run", RUN, "--part", "0"], ["link", "--dest", DEST, "--run", RUN, "--part", "3"],
    ["link", "--dest", DEST, "--run", RUN, "--part", "x"],
    ["guard", "--dest", "x"], ["guard", "--dest", "x", "--run", RUN, "--all"],
    ["guard", "--dest", "x", "--all", "--part", "1"],
    ["guard", "--dest", DEST, "--run", RUN, "--part", "0"], ["guard", "--dest", DEST, "--run", RUN, "--part", "3"],
    ["guard", "--dest", DEST, "--run", RUN, "--part", "-1"],
    # --projected-gb is gone: the drive's free space is compared only with the registry's part figure
    ["guard", "--dest", DEST, "--run", RUN, "--projected-gb", "5"],
    ["guard", "--dest", DEST, "--run", RUN, "--part", "2", "--projected-gb", "auto"],
    ["guard", "--dest", DEST, "--all", "--projected-gb", "5"],
    ["guard", "--dest", DEST, "--run", RUN, "--pro", "5"],
])
def test_argument_errors_print_one_fixed_line(kit, argv):
    argv = [str(kit.dest) if x == DEST else x for x in argv]
    before = kit.snapshot()
    assert kit.cli(*argv) == ["FAIL: arguments"]
    assert kit.snapshot() == before


def test_the_cli_in_its_own_process_prints_only_the_contract(tmp_path):
    raw, dest = tmp_path / "raw", tmp_path / "dest"
    (raw / "loops").mkdir(parents=True)
    dest.mkdir()
    cfg = tmp_path / "c.json"
    shutil.copyfile(CFG_SRC, cfg)

    temp = tmp_path / "temp"  # the child's system temp folder, where plan's log goes
    temp.mkdir()

    def run(*argv: str) -> list[str]:
        env = {**os.environ, "BLL_MACHINE": "n100", "TEMP": str(temp), "TMP": str(temp)}
        p = subprocess.run([sys.executable, "-m", "analysis.disk_links", *argv], cwd=REPO_ROOT,
                           capture_output=True, text=True, timeout=300, env=env)
        return check_contract(p.returncode, p.stdout, p.stderr)

    assert run() == ["FAIL: arguments"]
    assert run("guard", "--dest", str(dest), "--run", "m2-c5-mixes", "--raw", str(raw)) == ["FAIL: marker"]
    assert run("link", "--dest", str(dest), "--run", "m2-c5-mixes", "--part", "1", "--raw", str(raw)) == [
        "FAIL: marker"]
    assert run("plan", "--run", "x-run", "--config", str(cfg)) == ["FAIL: inputs"]  # not a committed file
    assert "FAIL: inputs" in (temp / dl.TEMP_LOG).read_text(encoding="utf-8")  # the detail went to the log
    (dest / da.MARKER).write_text(json.dumps({"volume_uuid": str(uuid.uuid4()), "created_utc": "t",
                                              "purpose": da.PURPOSE}), encoding="utf-8")
    assert run("guard", "--dest", str(dest), "--all", "--raw", str(raw)) == ["FAIL: same volume"]
    assert os.listdir(raw) == ["loops"] and os.listdir(raw / "loops") == []  # no detail, so no log either
    assert sorted(os.listdir(dest)) == [da.MARKER]


def test_the_module_never_deletes_walks_or_follows():
    """No deletion, rename or tree walk; subprocess only for git and mklink; os.replace only for plan's outputs."""
    src = (REPO_ROOT / "analysis" / "disk_links.py").read_text(encoding="utf-8")
    t = ast.parse(src)
    attrs = {n.attr for n in ast.walk(t) if isinstance(n, ast.Attribute)}
    names = {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
    assert attrs & {"rmtree", "remove", "unlink", "rmdir", "removedirs", "rename", "walk", "rglob", "glob",
                    "copytree", "move", "unlink_retry", "system", "popen", "startfile"} == set()
    assert names & {"eval", "exec", "compile", "__import__", "rmtree"} == set()
    users = {}
    for f in ast.walk(t):
        if isinstance(f, ast.FunctionDef):
            for n in ast.walk(f):
                if isinstance(n, ast.Attribute) and n.attr in ("run", "replace") and isinstance(n.value, ast.Name) \
                        and n.value.id in ("subprocess", "os"):
                    users.setdefault(f"{n.value.id}.{n.attr}", set()).add(f.name)
    assert users == {"subprocess.run": {"_committed", "make_junction"}, "os.replace": {"_plan"}}
    assert "CreateJunction" not in attrs and "_winapi" not in names  # broken junctions for a volume GUID target
