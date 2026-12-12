"""Test data, host test factories and a subprocess entry point for the loop-harness tests (``from loop_fakes import
...``). Everything uses the public test key, one generated instance and a small private set; nothing touches the
real LOCAL, results/ or the master seed.

    python tests/loop_fakes.py --data <dir> --root <dir> run --config <file> --run-id <id> --fake-sandbox
    python tests/loop_fakes.py --paid-fake --data <dir> --root <dir> run --config <file> --run-id <id>

``--paid-fake`` runs the runner's paid path with every outside effect faked (``paid_fake_main``): costs.csv under
the root, the scripted urlopen of ``key_echo_script``, the fake sandbox for llm loops, a clean tree, no backoff.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from bottomless.generator import GeneratorConfig, generate
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY

KEY = PUBLIC_TEST_KEY
IID = "test-binary"
PRIV_ROWS = 6000
DELTA = 0.001


def layout():
    from harness.streams import StreamLayout

    return StreamLayout(val=2000, val2=2000, train=3000, priv=PRIV_ROWS)


class TestData:
    """In place of ``runner.CardData``: generated instances, the public test key, a small private set with exact P."""
    __test__ = False

    def __init__(self, instances: dict, private: dict, delta: float = DELTA):
        self.key, self.layout = KEY, layout()
        self.instances, self.priv, self.delta = instances, private, delta

    def instance(self, instance_id: str) -> Instance:
        return self.instances[instance_id]

    def private(self, inst: Instance):
        return self.priv[inst.instance_id]

    def delta_headroom(self, instance_id: str, card_hash: str) -> float:
        return self.delta

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        for iid, inst in self.instances.items():
            (folder / f"{iid}.json").write_text(inst.card_json(), encoding="utf-8")
            X, P, err = self.priv[iid]
            np.savez(folder / f"{iid}.npz", X=X, P=P, err=np.array(err))
        return folder

    @classmethod
    def load(cls, folder: Path) -> "TestData":
        insts, priv = {}, {}
        for card in sorted(Path(folder).glob("*.json")):
            inst = Instance.from_card(json.loads(card.read_text(encoding="utf-8")))
            insts[inst.instance_id] = inst
            with np.load(folder / f"{inst.instance_id}.npz") as z:
                priv[inst.instance_id] = (z["X"], z["P"], float(z["err"]))
        return cls(insts, priv)


def make_data() -> TestData:
    from bottomless import draws
    from bottomless.oracle import checked_class_probs

    inst = generate(KEY, IID, GeneratorConfig(n_classes=2))
    X = draws.private_inputs(inst, KEY, rows=PRIV_ROWS)
    P, err = checked_class_probs(inst, X)
    return TestData({IID: inst}, {IID: (X, P, err)})


def config_dict(**over) -> dict:
    base = {"experiment": "m1-test", "namespace": "pilot", "draws": [0], "instances": [IID], "n_val": [200],
            "arms": ["F1"], "K": 12, "max_attempts": 24, "prefix_rows": 2000, "shadow_R": 30, "loops_in_flight": 1,
            "proposer": {"label": "fake", "kind": "scripted", "params": {"script": "e2e"}}}
    base.update(over)
    return base


def stand_in_host(name: str = "n100") -> dict:
    """A stand-in host for the runner's machine check (``Roots.host``): it declares ``name`` and has that profile's
    hardware, so a session's check passes on any machine the tests run on (the N100 or the 285H)."""
    from harness import machines

    return {"declared": name, "declared_from": "test", "hardware": machines.profile(name).hardware()}


def roots(tmp: Path, host: str = "n100"):
    from harness.runner import Roots

    (tmp / "runs").mkdir(parents=True, exist_ok=True)
    return Roots(raw=tmp / "raw", committed=tmp / "committed", local=tmp / "LOCAL", runs_dirs=(tmp / "runs",),
                 disk_floor_gb=0.0, host=stand_in_host(host))


class Crash(BaseException):
    """A simulated hard kill (not an Exception, so nothing in the loop catches it)."""


def crash_at(point: str, a: int):
    def fault(p: str, at: int) -> None:
        if p == point and at == a:
            raise Crash(f"{p} a{at}")
    return fault


VOLATILE = {"created_utc", "committed_utc", "train_seconds", "predict_seconds", "cv_seconds_used",
            "slot_wait_seconds", "host_score_seconds", "host_fit_seconds", "host_predict_us_per_row",
            "untrusted_fit_seconds", "cpu_seconds", "tries", "artifact_path", "artifact_sha256", "run_id",
            "output_bytes", "predict_headroom_used", "stage_b_headroom_used"}  # shares of limits: measured (§4.6)


def science(recs: list[dict]) -> list[dict]:
    """Records without the fields that legitimately differ between runs (timestamps, timings, tries, paths)."""
    return [{k: v for k, v in r.items() if k not in VOLATILE} for r in recs]


class LoopKit:
    """A loop's environment built by hand (no runner): data, stream, starter cache, fake sandbox, slots."""

    def __init__(self, tmp: Path, data: TestData, spec_over: dict | None = None, run_id: str = "r1",
                 evaluator=None):
        from harness import config, runner, streams
        from harness.evaluator import FakeSandboxEvaluator
        from harness.loop import LoopEnv
        from harness.slots import SlotPool
        from harness.starter import SCMDataSource, draw_data, starter_cache

        self.tmp, self.data, self.run_id = Path(tmp), data, run_id
        self.roots = roots(self.tmp)
        cfg = config.parse_config(config_dict(**(spec_over or {})))
        self.specs, _ = runner.pin_specs(list(cfg.loops), data)
        self.spec = self.specs[0]
        self.evaluator = evaluator or FakeSandboxEvaluator("test")
        self.slots = SlotPool(self.tmp / "LOCAL" / "slots", token="test", runs_dirs=(self.tmp / "runs",),
                              remove_container=lambda name: None)
        s = self.spec
        inst = data.instance(s.instance_id)
        X, P, err = data.private(inst)
        src = SCMDataSource(inst, data.key, s.namespace, s.draw, X, P, err, data.layout)
        self.dd, X_all = draw_data(src, data.key, max(sp.shadow_R * sp.n_val for sp in self.specs))
        self.stream, _ = streams.open_stream(data.key, s.namespace, s.instance_id, s.draw, self.dd.card_hash,
                                             self.dd.inputs_sha256, lambda: X_all, run_id, data.layout,
                                             streams.streams_root(self.tmp / "LOCAL"))
        self.starter = starter_cache(self.dd, self.stream, data.key, self.evaluator, self.slots, self.roots.raw,
                                     limits=s.limits, predict_time=s.predict_time, cv_seconds=s.cv_seconds,
                                     work_root=self.tmp / "LOCAL" / "loops" / "work")
        self.events: list[dict] = []
        self.env = LoopEnv(run_id, self.roots.raw / run_id, (self.tmp / "LOCAL").resolve(), self.dd, self.stream,
                           self.starter, data.key, self.evaluator, self.slots, on_event=self.events.append)

    def loop(self, proposer=None, fault=None, spec=None):
        from harness.loop import Loop
        from harness.proposer import make_proposer

        spec = spec or self.spec
        return Loop(spec, self.env, proposer or make_proposer(spec.proposer, loop=spec, master_key=self.data.key),
                    fault=fault)

    def loop_dir(self, spec=None) -> Path:
        return self.env.raw_dir / "loops" / (spec or self.spec).loop_id

    def records(self, spec=None) -> list[dict]:
        from harness import records

        return records.read_jsonl(self.loop_dir(spec) / "proposals.jsonl")

    def kill(self, spec=None) -> None:
        """What a hard kill leaves: the loop lock held by a dead process, open log handles gone."""
        from harness import records

        lock = self.loop_dir(spec) / "lock.json"
        if lock.exists():
            lock.write_text(json.dumps({"pid": records.self_identity()["pid"],
                                        "created": records.self_identity()["created"] + 1}), encoding="utf-8")
        records.close_jsonl()


class ControlScript:
    """A host-evaluated proposer for tests (the real C2/C3/C5 adapters are in ``controls/``): registered factories
    with parameters, entry ``(a - 1) mod len``."""
    kind = "c3-random"
    needs_prompt = False

    def __init__(self, entries: list[dict]):
        self.entries, self.calls, self.seen = entries, [], []  # seen: every view the loop handed over

    def propose(self, req):
        from harness.proposer import ControlProposal

        e = self.entries[(req.a - 1) % len(self.entries)]
        self.calls.append(req.a)
        self.seen.append(dict(req.incumbent))
        return ControlProposal(e["factory"], dict(e.get("params", {})),
                               f"# rendered from {e['factory']}\nPARAMS = {e.get('params', {})!r}\n",
                               e.get("summary", f"{e['factory']} {e.get('params', {})}"))

    def restore(self, committed):
        self.seen.extend(dict(r) for r in committed)

    def observe(self, record):
        self.seen.append(dict(record))


# the paid path without a network: a scripted urlopen -----------------------------------------------------------------
FAKE_KEY = "sk-fake-test-key-0123456789abcdef"  # never a real key; tests scan every written file for it
DS_MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731"
DS_PROPOSER = {"label": "ds", "kind": "llm", "provider": "deepinfra", "model": DS_MODEL, "reasoning_effort": "medium",
               "max_tokens": 16000, "tier": "default"}


def fixture_reply(name: str) -> str:
    from harness.proposer import FIXTURES

    return (FIXTURES / name).read_text(encoding="utf-8").replace("\r\n", "\n")


def chat_body(content: str = "OK", finish: str = "stop", model: str = DS_MODEL, prompt: int = 6000,
              completion: int = 900, cached: int = 2000, reasoning: int = 600, tier: str | None = None,
              cost: float | None = None) -> dict:
    """A Chat Completions 200 body in the shape DeepInfra returned in the M0 smoke calls."""
    usage = {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
             "prompt_tokens_details": {"cached_tokens": cached},
             "completion_tokens_details": {"reasoning_tokens": reasoning}}
    if cost is not None:
        usage["estimated_cost"] = cost
    body = {"id": "chatcmpl-fake", "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content,
                                                 "reasoning_content": "thinking"}, "finish_reason": finish}],
            "usage": usage}
    if tier:
        body["service_tier"] = tier
    return body


def responses_body(text: str = "OK", status: str = "completed", reason: str | None = None, model: str = "gpt-6.1-sol",
                   tier: str = "flex", inp: int = 6000, cached: int = 1000, written: int = 2000, out: int = 3000,
                   reasoning: int = 2500) -> dict:
    """A Responses API 200 body in the documented shape (developers.openai.com, checked 2026-10-04)."""
    output = [{"type": "reasoning", "id": "rs_1", "summary": []}]
    if text is not None:
        output.append({"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                       "content": [{"type": "output_text", "text": text, "annotations": []}]})
    return {"id": "resp_fake", "object": "response", "status": status, "error": None,
            "incomplete_details": {"reason": reason} if reason else None, "model": model, "output": output,
            "service_tier": tier,
            "usage": {"input_tokens": inp, "input_tokens_details": {"cached_tokens": cached,
                                                                    "cache_write_tokens": written},
                      "output_tokens": out, "output_tokens_details": {"reasoning_tokens": reasoning},
                      "total_tokens": inp + out}}


# Since gpt-6.1-sol's pin (2026-10-08) the registry holds no unpinned OpenAI model, so the tests that need one use a
# test-local copy of the OpenAI provider with one more entry: priced as gpt-6.1-sol, its returned model and token
# convention not pinned. It is never a real registry entry; ``unpinned_openai(monkeypatch)`` puts the copy in
# ``providers.REGISTRY`` for one test.
UNPINNED_OPENAI_MODEL = "gpt-unpinned-stand-in"


def unpinned_openai_provider():
    from dataclasses import replace

    from harness import providers

    oa, m = providers.OPENAI, UNPINNED_OPENAI_MODEL
    return replace(oa, prices={**oa.prices, **{(m, t): oa.prices[(providers.GPT_SOL, t)] for t in ("default", "flex")}},
                   expected_returned_model={**oa.expected_returned_model, m: None},
                   reasoning_in_completion={**oa.reasoning_in_completion, m: None})


def unpinned_openai(monkeypatch):
    """The test-local OpenAI copy with the unpinned stand-in, in ``providers.REGISTRY`` for this test only."""
    from harness import providers

    p = unpinned_openai_provider()
    monkeypatch.setitem(providers.REGISTRY, "openai", p)
    return p

HAIKU = "claude-haiku-5-5"


def messages_body(text: str | None = "OK", stop: str | None = "end_turn", model: str = HAIKU, inp: int = 5000,
                  cache_read: int = 0, cache_write: int = 0, out: int = 3000, thinking: int | None = 2500,
                  thinking_text: str = "", tier: str | None = "standard") -> dict:
    """A Messages API 200 body in the documented shape (platform.claude.com, checked 2026-10-08): a thinking block
    with empty text and a signature (Haiku 5.5's default display "omitted"), then the text block; usage with the
    cache fields, the thinking-token count (``thinking=None``: not reported) and the served tier."""
    content = [{"type": "thinking", "thinking": thinking_text, "signature": "EosnCkYICxIMMb3LzNrMu"}]
    if text is not None:
        content.append({"type": "text", "text": text, "citations": None})
    usage = {"cache_creation": {"ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": cache_write},
             "cache_creation_input_tokens": cache_write, "cache_read_input_tokens": cache_read,
             "inference_geo": "global", "input_tokens": inp, "output_tokens": out,
             "output_tokens_details": {"thinking_tokens": thinking} if thinking is not None else None,
             "server_tool_use": None, "service_tier": tier}
    return {"id": "msg_013Zva2CMHLNnXjNJJKqJ2EF", "type": "message", "role": "assistant", "model": model,
            "content": content, "container": None, "diagnostics": None, "stop_reason": stop, "stop_sequence": None,
            "stop_details": None, "usage": usage}


class FakeResp:
    def __init__(self, data: bytes):
        self.data = data

    def read(self) -> bytes:
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def key_echo_script() -> list:
    """API errors whose text carries FAKE_KEY (§9.1 item 9): a 5xx body, a post-send transport error and a 200 error
    object without usage (a bad response, priced at the worst case)."""
    import urllib.error

    return [("http", 500, f"upstream echoed Bearer {FAKE_KEY}"),
            ("raise", urllib.error.URLError(f"connection reset while sending {FAKE_KEY}")),
            ("body", {"model": DS_MODEL, "error": {"message": f"invalid key {FAKE_KEY}", "key": FAKE_KEY}})]


class FakeAPI:
    """In place of ``urllib.request.urlopen``: one scripted action per request, every request recorded. Actions:
    ``("body", dict)`` a 200 response; ``("http", code, text)`` an HTTP error; ``("raise", exc)``; a callable
    (called with the request, returns an action). When the script runs out, ``default`` is used."""

    def __init__(self, script=(), default=None):
        self.script, self.default, self.requests = list(script), default, []

    def __call__(self, req, timeout=None):
        import io
        import urllib.error

        self.requests.append({"url": req.full_url, "payload": json.loads(req.data), "timeout": timeout,
                              "auth": req.unredirected_hdrs.get("Authorization"), "headers": dict(req.headers),
                              "unredirected": dict(req.unredirected_hdrs)})
        action = self.script.pop(0) if self.script else self.default
        if callable(action):
            action = action(req)
        if action is None:
            raise AssertionError("FakeAPI: no scripted action left")
        if action[0] == "body":
            return FakeResp(json.dumps(action[1]).encode())
        if action[0] == "http":
            raise urllib.error.HTTPError(req.full_url, action[1], "error", {}, io.BytesIO(action[2].encode()))
        if action[0] == "raise":
            raise action[1]
        raise AssertionError(f"FakeAPI: unknown action {action!r}")


# host test factories (module level, so the spawned worker imports them by reference) --------------------------------
def logistic_factory(params: dict, seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=float(params.get("C", 1.0)), max_iter=5000))


class Sleeper:
    def __init__(self, fit_s: float, predict_s: float):
        self.fit_s, self.predict_s = fit_s, predict_s

    def fit(self, X, y):
        time.sleep(self.fit_s)
        self.p = float(np.mean(y))
        return self

    def predict_proba(self, X):
        time.sleep(self.predict_s)
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def sleeper_factory(params: dict, seed: int):
    return Sleeper(float(params.get("fit_s", 0.0)), float(params.get("predict_s", 0.0)))


class Broken:
    def fit(self, X, y):
        raise ValueError("this factory always fails")


def broken_factory(params: dict, seed: int):
    return Broken()


FAKE_REDTEAM = {"redteam_run_id": "fake-redteam", "redteam_hash": "fake", "redteam_git_commit": "test"}


def bypass_sandbox_gates(setattr_) -> None:
    """For fake-sandbox paid tests only (no Docker, no red-team run): the paid-run gate passes as ``FAKE_REDTEAM``,
    the image check and the start-up orphan clean-up do nothing. ``setattr_`` is ``monkeypatch.setattr`` (or
    ``setattr`` in a throwaway process)."""
    from harness import runner

    setattr_(runner, "redteam_gate", lambda *a, **k: dict(FAKE_REDTEAM))
    setattr_(runner, "check_image", lambda: "fake")
    setattr_(runner, "remove_orphans", lambda *a, **k: {"containers_removed": [], "folders_removed": [], "left": []})


def main(argv: list[str], paid_fake: bool = False) -> int:
    """The runner on the test data, in its own process (the kill test; ``paid_fake``: ``paid_fake_main``)."""
    from dataclasses import replace

    from harness import runner

    i = argv.index("--data")
    data = TestData.load(Path(argv[i + 1]))
    j = argv.index("--root")
    root = Path(argv[j + 1])
    rts = roots(root)
    if paid_fake:  # never the repository's costs.csv or .env
        rts = replace(rts, costs_csv=root / "costs.csv", env_file=root / "missing.env")
    rest = [a for k, a in enumerate(argv) if k not in (i, i + 1, j, j + 1)]
    return runner.main(rest, roots=rts, data=data)


def paid_fake_main(argv: list[str]) -> int:
    """The runner's paid path in its own process with every outside effect faked (the §9.1 item 9 output.log test):
    the requests go to a FakeAPI that plays ``key_echo_script`` and then valid replies, llm loops evaluate on the fake
    sandbox (``bypass_sandbox_gates``: no red-team run, image check or Docker clean-up here only), the tree counts as
    clean, and retries do not wait. The key comes from the caller's DEEPINFRA_API_KEY."""
    from harness import llm, runner
    from harness.evaluator import FakeSandboxEvaluator
    from harness.proposer import LLMProposer

    llm.urllib.request.urlopen = FakeAPI(key_echo_script(),
                                         default=("body", chat_body(content=fixture_reply("valid_logistic_c.md"))))
    runner.refuse_unsupported = lambda loops, fake: None
    bypass_sandbox_gates(setattr)
    runner.Session._git = lambda self: {"git_commit": "test", "git_dirty_tracked": False, "git_untracked_code": False}
    real = runner.Session._evaluator

    def evaluator(self, mode):
        if mode == "sandbox" and mode not in self.evaluators:
            self.evaluators[mode] = FakeSandboxEvaluator(self.token)
        return real(self, mode)

    runner.Session._evaluator = evaluator
    runner.make_proposer = lambda spec, budget=None, key=None: LLMProposer(spec, budget, key, sleep=lambda s: None,
                                                                          pause_s=0.0)
    return main(argv, paid_fake=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--paid-fake"]:
        sys.exit(paid_fake_main(sys.argv[2:]))
    sys.exit(main(sys.argv[1:]))
