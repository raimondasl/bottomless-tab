"""The machine-setup checks: master-key fingerprint and card comparison (bottomless.seeds, bottomless.verify_cards)."""

from bottomless.seeds import PUBLIC_TEST_KEY, fingerprint
from bottomless.verify_cards import compare


def test_fingerprint_identifies_a_key_without_revealing_it():
    fp = fingerprint(PUBLIC_TEST_KEY)
    assert fp == fingerprint(PUBLIC_TEST_KEY) and len(fp) == 16
    assert fp != fingerprint(PUBLIC_TEST_KEY + b"x")
    assert PUBLIC_TEST_KEY.hex() not in fp


def test_compare_cards():
    a = {"nodes": [{"w": [1.0, 2.0], "kind": "tanh"}], "n": 3}
    assert compare(a, a, 1e-9) == ([], 0.0)
    near = {"nodes": [{"w": [1.0, 2.0 * (1 + 1e-12)], "kind": "tanh"}], "n": 3}
    diffs, worst = compare(a, near, 1e-9)
    assert not diffs and 0 < worst < 1e-11
    far = {"nodes": [{"w": [1.0, 2.1], "kind": "tanh"}], "n": 3}
    assert compare(a, far, 1e-9)[0] == [".nodes[0].w[1]: 2.0 vs 2.1"]
    assert compare(a, {"nodes": [{"w": [1.0], "kind": "tanh"}], "n": 3}, 1e-9)[0]
    assert compare(a, {"nodes": a["nodes"], "n": 3, "extra": 1}, 1e-9)[0]
    assert compare(a, {"nodes": [{"w": [1.0, 2.0], "kind": "mlp"}], "n": 3}, 1e-9)[0]
