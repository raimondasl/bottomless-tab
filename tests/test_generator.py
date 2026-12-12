import json

import numpy as np
import pytest

from bottomless.generator import GeneratorConfig, generate
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, label, rng, seed_sequence

from helpers import GENERATED, make_rng


def test_seed_labels_are_distinct_and_deterministic():
    a = seed_sequence(PUBLIC_TEST_KEY, "instance", "x", "structure").generate_state(4)
    b = seed_sequence(PUBLIC_TEST_KEY, "instance", "x", "structure").generate_state(4)
    c = seed_sequence(PUBLIC_TEST_KEY, "instance", "y", "structure").generate_state(4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    with pytest.raises(ValueError):
        label("a/b")


@pytest.mark.parametrize("name", list(GENERATED))
def test_structure_invariants(generated, name):
    inst = generated[name]
    inst.validate()
    t = inst.target
    assert inst.nodes[t].parents and inst.children(t)
    assert t not in inst.feature_nodes and len(inst.feature_nodes) == inst.d - 1


@pytest.mark.parametrize("name", list(GENERATED))
def test_determinism_and_card_round_trip(generated, name):
    inst = generated[name]
    again = generate(PUBLIC_TEST_KEY, f"test-{name}", GENERATED[name])
    assert again.card_hash() == inst.card_hash()
    restored = Instance.from_card(json.loads(inst.card_json()))
    assert restored.card_hash() == inst.card_hash()
    s1 = inst.sample(1000, make_rng("rt", name))
    s2 = restored.sample(1000, make_rng("rt", name))
    assert np.array_equal(s1.X, s2.X) and np.array_equal(s1.y, s2.y)


@pytest.mark.parametrize("name", list(GENERATED))
def test_latents_recovered_and_noise_reconstructed(generated, name):
    """Review A3: features invert to the latent values, and residuals have the node's noise scale."""
    inst = generated[name]
    s = inst.sample(50_000, make_rng("latents", name))
    Z = inst.latents_from_features(s.X)
    obs = [j for j in range(inst.d) if j != inst.target]
    assert np.max(np.abs(Z[:, obs] - s.Z[:, obs]) / (1 + np.abs(s.Z[:, obs]))) < 1e-9
    for j, node in enumerate(inst.nodes):
        resid = s.Z[:, j] - node.mean(s.Z)
        assert abs(resid.std() / node.noise.sd - 1.0) < 0.03, f"node {j}"


@pytest.mark.parametrize("name", list(GENERATED))
def test_nodes_are_standardised(generated, name):
    inst = generated[name]
    s = inst.sample(50_000, make_rng("std", name))
    sd = s.Z.std(axis=0)
    assert np.all(np.abs(sd - 1.0) < 0.1), sd


@pytest.mark.parametrize("name", ["binary", "three_class"])
def test_class_balance(generated, name):
    """Review A8: thresholds are MC quantiles; frequencies within 5 SE of 1/K on 200k fresh rows."""
    inst = generated[name]
    s = inst.sample(200_000, make_rng("balance", name))
    K = inst.n_classes
    freq = np.bincount(s.y, minlength=K) / s.y.size
    se = np.sqrt((1 / K) * (1 - 1 / K) / s.y.size)
    assert np.all(np.abs(freq - 1 / K) < 5 * se + 2e-3), freq


def test_sharpness_floor(generated):
    """Review A5: for every child c of the target, sd(eps_c) / max|df_c/dz_y| >= the floor (on fresh rows)."""
    for name, inst in generated.items():
        floor = GENERATED[name].sharpness_floor
        s = inst.sample(20_000, make_rng("sharp", name))
        t = inst.target
        for c in inst.children(t):
            node = inst.nodes[c]
            j = node.parents.index(t)
            P = s.Z[:, node.parents]
            d = 1e-4
            z = P[:, j : j + 1]
            slope = np.abs(node.mechanism.varying(P, j, z + d) - node.mechanism.varying(P, j, z - d)) / (2 * d)
            # fresh rows can slightly exceed the pilot maximum; allow 20% slack
            assert node.noise.sd / slope.max() >= 0.8 * floor, (name, c)


def test_regression_rejects_heavy_tails_config():
    with pytest.raises(ValueError):
        generate(PUBLIC_TEST_KEY, "bad", GeneratorConfig(task="regression", noise_weights={"student_t": 1.0},
                                                         student_t_nu=(3.0, 5.0)))


def test_card_provenance_survives_reload(generated):
    """Review finding 4: reloading must not re-stamp versions or change the hash."""
    card = json.loads(generated["binary"].card_json())
    card["numpy_version"], card["generator_version"] = "2.4.0", "0.0.9"
    inst = Instance.from_card(card)
    assert inst.to_card()["numpy_version"] == "2.4.0" and inst.to_card()["generator_version"] == "0.0.9"
    assert Instance.from_card(json.loads(inst.card_json())).card_hash() == inst.card_hash()


@pytest.mark.parametrize("corrupt", ["nan_threshold", "bad_pair", "nan_weight", "nan_warp"])
def test_invalid_cards_rejected(generated, corrupt):
    """Review finding 8."""
    card = json.loads(generated["binary"].card_json())
    if corrupt == "nan_threshold":
        card["thresholds"] = [float("nan")]
    elif corrupt == "nan_warp":
        card["nodes"][card["feature_nodes"][0]]["warp"] = {"kind": "affine", "a": float("nan"), "b": 0.0}
    else:
        j = next(i for i, n in enumerate(card["nodes"]) if n["mechanism"])
        mech = card["nodes"][j]["mechanism"]
        if corrupt == "bad_pair":
            mech.update(kind="product", params={"w": [0.1] * mech["n_inputs"], "b": 0.0, "pairs": [[-1, 0, 1.0]]})
        else:
            mech.update(kind="linear", params={"w": [float("nan")] * mech["n_inputs"], "b": 0.0})
    with pytest.raises(ValueError):
        Instance.from_card(card)


def test_heavy_tailed_products_are_stabilised():
    """Review finding 2: Student-t noise with products used to give node scales of 0.2-82."""
    cfg = GeneratorConfig(noise_weights={"student_t": 1.0}, mechanism_weights={"product": 0.5, "tanh": 0.5})
    for k in range(3):
        inst = generate(PUBLIC_TEST_KEY, f"hv-{k}", cfg)
        s = inst.sample(100_000, make_rng("hv", str(k)))
        assert np.all(np.isfinite(s.X)) and np.all(np.abs(s.Z.std(axis=0) - 1) < 1.0)


def test_bad_configs_rejected():
    for bad in [dict(target_children=(0, 1)), dict(task="regression", noise_weights={"student_t": 1.0}),
                dict(r2=(0.5, 1.0))]:
        with pytest.raises(ValueError):
            generate(PUBLIC_TEST_KEY, "bad", GeneratorConfig(**bad))
