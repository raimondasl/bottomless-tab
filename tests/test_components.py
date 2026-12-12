import numpy as np
import pytest
from scipy import integrate

from bottomless.components import Mechanism, Noise, Warp
from bottomless.generator import GeneratorConfig, _random_mechanism
from bottomless.seeds import PUBLIC_TEST_KEY, rng

NOISES = [Noise("gaussian", 0.7), Noise("laplace", 0.7), Noise("student_t", 0.7, 5.0)]


@pytest.mark.parametrize("noise", NOISES, ids=lambda n: n.family)
def test_noise_density_integrates_to_one(noise):
    total, _ = integrate.quad(lambda u: np.exp(noise.logpdf(np.array(u))), -np.inf, np.inf, epsabs=1e-12)
    assert abs(total - 1.0) < 1e-8


@pytest.mark.parametrize("noise", NOISES, ids=lambda n: n.family)
def test_noise_sd_is_the_standard_deviation(noise):
    var, _ = integrate.quad(lambda u: u * u * np.exp(noise.logpdf(np.array(u))), -np.inf, np.inf, epsabs=1e-12)
    assert abs(np.sqrt(var) - noise.sd) < 1e-7
    draws = noise.sample(rng(PUBLIC_TEST_KEY, "tests", "noise", noise.family), 400_000)
    assert abs(draws.std() / noise.sd - 1.0) < 0.02


@pytest.mark.parametrize("warp", [Warp(), Warp("affine", -2.5, 1.0), Warp("exp", 0.6), Warp("sinh", 1.3)],
                         ids=lambda w: w.kind)
def test_warp_round_trip_and_monotone(warp):
    z = np.linspace(-6, 6, 10_001)
    x = warp.forward(z)
    assert np.all(np.diff(x) > 0) or np.all(np.diff(x) < 0)
    assert np.max(np.abs(warp.inverse(x) - z) / (1 + np.abs(z))) < 1e-12


@pytest.mark.parametrize("kind", ["linear", "tanh", "mlp", "product", "threshold"])
@pytest.mark.parametrize("p", [1, 2, 4])
def test_raw_varying_matches_raw(kind, p):
    g = rng(PUBLIC_TEST_KEY, "tests", "mech", kind, str(p))
    mech = _random_mechanism(g, kind, p, GeneratorConfig())
    mech.shift, mech.scale = 0.3, 1.7
    fixed = g.standard_normal((50, p))
    z = g.standard_normal((50, 7))
    for j in range(p):
        got = mech.varying(fixed, j, z)
        P = np.repeat(fixed[:, None, :], 7, axis=1)
        P[:, :, j] = z
        assert np.allclose(got, mech(P), rtol=1e-12, atol=1e-12)


def test_mechanism_round_trip():
    g = rng(PUBLIC_TEST_KEY, "tests", "mech-rt")
    for kind in ["linear", "tanh", "mlp", "product", "threshold"]:
        mech = _random_mechanism(g, kind, 3, GeneratorConfig())
        again = Mechanism.from_dict(mech.to_dict())
        P = g.standard_normal((20, 3))
        assert np.array_equal(mech(P), again(P))
