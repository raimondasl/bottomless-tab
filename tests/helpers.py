"""Shared test helpers (imported as ``from helpers import ...``)."""

import numpy as np

from bottomless.components import Mechanism, Noise, Warp
from bottomless.generator import GeneratorConfig
from bottomless.scm import Instance, Node
from bottomless.seeds import PUBLIC_TEST_KEY, rng


def make_rng(*parts: str) -> np.random.Generator:
    return rng(PUBLIC_TEST_KEY, "tests", *parts)


def linear_gaussian_instance(task: str = "classification", n_classes: int = 2) -> Instance:
    """Hand-built instance with a closed-form posterior.

    Nodes: 0, 1 roots; 2 target (parents 0, 1); 3 child (2, 0); 4 child (2), exp-warped; 5 child (2, 3),
    affine-warped; 6 grandchild (5), tanh, must not affect the posterior.
    """
    def lin(w, b=0.0, shift=0.0, scale=1.0):
        return Mechanism("linear", len(w), {"w": list(w), "b": b}, shift, scale)

    nodes = [
        Node([], None, Noise("gaussian", 1.0)),
        Node([], None, Noise("gaussian", 1.0)),
        Node([0, 1], lin([0.8, -0.5], 0.1, shift=0.05, scale=1.1), Noise("gaussian", 0.6)),
        Node([0, 2], lin([0.3, 1.2], -0.2, shift=0.0, scale=0.9), Noise("gaussian", 0.5)),
        Node([2], lin([-0.7]), Noise("gaussian", 0.7), Warp("exp", 0.5)),
        Node([2, 3], lin([0.4, 0.6], 0.3, shift=0.2, scale=1.3), Noise("gaussian", 0.8), Warp("affine", -2.0, 1.5)),
        Node([5], Mechanism("tanh", 1, {"w": [1.5], "b": 0.2}), Noise("gaussian", 0.4), Warp("sinh", 1.0)),
    ]
    if task == "classification":
        thresholds = [-0.3] if n_classes == 2 else [-0.5, 0.4]
    else:
        thresholds, n_classes = [], 0
    return Instance("lg-test", task, n_classes, nodes, 2, thresholds, [5, 0, 6, 3, 1, 4])


def lg_closed_form(inst: Instance, X: np.ndarray):
    """Posterior N(m, 1/lam) and log normaliser for linear_gaussian_instance."""
    Z = inst.latents_from_features(X)
    nt = inst.nodes[inst.target]
    mu, s0 = nt.mean(Z), nt.noise.sd
    lam = np.full(X.shape[0], 1.0 / s0**2)
    beta = mu / s0**2
    gamma = mu**2 / s0**2
    log_const = -np.log(np.sqrt(2 * np.pi) * s0)
    for c in inst.children(inst.target):
        node = inst.nodes[c]
        j = node.parents.index(inst.target)
        fixed = np.nan_to_num(Z[:, node.parents])
        mech = node.mechanism
        b_c = mech.varying(fixed, j, np.zeros((X.shape[0], 1)))[:, 0]
        a_c = mech.scale * mech.params["w"][j]
        r_c = Z[:, c] - b_c
        sc = node.noise.sd
        lam = lam + a_c**2 / sc**2
        beta = beta + a_c * r_c / sc**2
        gamma = gamma + r_c**2 / sc**2
        log_const = log_const - np.log(np.sqrt(2 * np.pi) * sc)
    mean = beta / lam
    log_norm = log_const + 0.5 * np.log(2 * np.pi / lam) + 0.5 * (beta**2 / lam - gamma)
    return mean, 1.0 / lam, log_norm


GENERATED = {
    "binary": GeneratorConfig(n_classes=2),
    "three_class": GeneratorConfig(n_classes=3),
    "regression": GeneratorConfig(task="regression"),
    "sharp": GeneratorConfig(n_classes=2, child_r2=(0.9, 0.95), target_children=(4, 6)),
    "heavy": GeneratorConfig(n_classes=2, target_noise="laplace",
                             noise_weights={"gaussian": 1.0, "laplace": 1.0, "student_t": 1.0}, warp_prob=1.0),
}


def lg_population_risk(inst: Instance) -> dict:
    """Population Bayes risks of linear_gaussian_instance (classification) from the SEM's parameters alone.

    The posterior is N(m(x), v) with a constant v, and m(x) is linear in jointly Gaussian latents, so
    m ~ N(E[z_y], Var(z_y) - v) (law of total variance). Each risk is a 1-D integral over m of the per-row exact
    risk of the Bayes predictor, scored as bottomless.risk scores it (log-loss of the clipped, renormalised P).
    """
    from scipy import integrate, stats

    from bottomless import risk

    lin = [j for j, node in enumerate(inst.nodes) if node.mechanism is None or node.mechanism.kind == "linear"]
    B, c = np.zeros((inst.d, inst.d)), np.zeros(inst.d)  # z = c + B z + eps over the linear part
    for j in lin:
        mech = inst.nodes[j].mechanism
        if mech is not None:
            B[j, inst.nodes[j].parents] = mech.scale * np.asarray(mech.params["w"], dtype=float)
            c[j] = mech.scale * (float(mech.params["b"]) - mech.shift)
    A = np.linalg.inv(np.eye(len(lin)) - B[np.ix_(lin, lin)])
    D = np.diag([inst.nodes[j].noise.sd ** 2 for j in lin])
    k = lin.index(inst.target)
    mean_t, var_t = (A @ c[lin])[k], (A @ D @ A.T)[k, k]
    _, v, _ = lg_closed_form(inst, inst.observe(np.zeros((1, inst.d))))  # the posterior variance is constant
    v = float(v[0])
    thr = np.asarray(inst.thresholds)

    def probs(m):
        cdf = np.concatenate([[0.0], stats.norm.cdf((thr - m) / np.sqrt(v)), [1.0]])
        return np.clip(np.diff(cdf), 0.0, None)

    def log_loss(m):
        p = probs(m)
        return float(-(p * np.log(risk.clip_renorm(p[None, :])[0])).sum())

    dens = stats.norm(mean_t, np.sqrt(var_t - v)).pdf
    lo, hi = mean_t - 14 * np.sqrt(var_t), mean_t + 14 * np.sqrt(var_t)
    out = {}
    for name, f in (("log_loss", log_loss), ("error", lambda m: 1.0 - float(probs(m).max()))):
        out[name] = integrate.quad(lambda m: f(m) * dens(m), lo, hi, points=list(thr), epsabs=1e-14, epsrel=1e-12,
                                   limit=500)[0]
    return out
