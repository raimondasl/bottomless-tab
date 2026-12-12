"""Building blocks of an SCM node: additive noise, monotone feature warps, and mechanisms.

Exactness contract (PLAN §5.1, plus review finding B5):
- noise is additive, independent of the parents and of other nodes, with a known non-degenerate density;
- warps are strictly monotone, smooth and invertible, and are observational only: children consume the
  latent value, the feature column shows the warped value;
- every mechanism is a deterministic function of its parents' latent values.

Mechanisms expose ``varying(fixed, j, z)``: the mechanism evaluated with input ``j`` replaced by each
value of a per-row grid ``z``. The oracle uses it to evaluate a child's likelihood as a function of the
target's latent value without materialising the full input tensor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit, gammaln

# ---------------------------------------------------------------------------------------------- noise

NOISE_FAMILIES = ("gaussian", "laplace", "student_t")


@dataclass(frozen=True)
class Noise:
    """Additive noise with standard deviation ``sd``. Student-t needs ``nu > 2`` (finite variance)."""

    family: str
    sd: float
    nu: float | None = None

    def __post_init__(self) -> None:
        if self.family not in NOISE_FAMILIES:
            raise ValueError(f"unknown noise family {self.family!r}")
        if not (self.sd > 0 and math.isfinite(self.sd)):
            raise ValueError("noise sd must be positive and finite")
        if self.family == "student_t" and not (self.nu is not None and math.isfinite(self.nu) and self.nu > 2):
            raise ValueError("student_t noise needs a finite nu > 2")

    @property
    def scale(self) -> float:
        if self.family == "gaussian":
            return self.sd
        if self.family == "laplace":
            return self.sd / math.sqrt(2.0)
        return self.sd * math.sqrt((self.nu - 2.0) / self.nu)

    def logpdf(self, u: np.ndarray) -> np.ndarray:
        s = self.scale
        if self.family == "gaussian":
            return -0.5 * (u / s) ** 2 - math.log(s) - 0.5 * math.log(2.0 * math.pi)
        if self.family == "laplace":
            return -np.abs(u) / s - math.log(2.0 * s)
        nu = self.nu
        const = gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * math.log(nu * math.pi) - math.log(s)
        return const - 0.5 * (nu + 1.0) * np.log1p((u / s) ** 2 / nu)

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        s = self.scale
        if self.family == "gaussian":
            return s * rng.standard_normal(size)
        if self.family == "laplace":
            return rng.laplace(0.0, s, size)
        return s * rng.standard_t(self.nu, size)

    def to_dict(self) -> dict:
        d = {"family": self.family, "sd": self.sd}
        if self.nu is not None:
            d["nu"] = self.nu
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Noise":
        return cls(d["family"], float(d["sd"]), None if d.get("nu") is None else float(d["nu"]))


# ---------------------------------------------------------------------------------------------- warps

WARP_KINDS = ("identity", "affine", "exp", "sinh")


@dataclass(frozen=True)
class Warp:
    """Strictly monotone observational warp x = g(z).

    identity: x = z;  affine: x = a z + b (a != 0);  exp: x = exp(a z) (a > 0);  sinh: x = sinh(a z) / a (a > 0).
    """

    kind: str = "identity"
    a: float = 1.0
    b: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in WARP_KINDS:
            raise ValueError(f"unknown warp {self.kind!r}")
        if not (math.isfinite(self.a) and math.isfinite(self.b)):
            raise ValueError("warp parameters must be finite")
        if self.kind == "affine" and self.a == 0:
            raise ValueError("affine warp needs a != 0")
        if self.kind in ("exp", "sinh") and not self.a > 0:
            raise ValueError(f"{self.kind} warp needs a > 0")

    def forward(self, z: np.ndarray) -> np.ndarray:
        if self.kind == "identity":
            return np.asarray(z, dtype=float).copy()
        if self.kind == "affine":
            return self.a * z + self.b
        if self.kind == "exp":
            return np.exp(self.a * z)
        return np.sinh(self.a * z) / self.a

    def inverse(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "identity":
            return np.asarray(x, dtype=float).copy()
        if self.kind == "affine":
            return (x - self.b) / self.a
        if self.kind == "exp":
            return np.log(x) / self.a
        return np.arcsinh(self.a * x) / self.a

    def to_dict(self) -> dict:
        return {"kind": self.kind, "a": self.a, "b": self.b}

    @classmethod
    def from_dict(cls, d: dict) -> "Warp":
        return cls(d["kind"], float(d.get("a", 1.0)), float(d.get("b", 0.0)))


# ----------------------------------------------------------------------------------------- mechanisms

MECHANISM_KINDS = ("linear", "tanh", "mlp", "product", "threshold")


@dataclass
class Mechanism:
    """f(pa) = scale * (raw(pa) - shift). ``shift`` and ``scale`` standardise the output at generation."""

    kind: str
    n_inputs: int
    params: dict = field(default_factory=dict)
    shift: float = 0.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.kind not in MECHANISM_KINDS:
            raise ValueError(f"unknown mechanism {self.kind!r}")
        self._arrays = {k: np.asarray(v, dtype=float) for k, v in self.params.items() if k != "pairs"}
        self._pairs = [(int(i), int(k), float(q)) for i, k, q in self.params.get("pairs", [])]
        self.check()

    def check(self) -> None:
        """Parameter shapes, index ranges and finiteness (review finding: invalid cards were accepted)."""
        p, A = self.n_inputs, self._arrays
        if p < 1:
            raise ValueError("mechanisms need at least one input")
        if not (math.isfinite(self.shift) and math.isfinite(self.scale)):
            raise ValueError("shift and scale must be finite")
        expected = {"linear": {"w": (p,), "b": ()}, "tanh": {"w": (p,), "b": ()}, "threshold": {"w": (p,), "b": ()},
                    "product": {"w": (p,), "b": ()}}
        if self.kind == "mlp":
            h = A["v"].shape[0] if "v" in A else -1
            expected = {"mlp": {"W": (p, h), "c": (h,), "v": (h,)}}
        for name, shape in expected[self.kind].items():
            if name not in A or A[name].shape != shape:
                raise ValueError(f"{self.kind}: parameter {name} must have shape {shape}")
            if not np.all(np.isfinite(A[name])):
                raise ValueError(f"{self.kind}: parameter {name} must be finite")
        for i, k, q in self._pairs:
            if not (0 <= i <= k < p and math.isfinite(q)):
                raise ValueError("product pairs need 0 <= i <= k < n_inputs and a finite coefficient")
        if self.kind != "product" and self._pairs:
            raise ValueError("only product mechanisms have pairs")

    # raw evaluation ------------------------------------------------------------------------------
    def raw(self, P: np.ndarray) -> np.ndarray:
        """P has shape [..., n_inputs]."""
        A = self._arrays
        if self.kind == "linear":
            return P @ A["w"] + A["b"]
        if self.kind == "tanh":
            return np.tanh(P @ A["w"] + A["b"])
        if self.kind == "threshold":
            return expit(P @ A["w"] + A["b"])
        if self.kind == "mlp":
            return np.tanh(P @ A["W"] + A["c"]) @ A["v"]
        out = P @ A["w"] + A["b"]
        for i, k, q in self._pairs:
            out = out + q * P[..., i] * P[..., k]
        return out

    def raw_varying(self, fixed: np.ndarray, j: int, z: np.ndarray) -> np.ndarray:
        """raw() with input j set to each entry of z. fixed: [r, n_inputs] (column j ignored); z: [r, N]."""
        A = self._arrays
        if self.kind in ("linear", "tanh", "threshold"):
            w = A["w"]
            base = fixed @ w - fixed[:, j] * w[j] + A["b"]
            pre = base[:, None] + z * w[j]
            if self.kind == "linear":
                return pre
            return np.tanh(pre) if self.kind == "tanh" else expit(pre)
        if self.kind == "mlp":
            W = A["W"]
            base = fixed @ W - fixed[:, j : j + 1] * W[j] + A["c"]  # [r, h]
            hidden = np.tanh(base[:, None, :] + z[:, :, None] * W[j])  # [r, N, h]
            return hidden @ A["v"]
        w = A["w"]
        base = fixed @ w - fixed[:, j] * w[j] + A["b"]
        out = base[:, None] + z * w[j]
        for i, k, q in self._pairs:
            if i == j and k == j:
                out = out + q * z * z
            elif i == j:
                out = out + q * z * fixed[:, k : k + 1]
            elif k == j:
                out = out + q * fixed[:, i : i + 1] * z
            else:
                out = out + (q * fixed[:, i] * fixed[:, k])[:, None]
        return out

    # standardised evaluation ---------------------------------------------------------------------
    def __call__(self, P: np.ndarray) -> np.ndarray:
        return self.scale * (self.raw(P) - self.shift)

    def varying(self, fixed: np.ndarray, j: int, z: np.ndarray) -> np.ndarray:
        return self.scale * (self.raw_varying(fixed, j, z) - self.shift)

    # serialisation -------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        params = {}
        for k, v in self.params.items():
            params[k] = [list(p) for p in v] if k == "pairs" else np.asarray(v, dtype=float).tolist()
        return {"kind": self.kind, "n_inputs": self.n_inputs, "params": params,
                "shift": self.shift, "scale": self.scale}

    @classmethod
    def from_dict(cls, d: dict) -> "Mechanism":
        return cls(d["kind"], int(d["n_inputs"]), d["params"], float(d["shift"]), float(d["scale"]))
