"""Differentiable Smooth Overlap of Atomic Positions (SOAP) on CSR neighbors."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

from abfml.builtin.functions import type_lookup
from abfml.builtin.networks import SpeciesFittingNetwork
from abfml.config import ConfigError, as_bool, as_float, as_int, check_unknown, parse_network
from abfml.core.model import AtomicModel
from abfml.core.registry import ModelSpec, register_model
from abfml.core.types import ModelInput, ModelOutput


def _basis_limits(cutoff, sigma, n_max, l_max):
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be positive and finite")
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")
    if not 1 <= n_max <= 12:
        raise ValueError("n_max must be between 1 and 12")
    if not 0 <= l_max <= 8:
        raise ValueError("l_max must be between 0 and 8")


def _solid_harmonics(vectors: torch.Tensor, r_squared: torch.Tensor, l_max: int):
    """Return real, orthonormal r^l Y_lm as Cartesian polynomials, grouped by l."""
    x, y, z = vectors.unbind(dim=-1)
    components = [[] for _ in range(l_max + 1)]
    real, imag = torch.ones_like(x), torch.zeros_like(x)
    diagonal = 1
    for m in range(l_max + 1):
        # Strip (x + iy)^m from the associated Legendre solid harmonic.
        previous, current = None, torch.full_like(z, diagonal)
        for l in range(m, l_max + 1):
            scale = math.sqrt(
                (2 * l + 1) * math.factorial(l - m)
                / (4 * math.pi * math.factorial(l + m))
            )
            if m == 0:
                components[l].append(scale * current)
            else:
                term = (math.sqrt(2) * scale) * current
                components[l].extend((term * real, term * imag))
            if l == m:
                previous, current = current, (2 * m + 1) * z * current
            elif l < l_max:
                previous, current = current, (
                    (2 * l + 1) * z * current - (l + m) * r_squared * previous
                ) / (l - m + 1)
        if m < l_max:
            real, imag = real * x - imag * y, real * y + imag * x
            diagonal *= -(2 * m + 1)
    return [torch.stack(group, dim=-1) for group in components]


class SOAPDescriptor(nn.Module):
    """Project Gaussian neighbor densities and contract their species-resolved power spectra."""

    def __init__(self, type_map, cutoff, sigma=0.5, n_max=4, l_max=3, normalize=False):
        super().__init__()
        _basis_limits(cutoff, sigma, n_max, l_max)
        self.type_map = tuple(type_map)
        self.cutoff = float(cutoff)
        self.n_max = n_max
        self.l_max = l_max
        self.normalize = normalize
        self.register_buffer("type_lut", type_lookup(list(self.type_map)), persistent=False)

        # Work in units of the cutoff. For each l, orthonormalize r^l exp(-alpha r^2)
        # over [0, infinity) with measure r^2 dr. Gaussian projections are analytic.
        alpha = torch.logspace(0, math.log10(4 * n_max), n_max, dtype=torch.float64)
        powers = torch.arange(l_max + 1, dtype=torch.float64) + 1.5
        powers = powers[:, None, None]
        alpha_sum = alpha[:, None] + alpha[None, :]
        overlap = 0.5 * powers.lgamma().exp() * alpha_sum.pow(-powers)
        lower = torch.linalg.cholesky(overlap)
        whitening = torch.linalg.solve_triangular(lower, torch.eye(n_max, dtype=alpha.dtype)
                                                  .expand_as(lower), upper=False)
        contraction = 1.0 / (1.0 + 2.0 * alpha * (sigma / cutoff) ** 2)
        self.register_buffer("radial_decay", alpha * contraction, persistent=False)
        self.register_buffer("radial_projection",
                             whitening * contraction.pow(powers), persistent=False)

        channels = len(self.type_map) * n_max
        first, second = torch.triu_indices(channels, channels)
        self.register_buffer("pair_first", first, persistent=False)
        self.register_buffer("pair_second", second, persistent=False)
        # Preserve the full Gram inner product after storing just its upper triangle.
        self.register_buffer("pair_scale", (1 + (first != second)).to(alpha.dtype).sqrt(),
                             persistent=False)
        self.output_dim = (l_max + 1) * first.numel()

    def forward(self, inputs: ModelInput) -> tuple[torch.Tensor, torch.Tensor]:
        """Return power spectra [C, D] and center species indices [C]."""
        centers, ptr, neighbors, vectors = inputs.require_neighbors()
        numbers = inputs.atomic_numbers
        if bool(((numbers < 1) | (numbers >= self.type_lut.numel())).any()):
            raise ValueError("Atomic number is absent from type_map")
        atom_types = self.type_lut[numbers]
        if bool((atom_types < 0).any()):
            raise ValueError("Atomic number is absent from type_map")

        positions = vectors / self.cutoff
        r_squared = positions.square().sum(dim=-1)
        # C2 cutoff on neighbor centers. Ignore skin edges even if supplied by a caller.
        weights = (1.0 - r_squared).clamp_min(0.0).pow(3)
        primitives = torch.exp(-r_squared[:, None] * self.radial_decay.to(vectors))
        projections = self.radial_projection.to(vectors)
        n_centers, n_types = centers.numel(), len(self.type_map)
        slots = torch.repeat_interleave(torch.arange(n_centers, device=ptr.device),
                                        ptr[1:] - ptr[:-1], output_size=vectors.shape[0])
        edge_groups = slots * n_types + atom_types[neighbors]
        spectra = []
        for l, harmonics in enumerate(_solid_harmonics(positions, r_squared, self.l_max)):
            radial = (primitives @ projections[l].T) * weights[:, None]
            edge_coefficients = radial[:, :, None] * harmonics[:, None, :]
            coefficients = vectors.new_zeros(
                (n_centers * n_types, self.n_max, 2 * l + 1)
            ).index_add(0, edge_groups, edge_coefficients)
            coefficients = coefficients.reshape(n_centers, n_types * self.n_max, 2 * l + 1)
            gram = coefficients @ coefficients.transpose(-1, -2)
            powers = gram[:, self.pair_first, self.pair_second]
            spectra.append(powers * self.pair_scale.to(vectors) / math.sqrt(2 * l + 1))
        features = torch.cat(spectra, dim=-1)
        if self.normalize:
            features = features / features.square().sum(dim=-1, keepdim=True).clamp_min(1e-16).sqrt()
        return features, atom_types[centers]


class SOAPModel(AtomicModel):
    """Fit species-specific atomic energies to SOAP power spectra."""

    capabilities = ("energy", "atomic_energies", "forces", "virial")
    required_statistics = ("energy_shift",)

    def __init__(self, descriptor, hidden_layers, activation="tanh", bias=True,
                 residual=False, energy_shift=None):
        super().__init__(list(descriptor.type_map), descriptor.cutoff)
        self.descriptor = descriptor
        shifts = [0.0] * len(self.type_map) if energy_shift is None else energy_shift
        self.fitting = SpeciesFittingNetwork(
            len(self.type_map), [descriptor.output_dim, *hidden_layers],
            activation, bias, residual, list(shifts),
        )
        with torch.no_grad():
            self.fitting.layers[-1].bias.copy_(torch.as_tensor(shifts).reshape(-1, 1))

    def compute(self, inputs: ModelInput) -> ModelOutput:
        features, types = self.descriptor(inputs)
        energies = self.fitting(features, types).reshape(-1)
        return ModelOutput(energy=energies.sum(), atomic_energies=energies,
                           properties={"descriptors": features})


@dataclass(frozen=True)
class SOAPConfig:
    """Settings for SOAP projection and atomic-energy fitting."""

    type_map: tuple[int, ...]
    cutoff: float
    sigma: float
    n_max: int
    l_max: int
    normalize: bool
    hidden_layers: tuple[int, ...]
    activation: str
    bias: bool
    residual: bool

    @classmethod
    def from_dict(cls, raw, *, type_map, path="model"):
        check_unknown(raw, {"name", "descriptor", "fitting"}, path)
        descriptor = raw.get("descriptor")
        location = f"{path}.descriptor"
        if not isinstance(descriptor, Mapping):
            raise ConfigError(location, "must be an object")
        check_unknown(descriptor, {"cutoff", "sigma", "n_max", "l_max", "normalize"}, location)
        cutoff = as_float(descriptor.get("cutoff"), f"{location}.cutoff")
        sigma = as_float(descriptor.get("sigma", 0.5), f"{location}.sigma")
        n_max = as_int(descriptor.get("n_max", 4), f"{location}.n_max")
        l_max = as_int(descriptor.get("l_max", 3), f"{location}.l_max")
        normalize = as_bool(descriptor.get("normalize", False), f"{location}.normalize")
        try:
            _basis_limits(cutoff, sigma, n_max, l_max)
        except ValueError as error:
            raise ConfigError(location, str(error)) from error
        fitting = raw.get("fitting")
        if not isinstance(fitting, Mapping):
            raise ConfigError(f"{path}.fitting", "must be an object")
        network = parse_network(fitting, path=f"{path}.fitting")
        return cls(tuple(type_map), cutoff, sigma, n_max, l_max, normalize, *network)

    def model_kwargs(self):
        return {
            "descriptor": SOAPDescriptor(self.type_map, self.cutoff, self.sigma,
                                         self.n_max, self.l_max, self.normalize),
            "hidden_layers": self.hidden_layers,
            "activation": self.activation,
            "bias": self.bias,
            "residual": self.residual,
        }


register_model("soap", ModelSpec(SOAPModel, SOAPConfig))
