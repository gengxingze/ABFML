"""Universal screened nuclear repulsion, in eV and Angstrom, on directed CSR edges."""

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

from abfml.config import ConfigError, as_float, check_unknown
from abfml.core.model import AtomicModel
from abfml.core.registry import ModelSpec, register_model
from abfml.core.types import ModelInput, ModelOutput


def _radii(cutoff, inner_cutoff, path):
    outer = as_float(cutoff, f"{path}.cutoff")
    inner = outer / 2 if inner_cutoff is None else as_float(inner_cutoff, f"{path}.inner_cutoff")
    if not math.isfinite(outer) or not 0 <= inner < outer:
        raise ConfigError(path, "ZBL requires finite radii with 0 <= inner_cutoff < cutoff")
    return outer, inner


@dataclass(frozen=True)
class ZBLConfig:
    type_map: tuple[int, ...]
    cutoff: float
    inner_cutoff: float

    @classmethod
    def from_dict(cls, raw, *, type_map, path="model"):
        if not isinstance(raw, Mapping):
            raise ConfigError(path, "expected a ZBL configuration object")
        allowed = {"cutoff", "inner_cutoff"}
        if path == "model":
            allowed.add("name")
        check_unknown(raw, allowed, path)
        outer, inner = _radii(raw.get("cutoff"), raw.get("inner_cutoff"), path)
        return cls(tuple(type_map), outer, inner)

    def check_model_cutoff(self, model_cutoff):
        path = "model.zbl.cutoff"
        if model_cutoff is None or not math.isfinite(model_cutoff):
            raise ConfigError(path, "ZBL requires a finite model cutoff")
        if self.cutoff > model_cutoff:
            raise ConfigError(path, f"ZBL cutoff {self.cutoff} exceeds model cutoff {model_cutoff}")

    def model_kwargs(self):
        return dict(type_map=list(self.type_map), cutoff=self.cutoff, inner_cutoff=self.inner_cutoff)


class ZBLRepulsion(nn.Module):
    """Return the half-pair sum for each center, including its periodic images."""

    def __init__(self, cutoff, inner_cutoff=None):
        super().__init__()
        self.cutoff, self.inner_cutoff = _radii(cutoff, inner_cutoff, "zbl")
        if self.cutoff > 2.5:
            warnings.warn(f"ZBL cutoff {self.cutoff:g} Å exceeds 2.5 Å", UserWarning, stacklevel=2)
        # Universal GPUMD screening coefficients, independent of the species pair.
        self.register_buffer("amplitudes", torch.tensor(
            [0.18175, 0.50986, 0.28022, 0.02817], dtype=torch.float64), persistent=False)
        self.register_buffer("decays", torch.tensor(
            [3.1998, 0.94229, 0.4029, 0.20162], dtype=torch.float64), persistent=False)

    def forward(self, inputs: ModelInput) -> torch.Tensor:
        centers, ptr, neighbors, vectors = inputs.require_neighbors()
        slots = torch.repeat_interleave(torch.arange(centers.numel(), device=ptr.device), ptr.diff())
        distances = torch.linalg.vector_norm(vectors, dim=1)
        active = distances < self.cutoff
        r = distances[active]
        if bool((r == 0).any()):
            raise ValueError("ZBL is singular for overlapping atoms at zero distance")
        slots = slots[active]
        numbers = inputs.atomic_numbers
        zi = numbers[centers[slots]].to(r.dtype)
        zj = numbers[neighbors[active]].to(r.dtype)
        x = r * 2.134563 * (zi.pow(0.23) + zj.pow(0.23))
        screen = (torch.exp(-x[:, None] * self.decays.to(r)) * self.amplitudes.to(r)).sum(dim=1)
        phase = (r - self.inner_cutoff).clamp_min(0) / (self.cutoff - self.inner_cutoff)
        switch = 0.5 * (1 + torch.cos(math.pi * phase))
        half_pair = 0.5 * 14.399645 * zi * zj * screen * switch / r
        return r.new_zeros(centers.numel()).index_add(0, slots, half_pair)


class ZBLModel(AtomicModel):
    capabilities = ("energy", "atomic_energies", "forces", "virial")

    def __init__(self, type_map, cutoff, inner_cutoff=None):
        super().__init__(type_map=type_map, cutoff=cutoff)
        self.repulsion = ZBLRepulsion(cutoff, inner_cutoff)

    def compute(self, inputs: ModelInput) -> ModelOutput:
        atomic = self.repulsion(inputs)
        return ModelOutput(energy=atomic.sum(), atomic_energies=atomic)


register_model("zbl", ModelSpec(ZBLModel, ZBLConfig))
