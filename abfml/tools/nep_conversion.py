"""Exchange standard NEP4 energy potentials with GPUMD v5.9.1 (classic nep.txt)."""

import math
from numbers import Integral
from pathlib import Path

import numpy as np
import torch
from ase.data import atomic_numbers, chemical_symbols

from abfml.builtin.nep import NepModel
from abfml.core.registry import build_model, parse_options
from abfml.core.model import AtomicModel
from abfml.serialization import atomic_output, load_model, save_model


def _neighbor_capacity(values):
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError("max_neighbors must be a pair of radial and angular integers")
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in values):
        raise ValueError("max_neighbors must contain two positive integers")
    if values[0] > 819:
        raise ValueError("GPUMD v5.9.1 supports a radial max_neighbors of at most 819")
    return tuple(int(n) for n in values)


def _check_layout(type_map, cutoffs, basis, n_angular, angular_dim, descriptor_dim):
    # GPUMD v5.9.1 common.cuh and nep_utilities.cuh fix the element and work array sizes.
    if not type_map or any(not 1 <= z <= 94 for z in type_map):
        raise ValueError("GPUMD v5.9.1 supports element symbols H through Pu")
    if len(set(type_map)) != len(type_map):
        raise ValueError("Element symbols in the NEP4 header must be unique")
    if not all(math.isfinite(rc) for rc in cutoffs) or not 0 < cutoffs[1] <= cutoffs[0]:
        raise ValueError("GPUMD requires finite cutoffs with 0 < angular cutoff <= radial cutoff")
    if max(basis) > 16 or n_angular > 16:
        raise ValueError("GPUMD v5.9.1 requires basis_size and n_max_angular <= 16")
    if angular_dim > 90 or descriptor_dim > 103:
        raise ValueError("GPUMD v5.9.1 supports at most 90 angular and 103 total descriptors")


def _destination(source, destination):
    path = Path(destination)
    if not isinstance(source, AtomicModel) and Path(source).resolve() == path.resolve():
        raise ValueError("Source and destination must be different files")
    return path


def _parameter_blocks(model):
    """Views in on-disk order. The descriptor views have axes [n,k,center,neighbor]."""
    layer = model.fitting_network.layers[0]
    for species in range(model.num_types):
        yield layer.weight[species]
        yield layer.bias[species]
        yield model.fitting_network.output_layer.weight[species]
    yield model.output_bias
    yield model.radial_coefficients.permute(2, 3, 0, 1)
    yield model.angular_coefficients.permute(2, 3, 0, 1)
    yield model.scaler.q_scaler


def _check_parameters(values):
    if not np.isfinite(values).all() or (np.abs(values) > np.finfo(np.float32).max).any():
        raise ValueError("NEP4 parameters must be finite and representable in GPUMD float32")


def export_gpumd_nep(source, destination, *, max_neighbors=None) -> Path:
    """Write a GPUMD nep.txt from a native NepModel, model file, or training checkpoint.

    max_neighbors=(radial, angular) sets GPUMD neighbor-list capacities. By default
    use the imported capacities, or (200, 100) for models trained in ABFML.
    """
    path = _destination(source, destination)
    model = source if isinstance(source, AtomicModel) else load_model(source)
    if type(model) is not NepModel:
        raise ValueError("Only the built-in ABFML NEP energy model can be exported to GPUMD")
    if len(model.fitting_network.layers) != 1:
        raise ValueError("A standard GPUMD NEP4 potential requires a single hidden layer")
    _check_layout(model.type_map, (model.cutoff_radial, model.cutoff_angular),
                  (model.basis_size_radial, model.basis_size_angular), model.n_max_angular,
                  model.descriptor_dim - model.radial_dim, model.descriptor_dim)
    if max_neighbors is None:
        metadata = getattr(model, "file_metadata", {})
        max_neighbors = metadata.get("gpumd_max_neighbors", (200, 100))
    radial_capacity, angular_capacity = _neighbor_capacity(max_neighbors)
    symbols = " ".join(chemical_symbols[z] for z in model.type_map)
    # Historical files use 2 for the q222 flag. v5.9.1 treats a positive flag as enabled.
    orders = [model.l_max_3b, 2 * int(model.has_q_222), int(model.has_q_1111)]
    if model.has_q_112:
        orders.append(1)
    zbl = model.zbl
    if zbl is not None and zbl.cutoff > model.cutoff_angular:
        raise ValueError("GPUMD v5.9.1 evaluates ZBL on angular neighbors; ZBL cutoff exceeds angular cutoff")
    with atomic_output(path, binary=False) as stream:
        kind = "nep4" if zbl is None else "nep4_zbl"
        stream.write(f"{kind} {model.num_types} {symbols}\n")
        if zbl is not None:
            stream.write(f"zbl {zbl.inner_cutoff:.17g} {zbl.cutoff:.17g}\n")
        stream.write(f"cutoff {model.cutoff_radial:.17g} {model.cutoff_angular:.17g} "
                     f"{radial_capacity} {angular_capacity}\n")
        stream.write(f"n_max {model.n_max_radial} {model.n_max_angular}\n")
        stream.write(f"basis_size {model.basis_size_radial} {model.basis_size_angular}\n")
        stream.write("l_max " + " ".join(map(str, orders)) + "\n")
        stream.write(f"ANN {model.fitting_network.network_size[1]} 0\n")
        for block in _parameter_blocks(model):
            values = block.detach().to(device="cpu", dtype=torch.float64).reshape(-1).numpy()
            _check_parameters(values)
            np.savetxt(stream, values, fmt="%.17g")
    return path


def _read_fields(records, keyword, counts=None):
    fields = next(records, [])
    if not fields or fields[0] != keyword:
        actual = fields[0] if fields else "end of file"
        raise ValueError(f"Expected GPUMD '{keyword}' header, found '{actual}'")
    values = fields[1:]
    if counts is not None and len(values) not in counts:
        raise ValueError(f"Invalid number of values in GPUMD '{keyword}' header")
    return values


def _read_header(records):
    header = next(records, [])
    if not header or header[0] not in {"nep4", "nep4_zbl"}:
        raise ValueError("Expected classic GPUMD nep4 or nep4_zbl header")
    species = header[1:]
    if len(species) < 2 or int(species[0]) != len(species) - 1:
        raise ValueError("NEP4 element count must match the number of element symbols")
    elements = species[1:]
    type_map = tuple(atomic_numbers.get(symbol, 0) for symbol in elements)

    zbl = None
    if header[0] == "nep4_zbl":
        radii = _read_fields(records, "zbl", (2, 3))
        if len(radii) == 3:
            raise ValueError("Typewise GPUMD ZBL cutoffs are not supported")
        inner, outer = map(float, radii)
        if inner == outer == 0:
            raise ValueError("Flexible GPUMD ZBL parameters are not supported")
        zbl = {"inner_cutoff": inner, "cutoff": outer}
    cutoff = _read_fields(records, "cutoff", (4, 2 * len(elements) + 2))
    radial, angular = map(float, cutoff[:2])
    for i in range(2, len(cutoff) - 2, 2):
        if (float(cutoff[i]), float(cutoff[i + 1])) != (radial, angular):
            raise ValueError("ABFML requires common cutoffs; element-dependent cutoffs differ")
    capacity = _neighbor_capacity(tuple(map(int, cutoff[-2:])))
    nr, na = map(int, _read_fields(records, "n_max", (2,)))
    kr, ka = map(int, _read_fields(records, "basis_size", (2,)))
    orders = list(map(int, _read_fields(records, "l_max", range(3, 8))))
    if any(orders[4:]):
        raise ValueError("ABFML does not implement the q_123, q_233 or q_134 NEP4 channels")
    hidden, second = map(int, _read_fields(records, "ANN", (2,)))
    if second != 0:
        raise ValueError("A standard GPUMD NEP4 potential requires ANN <hidden> 0")
    options = dict(name="nep", cutoff_radial=radial, cutoff_angular=angular,
                   n_max_radial=nr, n_max_angular=na, basis_size_radial=kr, basis_size_angular=ka,
                   l_max=orders[:4], num_neurons=hidden)
    if zbl is not None:
        if zbl["cutoff"] > angular:
            raise ValueError("GPUMD v5.9.1 evaluates ZBL on angular neighbors; ZBL cutoff exceeds angular cutoff")
        options["zbl"] = zbl
    config = parse_options(options, type_map=type_map)
    angular_dim = (na + 1) * (orders[0] + sum(flag > 0 for flag in orders[1:4]))
    dim = nr + 1 + angular_dim
    _check_layout(type_map, (radial, angular), (kr, ka), na, angular_dim, dim)
    num_types = len(elements)
    count = (dim + 2) * hidden * num_types + 1 + dim
    count += num_types**2 * ((nr + 1) * (kr + 1) + (na + 1) * (ka + 1))
    return config, {"common": {"elements": elements}, "model": options}, capacity, count


def _scalar_values(records):
    for fields in records:
        if len(fields) != 1:
            raise ValueError("Expected one NEP4 parameter per line")
        yield float(fields[0])


def import_gpumd_nep(source, destination) -> Path:
    """Write a loadable float64 ABFML inference model from a classic NEP4 text file."""
    path = _destination(source, destination)
    with Path(source).open(encoding="utf-8-sig") as stream:
        fields = (line.partition("#")[0].split() for line in stream)
        records = (row for row in fields if row)
        config, raw_config, capacity, expected = _read_header(records)
        values = np.fromiter(_scalar_values(records), dtype=np.float64)
    if values.size != expected:
        raise ValueError(f"Expected {expected} NEP4 parameters and scalers, found {values.size}")
    _check_parameters(values)
    flat = torch.from_numpy(values)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model = build_model("nep", **config.model_kwargs()).double()
        offset = 0
        for block in _parameter_blocks(model):
            end = offset + block.numel()
            block.copy_(flat[offset:end].reshape(block.shape))
            offset = end
    model.file_metadata = {"gpumd_max_neighbors": capacity}
    save_model(path, model, raw_config)
    return path
