"""Reference dimers, CSR batching and the shared ZBL model option."""

import math
import json
from pathlib import Path
import tempfile
import unittest

import torch

import abfml.builtin
from abfml.core.registry import build_model, parse_options
from abfml.core.types import ModelInput
from abfml.interfaces.ase import ABFMLCalculator
from abfml.serialization import load_model, save_model
from tests.test_nep_conversion import pair_inputs
from tests.test_workflows import model_configs, training_fixture
from abfml.workflows.train import run


def reference(r, inner=1.0, outer=2.0):
    """O-H pair energy and its analytic radial derivative."""
    inv_length = 2.134563 * (8 ** 0.23 + 1)
    phi = dphi = 0.0
    for a, b in [(0.18175, 3.1998), (0.50986, 0.94229), (0.28022, 0.4029), (0.02817, 0.20162)]:
        term = a * math.exp(-b * r * inv_length)
        phi += term
        dphi -= term * b * inv_length
    if r >= outer:
        return 0.0, 0.0
    switch, ds = 1.0, 0.0
    if r > inner:
        freq = math.pi / (outer - inner)
        phase = freq * (r - inner)
        switch = (1 + math.cos(phase)) / 2
        ds = -freq * math.sin(phase) / 2
    prefactor = 14.399645 * 8 / r
    return prefactor * phi * switch, prefactor * ((dphi - phi / r) * switch + phi * ds)


class ZBLTest(unittest.TestCase):
    def test_analytic_energy_force_and_virial(self):
        model = build_model("zbl", type_map=[8, 1], cutoff=2).double()
        self.assertEqual(list(model.parameters()), [])
        for r in [0.55, 1.0, 1.35, 1.999, 2.0, 2.2]:
            with self.subTest(r=r):
                inputs = pair_inputs(r)
                inputs.atomic_virial = True
                out = model(inputs)
                e, de = reference(r)
                self.assertAlmostEqual(out.energy.item(), e, places=10)
                torch.testing.assert_close(out.atomic_energies, torch.full((2,), e/2, dtype=torch.float64))
                self.assertAlmostEqual(out.forces[0, 0].item(), de, places=10)
                self.assertAlmostEqual(out.forces[1, 0].item(), -de, places=10)
                self.assertAlmostEqual(out.virial[0, 0].item(), -r * de, places=10)
                torch.testing.assert_close(out.atomic_virial.sum(dim=0), out.virial)

    def test_batched_addition_with_permuted_centers(self):
        # One interacting heterodimer, one isolated atom; center slots differ from atom IDs.
        inputs = ModelInput(
            atomic_numbers=torch.tensor([8, 1, 29]), num_structures=2,
            center_indices=torch.tensor([2, 1, 0]), center_batch=torch.tensor([1, 0, 0]),
            atom_ptr=torch.tensor([0, 2, 3]), edge_ptr=torch.tensor([0, 0, 1, 2]),
            neighbor_indices=torch.tensor([0, 1]),
            edge_vectors=pair_inputs(1.3).edge_vectors.flip(0), atomic_virial=True)
        options = dict(name="lennard_jones", cutoff=3.0, epsilon=0.1, sigma=1.0)
        types = (8, 1, 29)
        def make_model(raw):
            return build_model(raw["name"], **parse_options(raw, type_map=types).model_kwargs()).double()
        base = make_model(options)(inputs)
        combined = make_model(dict(options, zbl={"cutoff": 2.0}))(inputs)
        zbl = make_model({"name": "zbl", "cutoff": 2})(inputs)
        for key in ("atomic_energies", "energy", "forces", "atomic_virial", "virial"):
            torch.testing.assert_close(getattr(combined, key), getattr(base, key) + getattr(zbl, key))
        self.assertEqual(combined.energy.shape, (2,))
        self.assertEqual(combined.energy[1].item(), 0.0)
        self.assertAlmostEqual(zbl.energy[0].item(), reference(1.3)[0], places=10)

    def test_empty_graph_and_zero_distance(self):
        model = build_model("zbl", type_map=[8, 1], cutoff=2)
        inputs = pair_inputs(1)
        inputs.edge_ptr = torch.tensor([0, 0, 0])
        inputs.neighbor_indices = torch.tensor([], dtype=torch.long)
        inputs.edge_vectors = torch.empty((0, 3), dtype=torch.float64)
        output = model(inputs)
        self.assertEqual(output.energy.item(), 0.)
        self.assertFalse(output.forces.any())
        with self.assertRaisesRegex(ValueError, "zero distance"):
            model(pair_inputs(0.0))

    def test_training_and_checkpoint_for_builtin_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, path = training_fixture(root)
            for base in model_configs():
                with self.subTest(model=base["name"]):
                    config["model"] = dict(base, zbl={"cutoff": 2.0})
                    config["output"]["dir"] = base["name"]
                    path.write_text(json.dumps(config), encoding="utf-8")
                    run(path, epochs=1)
                    directory = root / base["name"]
                    model = load_model(directory / "model.pt")
                    checkpoint = load_model(directory / "last.pt")
                    self.assertEqual(model.zbl.cutoff, 2.0)
                    inputs = pair_inputs(1.25)
                    inputs.atomic_numbers = torch.ones(2, dtype=torch.long)
                    result = model(inputs)
                    self.assertTrue(torch.isfinite(result.forces).all())
                    torch.testing.assert_close(result.energy, checkpoint(inputs).energy)

    def test_validation_and_standalone_precision(self):
        options = dict(name="lennard_jones", cutoff=3.0, epsilon=0.1, sigma=1.0)
        for bad in ({"cutoff": 3.1}, {"cutoff": -1}, {"cutoff": float("nan")},
                    {"cutoff": 2, "inner_cutoff": 2}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_options(dict(options, zbl=bad), type_map=(8,))
        with self.assertWarnsRegex(UserWarning, "2.5"):
            cfg = parse_options(dict(options, zbl={"cutoff": 3}), type_map=(8,))
            build_model(options["name"], **cfg.model_kwargs())
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "zbl.pt"
            zbl = build_model("zbl", type_map=[8, 1], cutoff=2).float()
            save_model(path, zbl, {"common": {"elements": ["O", "H"]}, "model": {"name": "zbl", "cutoff": 2}})
            self.assertEqual(ABFMLCalculator(path).dtype, torch.float32)
            torch.testing.assert_close(load_model(path)(pair_inputs(1.3)).energy, zbl(pair_inputs(1.3)).energy)
