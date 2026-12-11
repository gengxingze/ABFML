"""Interoperability checks for the GPUMD NEP4 energy-potential format."""

import tempfile
import unittest
from pathlib import Path

import torch

import abfml.builtin  # Register the builtin model for loading standard model files.
from abfml.builtin.zbl import ZBLRepulsion
from abfml.core.registry import build_model, parse_options
from abfml.core.types import ModelInput
from abfml.serialization import load_model, save_model
from abfml.tools.nep_conversion import export_gpumd_nep, import_gpumd_nep


def dimer_potential():
    header = [
        "nep4 2 O H", "cutoff 4.125 3.25 40 20", "n_max 1 1", "basis_size 1 1",
        "l_max 2 0 0", "ANN 2 0",
    ]
    # Two species-specific networks of 16 parameters, one shared bias, then 32
    # coefficients in (radial/angular, n, k, center type, neighbor type) order.
    weights = [((i * 37) % 73 - 36) / 64 for i in range(65)]
    scalers = [0.75, 1.25, 1.5, 1.75, 2.0, 2.25]
    return header + [str(value) for value in weights + scalers]


def pair_inputs(separation):
    return ModelInput(
        atomic_numbers=torch.tensor([8, 1]),
        center_indices=torch.tensor([0, 1]),
        edge_ptr=torch.tensor([0, 1, 2]),
        neighbor_indices=torch.tensor([1, 0]),
        edge_vectors=torch.tensor([[separation, 0, 0], [-separation, 0, 0]], dtype=torch.float64),
    )


class NepConversionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.text = self.root / "nep.txt"
        self.model_path = self.root / "model.pt"

    def test_import_dimer_against_independent_reference_and_reexport(self):
        lines = dimer_potential()
        self.text.write_text("\n".join(lines) + "\n", encoding="utf-8")
        import_gpumd_nep(self.text, self.model_path)
        model = load_model(self.model_path).double()
        self.assertEqual(tuple(model.type_map), (8, 1))

        # For a single neighbor q_nl = (2l+1) g_n(r)^2 / (4*pi). Reference site
        # energies use this scalar formula and the GPUMD tanh network (subtract
        # both biases). F_O,x is its total energy's complex-step derivative in r.
        references = [
            (1.25, [0.07036049098646038, 0.16395895126840054], -0.006818936634005184),
            (3.65, [0.09972591723540067, 0.14669698300777230], 0.003203188589185445),
        ]
        for separation, site_energies, force in references:
            with self.subTest(separation=separation):
                output = model(pair_inputs(separation))
                torch.testing.assert_close(
                    output.atomic_energies, torch.tensor(site_energies, dtype=torch.float64),
                    rtol=0, atol=2e-10,
                )
                torch.testing.assert_close(
                    output.forces, torch.tensor([[force, 0, 0], [-force, 0, 0]], dtype=torch.float64),
                    rtol=0, atol=2e-10,
                )
        reexport = self.root / "roundtrip.txt"
        export_gpumd_nep(self.model_path, reexport)
        exported = reexport.read_text(encoding="utf-8").splitlines()
        self.assertEqual(exported[0].split(), ["nep4", "2", "O", "H"])
        self.assertEqual([float(n) for n in exported[1].split()[1:]], [4.125, 3.25, 40, 20])
        self.assertEqual([float(n) for n in exported[6:]], [float(n) for n in lines[6:]])

    def test_universal_zbl_roundtrip(self):
        lines = dimer_potential()
        self.text.write_text("\n".join(lines))
        import_gpumd_nep(self.text, self.model_path)
        base = load_model(self.model_path)
        # Distinct inner radius must survive file exchange.
        lines[:1] = ["nep4_zbl 2 O H", "zbl 0.7 2"]
        self.text.write_text("\n".join(lines))
        import_gpumd_nep(self.text, self.model_path)
        combined = load_model(self.model_path)
        zbl = build_model("zbl", type_map=[8, 1], cutoff=2, inner_cutoff=0.7).double()
        export_gpumd_nep(combined, self.text)
        kind, radii = self.text.read_text().splitlines()[:2]
        self.assertEqual(kind, lines[0])
        keyword, inner, outer = radii.split()
        self.assertEqual((keyword, float(inner), float(outer)), ("zbl", 0.7, 2.0))
        import_gpumd_nep(self.text, self.model_path)
        restored = load_model(self.model_path)
        for r in (0.6, 1.25, 2.1):
            pure, repulsion = base(pair_inputs(r)), zbl(pair_inputs(r))
            for model in (combined, restored):
                out = model(pair_inputs(r))
                for name in ("energy", "forces", "virial", "atomic_energies"):
                    torch.testing.assert_close(getattr(out, name), getattr(pure, name) + getattr(repulsion, name))

    def save_abfml_model(self, widths):
        options = {
            "name": "nep", "cutoff_radial": 4.25, "cutoff_angular": 3.125,
            "n_max_radial": 3, "n_max_angular": 1, "basis_size_radial": 2,
            "basis_size_angular": 4, "l_max": [8, 1, 1, 1], "hidden_layers": widths,
        }
        config = parse_options(options, type_map=(8, 1))
        model = build_model("nep", **config.model_kwargs()).double().eval()
        with torch.no_grad():
            model.output_bias.fill_(-0.1234567890123)
            model.scaler.q_scaler.copy_(torch.linspace(0.5, 2.5, model.descriptor_dim, dtype=torch.float64))
        save_model(self.model_path, model, {"common": {"elements": ["O", "H"]}, "model": options})
        return model

    def test_native_l8_model_roundtrip(self):
        original = self.save_abfml_model([3])
        export_gpumd_nep(self.model_path, self.text, max_neighbors=(56, 24))
        header = self.text.read_text().splitlines()[:6]
        self.assertEqual(header[1].split()[-2:], ["56", "24"])
        self.assertEqual(header[4], "l_max 8 2 1 1")
        converted = self.root / "roundtrip.pt"
        import_gpumd_nep(self.text, converted)
        restored = load_model(converted).double()
        self.assertEqual(original.descriptor_dim, restored.descriptor_dim)
        for name, tensor in original.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[name], tensor, rtol=0, atol=0)
        reference = original(pair_inputs(1.54))
        result = restored(pair_inputs(1.54))
        for attribute in ("energy", "atomic_energies", "forces", "virial"):
            torch.testing.assert_close(getattr(result, attribute), getattr(reference, attribute),
                                       rtol=2e-10, atol=2e-10)

    def test_bad_inputs_preserve_destination(self):
        valid = dimer_potential()
        invalid = {
            "missing ZBL radii": ["nep4_zbl 2 O H", *valid[1:]],
            "flexible ZBL": ["nep4_zbl 2 O H", "zbl 0 0", *valid[1:]],
            "typewise ZBL": ["nep4_zbl 2 O H", "zbl 0 2 0.7", *valid[1:]],
            "incomplete GPUMD angular list": ["nep4_zbl 2 O H", "zbl 1 3.5", *valid[1:]],
            "duplicate species": ["nep4 2 H H", *valid[1:]],
            "unequal type cutoffs": [valid[0], "cutoff 4.125 3.25 4.0 3.25 40 20", *valid[2:]],
            "unsupported channel": [*valid[:4], "l_max 2 0 0 0 1", *valid[5:]],
            "missing scaler": valid[:-1],
            "trailing parameter": [*valid, "99.5"],
            "nonfinite scaler": [*valid[:-1], "nan"],
        }
        self.model_path.write_bytes(b"original model")
        for case, lines in invalid.items():
            with self.subTest(case=case):
                self.text.write_text("\n".join(lines) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    import_gpumd_nep(self.text, self.model_path)
                self.assertEqual(self.model_path.read_bytes(), b"original model")

        self.save_abfml_model([4, 3])
        self.text.write_bytes(b"original potential")
        with self.assertRaises(ValueError):
            export_gpumd_nep(self.model_path, self.text, max_neighbors=(32, 16))
        self.assertEqual(self.text.read_bytes(), b"original potential")

        model = self.save_abfml_model([3])
        model.zbl = ZBLRepulsion(2.4)
        model.cutoff_angular = 2.0
        with self.assertRaisesRegex(ValueError, "exceeds angular cutoff"):
            export_gpumd_nep(model, self.text)
        self.assertEqual(self.text.read_bytes(), b"original potential")

        model = self.save_abfml_model([3])
        model.scaler.q_scaler[-1] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            export_gpumd_nep(model, self.text)
        self.assertEqual(self.text.read_bytes(), b"original potential")
