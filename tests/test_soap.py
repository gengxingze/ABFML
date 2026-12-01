"""Check analytic SOAP coefficients and multicomponent CSR behavior."""

import math
import unittest

import torch

from abfml.builtin.soap import SOAPDescriptor, SOAPModel
from abfml.core.types import ModelInput


class SOAPTest(unittest.TestCase):
    @staticmethod
    def environment(vectors, neighbors=(1, 2, 3)):
        return ModelInput(atomic_numbers=[8, 1, 8, 1], center_indices=[0],
                          edge_ptr=[0, len(neighbors)], neighbor_indices=neighbors,
                          edge_vectors=vectors)

    def test_single_gaussian_projection(self):
        descriptor = SOAPDescriptor([8, 1], cutoff=4., sigma=0.5, n_max=1, l_max=0)
        vector = torch.tensor([[1., 0., 0.]], dtype=torch.float64)
        features, types = descriptor(self.environment(vector, (1,)))
        squared = (1. / 4.) ** 2
        overlap = math.gamma(1.5) / (2 * 2 ** 1.5)
        contraction = 1 / (1 + 2 * (0.5 / 4.) ** 2)
        # For a single Gaussian the only occupied channel is hydrogen.
        expected = ((1 - squared) ** 3 * contraction ** 1.5
                    * math.exp(-squared * contraction) / math.sqrt(4 * math.pi * overlap)) ** 2
        torch.testing.assert_close(features, vector.new_tensor([[0., 0., expected]]))
        self.assertEqual(types.tolist(), [0])

    def test_rotation_permutation_and_skin_edges(self):
        descriptor = SOAPDescriptor([8, 1], cutoff=4., n_max=3, l_max=8, normalize=True)
        vectors = torch.tensor([[.2, .8, 1.1], [1.3, .5, .2], [0., 0., 4.2]], dtype=torch.float64)
        rotation, _ = torch.linalg.qr(vectors + torch.eye(3, dtype=vectors.dtype))
        reference = descriptor(self.environment(vectors))[0]
        rotated = descriptor(self.environment(vectors[[1, 0, 2]] @ rotation, (2, 1, 3)))[0]
        without_skin = descriptor(self.environment(vectors[:2], (1, 2)))[0]
        torch.testing.assert_close(rotated, reference, atol=1.e-12, rtol=1.e-11)
        torch.testing.assert_close(without_skin, reference)
        torch.testing.assert_close(reference.norm(dim=-1), vectors.new_ones(1))

    def test_force_loss_backward_and_empty_graph(self):
        descriptor = SOAPDescriptor([8, 1], cutoff=4., n_max=2, l_max=3)
        model = SOAPModel(descriptor, [5]).double()
        vectors = torch.tensor([[0., 0., 1.1], [1.3, .5, .2], [0., 0., 4.]], dtype=torch.float64)
        inputs = self.environment(vectors)
        inputs.atomic_virial = True
        output = model(inputs)
        output.forces.square().sum().backward()
        gradient = model.fitting.layers[0].weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0.)
        torch.testing.assert_close(output.virial, output.atomic_virial.sum(dim=0))
        isolated = model(self.environment(vectors[:0].detach(), ()))
        torch.testing.assert_close(isolated.forces, torch.zeros_like(isolated.forces))
        torch.testing.assert_close(isolated.virial, torch.zeros_like(isolated.virial))
