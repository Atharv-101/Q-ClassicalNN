import unittest

import pennylane as qml
import torch
from torch.nn import functional as F

from qclassicalnn.quantum_classifier import WIRES
from qclassicalnn.quantum_reflections import QuantumReflectionClassifier


class QuantumReflectionClassifierTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = QuantumReflectionClassifier()
        self.images = torch.rand(3, 1, 28, 28)

    def test_exact_and_sampled_class_probabilities(self):
        probabilities = self.model(self.images)
        torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(3))
        F.nll_loss(probabilities.log(), torch.tensor([1, 3, 9])).backward()
        self.assertTrue(torch.isfinite(self.model.axes.grad).all())
        self.assertTrue((self.model.axes.grad.norm(dim=1) > 0).all())

        sampled = self.model.sampled_predictor(shots=128, seed=7)(self.images[:1])
        self.assertEqual(sampled.shape, (1, 10))
        torch.testing.assert_close(sampled.sum(dim=1), torch.ones(1))
        torch.testing.assert_close(sampled * 128, (sampled * 128).round())

    def test_gate_decomposition_matches_exact_reflection(self):
        model = self.model.double()
        model.axes = torch.nn.Parameter(model.axes[:2].detach().clone())
        image = self.images[:1].double()
        circuit = qml.QNode(model.circuit, qml.device("default.qubit", wires=WIRES))
        with torch.no_grad():
            basis = circuit(model.encode(image)[0], F.normalize(model.axes, dim=1))
            torch.testing.assert_close(basis @ model.readout, model(image)[0])
        qasm = model.export_qasm(image[0])
        self.assertTrue(qasm.startswith("OPENQASM 2.0;"))
        self.assertEqual(qasm.count("measure "), len(WIRES))


if __name__ == "__main__":
    unittest.main()
