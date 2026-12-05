import unittest

import torch
from torch.nn import functional as F

from qclassicalnn.quantum_classifier import N_BLOCKS, N_CLASSES, N_QUBITS, QuantumDigitClassifier


class QuantumDigitClassifierTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = QuantumDigitClassifier()
        self.images = torch.rand(3, 1, 28, 28)

    def test_gate_angles_learn_from_batched_class_probabilities(self):
        self.assertEqual(list(dict(self.model.named_parameters())), ["angles"])
        probabilities = self.model(self.images)
        self.assertEqual(probabilities.shape, (3, N_CLASSES))
        torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(3))

        loss = F.nll_loss(probabilities.log(), torch.tensor([0, 4, 9]))
        loss.backward()
        gradients = self.model.angles.grad
        self.assertEqual(gradients.shape, (N_BLOCKS, N_QUBITS, 2))
        self.assertTrue(torch.isfinite(gradients).all())
        self.assertTrue((gradients.abs().sum(dim=(1, 2)) > 0).all())

    def test_sampled_probabilities_and_export_use_the_same_register(self):
        shots = 128
        with torch.no_grad():
            predict = self.model.sampled_predictor(shots=shots, seed=7)
            sampled = predict(self.images)
            single = predict(self.images[:1])
        self.assertEqual(sampled.shape, (3, N_CLASSES))
        self.assertEqual(single.shape, (1, N_CLASSES))
        torch.testing.assert_close(single.sum(dim=1), torch.ones(1))
        torch.testing.assert_close(sampled.sum(dim=1), torch.ones(3))
        torch.testing.assert_close(sampled * shots, (sampled * shots).round())

        qasm = self.model.export_qasm(self.images[0])
        self.assertTrue(qasm.startswith("OPENQASM 2.0;"))
        self.assertIn(f"qreg q[{N_QUBITS}];", qasm)
        self.assertEqual(qasm.count("measure "), N_QUBITS)


if __name__ == "__main__":
    unittest.main()
