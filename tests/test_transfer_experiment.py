import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from qclassicalnn.transfer_experiment import DressedClassifier, split_indices, task_loader


class DressedClassifierTest(unittest.TestCase):
    def test_quantum_head_is_trainable_for_single_and_batched_features(self):
        torch.manual_seed(7)
        model = DressedClassifier(10, 5, quantum=True)
        features = torch.rand(3, 512)
        self.assertEqual(model(features[:1]).shape, (1, 10))
        logits = model(features)
        self.assertEqual(logits.shape, (3, 10))
        F.cross_entropy(logits, torch.tensor([0, 1, 2])).backward()
        self.assertGreater(model.middle.weights.grad.norm().item(), 0)
        self.assertTrue(torch.isfinite(model.middle.weights.grad).all())

    def test_binary_split_excludes_validation_and_remaps_labels(self):
        targets = torch.tensor([3, 5, 4, 3, 5, 3, 5])
        dataset = SimpleNamespace(targets=targets)
        training, validation = split_indices(dataset, (3, 5), 2, 1)
        self.assertEqual(training.tolist(), [0, 3, 1, 4])
        self.assertEqual(validation.tolist(), [5, 6])
        loader = task_loader(TensorDataset(torch.zeros(7, 512), targets), (3, 5), 8)
        self.assertEqual(next(iter(loader))[1].tolist(), [0, 1, 0, 1, 0, 1])


if __name__ == "__main__":
    unittest.main()
