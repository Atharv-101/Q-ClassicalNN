import tempfile
import unittest
from pathlib import Path

import torch

from qclassicalnn.color_experiment import (
    ARCHITECTURE, ColorReflectionClassifier, load_color_checkpoint,
)


class ColorReflectionClassifierTest(unittest.TestCase):
    def test_rgb_channels_survive_encoding(self):
        model = ColorReflectionClassifier()
        images = torch.zeros(2, 3, 32, 32)
        images[0, 0] = 1
        images[1, 2] = 1
        state = model.encode(images)
        self.assertEqual(state.shape, (2, 256))
        torch.testing.assert_close(state.norm(dim=1), torch.ones(2))
        self.assertFalse(torch.equal(state[0], state[1]))
        torch.testing.assert_close(model(images).sum(dim=1), torch.ones(2))

    def test_color_checkpoint_round_trip(self):
        model = ColorReflectionClassifier()
        images = torch.rand(1, 3, 32, 32)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "quantum.pt"
            torch.save({"architecture": ARCHITECTURE, "state_dict": model.state_dict()}, path)
            restored = load_color_checkpoint(path)
            torch.testing.assert_close(restored(images), model(images))


if __name__ == "__main__":
    unittest.main()
