import unittest

from qclassicalnn.hardware import digit_probabilities


class HardwareReadoutTest(unittest.TestCase):
    def test_reverses_qiskit_bit_order_before_grouping(self):
        counts = {"00000001": 40, "10000000": 24}
        reflections = digit_probabilities(counts, "reflections")
        original = digit_probabilities(counts, "angle")
        self.assertEqual(reflections[8], 40 / 64)  # Wire 0 gives model basis index 128.
        self.assertEqual(reflections[1], 24 / 64)
        self.assertEqual(original[5], 40 / 64)
        self.assertEqual(original[0], 24 / 64)

    def test_empty_and_wrong_width_counts_are_invalid(self):
        with self.assertRaises(ValueError):
            digit_probabilities({}, "reflections")
        with self.assertRaises(ValueError):
            digit_probabilities({"111": 4}, "reflections")


if __name__ == "__main__":
    unittest.main()
