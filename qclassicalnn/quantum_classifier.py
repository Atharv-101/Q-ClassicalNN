"""An MNIST classifier whose only trainable parameters are quantum gate angles."""

import torch
from torch import nn
from torch.nn import functional as F

GRID = 7
N_QUBITS = 8
N_CLASSES = 10
N_BLOCKS = (GRID * GRID + N_QUBITS - 1) // N_QUBITS
WIRES = tuple(range(N_QUBITS))


def image_features(images):
    """Average 4×4 pixel tiles into a 7×7 grid."""
    return F.avg_pool2d(images, kernel_size=4).flatten(start_dim=1)


class QuantumDigitClassifier(nn.Module):
    def __init__(self):
        import pennylane as qml

        super().__init__()
        self.angles = nn.Parameter(0.3 * torch.randn(N_BLOCKS, N_QUBITS, 2))
        outcomes = torch.arange(2**N_QUBITS) * N_CLASSES // (2**N_QUBITS)
        self.register_buffer("readout", F.one_hot(outcomes, N_CLASSES).float(),
                             persistent=False)
        device = qml.device("default.qubit", wires=WIRES)
        self.circuit = qml.QNode(self._circuit, device, interface="torch",
                                 diff_method="backprop")

    @staticmethod
    def _circuit(inputs, angles):
        import pennylane as qml

        for block in range(N_BLOCKS):
            qml.AngleEmbedding(inputs[..., block, :], wires=WIRES, rotation="Y")
            for wire in WIRES:
                qml.RZ(angles[block, wire, 0], wires=wire)
                qml.RY(angles[block, wire, 1], wires=wire)
            # Shift the pairing each block to connect neighboring parts of the register.
            for wire in range(block % 2, N_QUBITS, 2):
                qml.CNOT(wires=(wire, (wire + 1) % N_QUBITS))
        return qml.probs(wires=WIRES)

    @staticmethod
    def encode(images):
        features = image_features(images)
        padded = F.pad(features, (0, N_BLOCKS * N_QUBITS - GRID * GRID))
        return (torch.pi * padded).reshape(-1, N_BLOCKS, N_QUBITS)

    def forward(self, images):
        probabilities = self.circuit(self.encode(images), self.angles)
        return probabilities.to(self.readout) @ self.readout

    def sampled_predictor(self, shots, seed):
        import pennylane as qml

        """Create a seeded sampler for an evaluation pass over multiple batches."""
        device = qml.device("default.qubit", wires=WIRES, seed=seed)
        circuit = qml.QNode(self._circuit, device, interface="torch", diff_method=None)
        circuit = qml.set_shots(circuit, shots=shots)

        def predict(images):
            # Sampling validates normalization more strictly than exact simulation.
            probabilities = circuit(self.encode(images.double()), self.angles.double())
            # PennyLane can squeeze the batch axis when sampling one image.
            return probabilities.reshape(images.shape[0], -1).to(self.readout) @ self.readout

        return predict

    def export_qasm(self, image):
        import pennylane as qml

        """Export one input circuit with measurements on all eight wires."""
        export = qml.to_openqasm(self.circuit, wires=WIRES, precision=9)
        with torch.no_grad():
            return export(self.encode(image.unsqueeze(0))[0], self.angles)
