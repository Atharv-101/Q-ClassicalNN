"""Amplitude-encoded MNIST classifier with trainable quantum reflections."""

import torch
from torch import nn
from torch.nn import functional as F

from qclassicalnn.quantum_classifier import N_CLASSES, WIRES, QuantumDigitClassifier

GRID = 14
STATE_SIZE = 2 ** len(WIRES)
N_REFLECTIONS = 28


class QuantumReflectionClassifier(nn.Module):
    """Apply real unitary reflections, then group computational-basis probabilities."""

    def __init__(self):
        super().__init__()
        self.axes = nn.Parameter(torch.randn(N_REFLECTIONS, STATE_SIZE))
        groups = torch.arange(STATE_SIZE) % N_CLASSES
        self.register_buffer("readout", F.one_hot(groups, N_CLASSES).float(), persistent=False)

    @staticmethod
    def features(images):
        return F.avg_pool2d(images, kernel_size=2).flatten(start_dim=1)

    def encode(self, images):
        centered = self.features(images) - 0.13
        padded = F.pad(centered, (0, STATE_SIZE - GRID * GRID), value=0.23)
        return F.normalize(padded, dim=1)

    def forward(self, images):
        # Exact statevector simulation of H(v) = I - 2 vvᵀ, without dense gate matrices.
        state = self.encode(images)
        for axis in F.normalize(self.axes, dim=1).unbind():
            state = state - 2 * (state @ axis).unsqueeze(1) * axis
        return state.square() @ self.readout

    def sampled_predictor(self, shots, seed):
        # Draw from the exact Born distribution of the ideal circuit. Grouping outcomes
        # before sampling is equivalent to grouping counts after sampling the register.
        generator = torch.Generator(device=self.axes.device).manual_seed(seed)

        @torch.no_grad()
        def predict(images):
            probabilities = self(images)
            outcomes = torch.multinomial(probabilities, shots, replacement=True, generator=generator)
            counts = torch.zeros_like(probabilities)
            counts.scatter_add_(1, outcomes, torch.ones_like(outcomes, dtype=counts.dtype))
            return counts / shots

        return predict

    @staticmethod
    def circuit(inputs, axes):
        import pennylane as qml

        qml.MottonenStatePreparation(inputs, wires=WIRES)
        for axis in axes:
            qml.adjoint(qml.MottonenStatePreparation)(axis, wires=WIRES)
            qml.FlipSign(0, wires=WIRES)
            qml.MottonenStatePreparation(axis, wires=WIRES)
        return qml.probs(wires=WIRES)

    def export_qasm(self, image):
        import pennylane as qml

        device = qml.device("default.qubit", wires=WIRES)
        circuit = qml.QNode(self.circuit, device)

        with torch.no_grad():
            tape = qml.workflow.construct_tape(circuit)(
                self.encode(image.double().unsqueeze(0))[0],
                F.normalize(self.axes.double(), dim=1),
            )
            gates = {"RX", "RY", "RZ", "PauliX", "PauliY", "PauliZ", "Hadamard",
                     "PhaseShift", "CNOT", "CZ", "SWAP", "Toffoli", "GlobalPhase"}
            expanded = tape.expand(depth=10, stop_at=lambda op: op.name in gates)
            # Unconditional global phase cancels from computational-basis probabilities.
            operations = [op for op in expanded.operations if op.name != "GlobalPhase"]
            return qml.tape.QuantumScript(operations, tape.measurements).to_openqasm(
                wires=WIRES, precision=12
            )



def load_quantum_checkpoint(path):
    weights = torch.load(path, weights_only=True, map_location="cpu")
    model = QuantumReflectionClassifier() if "axes" in weights else QuantumDigitClassifier()
    model.load_state_dict(weights)
    return model.eval()
