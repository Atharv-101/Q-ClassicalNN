import os
import time
import torch
import pandas as pd
from torch import nn

from qclassicalnn.model import QClassicalNN
from qclassicalnn.classical_baseline import ClassicalNN
from qclassicalnn.data import get_data_loaders


def evaluate_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0

    start = time.time()

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    inference_time = time.time() - start
    accuracy = 100 * correct / total

    return accuracy, inference_time


def main():
    print("=" * 55)
    print("Q-CLASSICALNN vs CLASSICAL NEURAL NETWORK")
    print("=" * 55)

    _, test_loader = get_data_loaders(
        train_per_class=1000,
        test_per_class=500,
        batch_size=16
    )

    # Load trained quantum-classical model
    quantum_model = QClassicalNN()
    quantum_model.load_state_dict(
        torch.load(
            "models/qclassicalnn_mnist_0_vs_1.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    # Load trained classical model
    classical_model = ClassicalNN()
    classical_model.load_state_dict(
        torch.load(
            "models/classical_baseline.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    quantum_accuracy, quantum_time = evaluate_model(
        quantum_model, test_loader
    )

    classical_accuracy, classical_time = evaluate_model(
        classical_model, test_loader
    )

    results = pd.DataFrame({
        "Metric": [
            "Test Accuracy (%)",
            "Inference Time (seconds)"
        ],
        "Q-ClassicalNN": [
            quantum_accuracy,
            quantum_time
        ],
        "Classical NN": [
            classical_accuracy,
            classical_time
        ]
    })

    print("\nComparison Results:")
    print(results.to_string(index=False))

    os.makedirs("results", exist_ok=True)

    results.to_csv(
        "results/model_comparison02.csv",
        index=False
    )

    print("\nSaved: results/model_comparison02.csv")

if __name__ == "__main__":
    main()