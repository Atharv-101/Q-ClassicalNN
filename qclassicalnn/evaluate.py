import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from qclassicalnn.model import QClassicalNN
from qclassicalnn.data import get_data_loaders


MODEL_PATH = "models/qclassicalnn_mnist_0_vs_1.pt"


def main():
    print("=" * 50)
    print("Q-ClassicalNN Model Evaluation")
    print("=" * 50)

    # Load the same test subset configuration
    _, test_loader = get_data_loaders(
        train_per_class=1000,
        test_per_class=500,
        batch_size=16
    )

    # Load the trained model
    model = QClassicalNN()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    actual_labels = []
    predicted_labels = []

    # Evaluate every test image
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            actual_labels.extend(labels.tolist())
            predicted_labels.extend(predictions.tolist())

    # Calculate accuracy
    actual = np.array(actual_labels)
    predicted = np.array(predicted_labels)

    accuracy = np.mean(actual == predicted) * 100

    print(f"\nTotal test images: {len(actual)}")
    print(f"Correct predictions: {(actual == predicted).sum()}")
    print(f"Incorrect predictions: {(actual != predicted).sum()}")
    print(f"Test accuracy: {accuracy:.2f}%")

    # Classification report
    print("\nClassification Report:")
    print(
        classification_report(
            actual,
            predicted,
            labels=[0, 1],
            target_names=["Digit 0", "Digit 1"],
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(actual, predicted, labels=[0, 1])

    print("Confusion Matrix:")
    print(cm)

    # Save confusion matrix visualization
    os.makedirs("results", exist_ok=True)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[0, 1]
    )

    display.plot()
    plt.title("Q-ClassicalNN Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        "results/confusion_matrix02.png",
        dpi=300
    )
    plt.close()

    print("\nSaved confusion matrix to:")
    print("results/confusion_matrix02.png")


if __name__ == "__main__":
    main()