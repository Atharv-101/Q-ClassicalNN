import os
import time
import torch
from torch import nn

from sklearn.metrics import classification_report, confusion_matrix

from qclassicalnn.data import get_data_loaders


# ---------------- CONFIGURATION ----------------

SEED = 7
EPOCHS = 3
LEARNING_RATE = 0.001
BATCH_SIZE = 16

TRAIN_PER_CLASS = 1000
TEST_PER_CLASS = 500

MODEL_PATH = "models/classical_baseline.pt"


# ---------------- REPRODUCIBILITY ----------------

torch.manual_seed(SEED)


# ---------------- CLASSICAL NEURAL NETWORK ----------------

class ClassicalNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),

            nn.Linear(28 * 28, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 2)
        )

    def forward(self, images):
        return self.network(images)


# ---------------- MAIN TRAINING ----------------

def main():

    print("=" * 55)
    print("CLASSICAL NEURAL NETWORK BASELINE")
    print("=" * 55)

    # Load the same dataset configuration
    train_loader, test_loader = get_data_loaders(
        train_per_class=TRAIN_PER_CLASS,
        test_per_class=TEST_PER_CLASS,
        batch_size=BATCH_SIZE
    )

    print(f"Training images: {len(train_loader.dataset)}")
    print(f"Testing images: {len(test_loader.dataset)}")

    # Initialize model
    model = ClassicalNN()

    loss_function = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    start_time = time.time()

    # Training loop
    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0
        total_images = 0

        for images, labels in train_loader:

            optimizer.zero_grad()

            outputs = model(images)

            loss = loss_function(outputs, labels)

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total_images += labels.size(0)

        average_loss = total_loss / total_images

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Training Loss: {average_loss:.4f}"
        )

    training_time = time.time() - start_time

    # Evaluate the trained model
    model.eval()

    actual_labels = []
    predicted_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            actual_labels.extend(labels.tolist())
            predicted_labels.extend(predictions.tolist())

    correct = sum(
        actual == predicted
        for actual, predicted in zip(
            actual_labels,
            predicted_labels
        )
    )

    accuracy = correct / len(actual_labels) * 100

    print("\n" + "=" * 55)
    print("CLASSICAL MODEL RESULTS")
    print("=" * 55)

    print(f"Correct predictions: {correct}/{len(actual_labels)}")
    print(f"Test accuracy: {accuracy:.2f}%")
    print(f"Training time: {training_time:.2f} seconds")

    print("\nClassification Report:")

    print(
        classification_report(
            actual_labels,
            predicted_labels,
            labels=[0, 1],
            target_names=["Digit 0", "Digit 1"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            actual_labels,
            predicted_labels,
            labels=[0, 1]
        )
    )

    # Save the model
    os.makedirs("models", exist_ok=True)

    torch.save(
        model.state_dict(),
        MODEL_PATH
    )

    print(f"\nModel saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()