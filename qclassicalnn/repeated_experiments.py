import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from qclassicalnn.model import QClassicalNN
from qclassicalnn.classical_baseline import ClassicalNN
from qclassicalnn.data import get_data_loaders
from qclassicalnn.experiment_report import ExperimentReport, write_csv


SEEDS = [7, 21, 42]

EPOCHS = 3
LEARNING_RATE = 0.01
CLASSICAL_LEARNING_RATE = 0.001
BATCH_SIZE = 16

TRAIN_PER_CLASS = 1000
TEST_PER_CLASS = 500

RESULTS_PATH = "results/repeated_experiments.csv"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model, loader, loss_function):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            loss = loss_function(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()
            total += labels.size(0)

    return total_loss / total, 100 * correct / total


def train_one_model(model, train_loader, test_loader, seed, lr, history=None):
    set_seed(seed)

    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    training_seconds = 0.0

    for epoch in range(1, EPOCHS + 1):
        start = time.perf_counter()
        loss_sum = 0.0
        sample_count = 0
        model.train()

        for images, labels in train_loader:
            optimizer.zero_grad()

            outputs = model(images)
            loss = loss_function(outputs, labels)

            loss.backward()
            optimizer.step()
            if history is not None:
                loss_sum += loss.item() * labels.size(0)
                sample_count += labels.size(0)

        training_seconds += time.perf_counter() - start
        # Log the test metrics without feeding them into training.
        if history is not None:
            with torch.random.fork_rng(devices=[]):
                test_loss, test_accuracy = evaluate(model, test_loader, loss_function)
            history.append({
                "epoch": epoch,
                "train_loss": loss_sum / sample_count,
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
            })

    train_loss, _ = evaluate(
        model, train_loader, loss_function
    )

    test_loss, test_accuracy = evaluate(
        model, test_loader, loss_function
    )

    return {
        "train_loss": train_loss,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "training_seconds": training_seconds,
    }


def main():
    parser = argparse.ArgumentParser(description="Repeat the MNIST comparison across three seeds.")
    parser.add_argument("--report-dir", type=Path, help="Save Stage I plots, timings, and configuration.")
    args = parser.parse_args()
    report_dir = args.report_dir
    results_path = report_dir / "repeated_experiments.csv" if report_dir else Path(RESULTS_PATH)
    results_path.parent.mkdir(parents=True, exist_ok=True)

    # Load the same fixed train/test subsets for every run.
    train_loader, test_loader = get_data_loaders(
        train_per_class=TRAIN_PER_CLASS,
        test_per_class=TEST_PER_CLASS,
        batch_size=BATCH_SIZE,
    )

    results = []
    report = ExperimentReport(report_dir, test_loader) if report_dir else None

    for seed in SEEDS:
        print(f"\n========== Seed {seed} ==========")

        for model_name in ["Q-ClassicalNN", "Classical NN"]:
            set_seed(seed)

            if model_name == "Q-ClassicalNN":
                model = QClassicalNN()
                learning_rate = LEARNING_RATE
            else:
                model = ClassicalNN()
                learning_rate = CLASSICAL_LEARNING_RATE

            history = [] if report else None
            metrics = train_one_model(
                model,
                train_loader,
                test_loader,
                seed,
                learning_rate,
                history=history,
            )

            row = {
                "seed": seed,
                "model": model_name,
                **metrics,
            }

            if report:
                row["parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
                report.record_run(model, model_name, seed, history)
            results.append(row)

            print(
                f"{model_name} | "
                f"Accuracy: {metrics['test_accuracy']:.2f}% | "
                f"Test loss: {metrics['test_loss']:.4f} | "
                f"Training time: {metrics['training_seconds']:.2f}s"
            )

    write_csv(results_path, results)
    print(f"\nSaved results to {results_path}")
    if report:
        report.write(results, {
            "train_per_class": TRAIN_PER_CLASS,
            "test_per_class": TEST_PER_CLASS,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "seeds": SEEDS,
            "learning_rates": {"Q-ClassicalNN": LEARNING_RATE, "Classical NN": CLASSICAL_LEARNING_RATE},
        })
        print(f"Saved Stage I report artifacts to {report_dir}")

    print("\nMean accuracy by model:")

    for model_name in ["Q-ClassicalNN", "Classical NN"]:
        accuracies = [
            row["test_accuracy"]
            for row in results
            if row["model"] == model_name
        ]

        print(
            f"{model_name}: "
            f"{np.mean(accuracies):.2f}% "
            f"+/- {np.std(accuracies, ddof=1):.2f}%"
        )


if __name__ == "__main__":
    main()