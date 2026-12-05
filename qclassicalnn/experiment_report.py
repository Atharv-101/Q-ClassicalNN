import csv
import json
import platform
import time
from importlib.metadata import version

import numpy as np
import torch

INFERENCE_REPEATS = 5


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class ExperimentReport:
    def __init__(self, directory, test_loader):
        self.directory = directory
        self.history = []
        self.timings = []
        self.batches = [images for images, _ in test_loader]

    def record_run(self, model, name, seed, history):
        self.history.extend({"seed": seed, "model": name, **row} for row in history)
        model.eval()
        with torch.inference_mode():
            for trial in range(INFERENCE_REPEATS + 1):
                start = time.perf_counter()
                for images in self.batches:
                    model(images).argmax(dim=1)
                elapsed = time.perf_counter() - start
                if trial:
                    self.timings.append({
                        "seed": seed, "model": name, "trial": trial, "seconds": elapsed,
                    })

    def write(self, results, configuration):
        write_csv(self.directory / "learning_curves.csv", self.history)
        write_csv(self.directory / "inference_trials.csv", self.timings)

        summary = []
        for name in dict.fromkeys(row["model"] for row in results):
            runs = [row for row in results if row["model"] == name]
            accuracy = [row["test_accuracy"] for row in runs]
            inference = [row["seconds"] for row in self.timings if row["model"] == name]
            summary.append({
                "model": name,
                "mean_test_accuracy_pct": np.mean(accuracy),
                "test_accuracy_sd_pp": np.std(accuracy, ddof=1),
                "mean_training_seconds": np.mean([row["training_seconds"] for row in runs]),
                "median_inference_seconds": np.median(inference),
            })
        write_csv(self.directory / "summary.csv", summary)
        self.plot(summary, configuration["epochs"])

        configuration = {
            **configuration,
            "dataset": "MNIST digits 0 and 1, first examples per class in each official split",
            "preprocessing": "torchvision ToTensor scales grayscale values to [0, 1]",
            "loss": "CrossEntropyLoss",
            "optimizer": "Adam",
            "quantum_device": "default.qubit, 4 qubits, 2 layers, analytic expectations",
            "inference": f"{INFERENCE_REPEATS} CPU passes per run after one warm-up. "
                         "Preloaded tensors, forward pass and argmax, no data loading.",
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "torch_threads": torch.get_num_threads(),
                "packages": {name: version(name) for name in
                             ("torch", "torchvision", "pennylane", "numpy", "matplotlib")},
            },
        }
        (self.directory / "configuration.json").write_text(
            json.dumps(configuration, indent=2) + "\n", encoding="utf-8"
        )

    def plot(self, summary, epochs):
        from matplotlib import pyplot as plt

        fig, (loss_axis, accuracy_axis) = plt.subplots(
            1, 2, figsize=(10, 4), layout="constrained"
        )
        epoch_numbers = range(1, epochs + 1)
        for row, color in zip(summary, ("#295789", "#a54d35")):
            name = row["model"]
            model_history = [entry for entry in self.history if entry["model"] == name]
            for split, style in (("train", "-"), ("test", "--")):
                losses = [
                    np.mean([entry[f"{split}_loss"] for entry in model_history
                             if entry["epoch"] == epoch])
                    for epoch in epoch_numbers
                ]
                loss_axis.plot(epoch_numbers, losses, style, marker="o",
                               color=color, label=f"{name}, {split}")

            accuracy_axis.errorbar(
                name, row["mean_test_accuracy_pct"], yerr=row["test_accuracy_sd_pp"],
                fmt="o", capsize=5, color=color,
            )
        loss_axis.set(xlabel="Epoch", ylabel="Cross-entropy loss",
                      title="Mean loss across seeds", xticks=epoch_numbers, yscale="log")
        loss_axis.legend(fontsize=8)
        accuracy_axis.set(ylabel="Test accuracy (%)", title="Mean ± sample SD")
        accuracy_axis.margins(x=0.35)
        accuracy_axis.yaxis.set_major_formatter("{x:.2f}")
        accuracy_axis.grid(axis="y", alpha=0.25)
        fig.savefig(self.directory / "experiment_summary.png", dpi=200)
        plt.close(fig)
