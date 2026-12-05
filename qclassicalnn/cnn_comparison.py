"""Train a classical CNN and benchmark it against the saved reflection classifier."""

import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from qclassicalnn.accuracy_experiment import FULL_RESULTS_DIR, split_training
from qclassicalnn.data import get_data_loaders
from qclassicalnn.experiment_report import write_csv
from qclassicalnn.quantum_experiment import evaluate, positive_int, quantum_log_probs, train_model
from qclassicalnn.quantum_reflections import load_quantum_checkpoint

COMPARISON_DIR = Path("results/cnn_comparison")
TRIALS = 7


class DigitCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 7 * 7, 10),
        )


def checkpoint_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cnn_log_probs(model, images):
    return model(images).log_softmax(dim=1)


def preloaded_dataset(loader):
    subset = loader.dataset
    indices = subset.indices
    images = subset.dataset.data[indices].unsqueeze(1).float().div_(255)
    return TensorDataset(images, subset.dataset.targets[indices])


@torch.inference_mode()
def inference_times(models, batches):
    def run_pass(model):
        for images, _ in batches:
            model(images).argmax(dim=1)

    entries = list(models.items())
    durations = {name: [] for name in models}
    for _, model in entries:
        run_pass(model)
    for trial in range(TRIALS):
        for name, model in (entries if trial % 2 == 0 else reversed(entries)):
            start = time.perf_counter()
            run_pass(model)
            durations[name].append(time.perf_counter() - start)
    return durations


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    generator = torch.Generator().manual_seed(7)
    source, test = get_data_loaders(
        args.data_dir, None, None, args.batch_size, classes=range(10)
    )
    train, validation = split_training(source.dataset, (None, 500), args.batch_size, generator)
    train = DataLoader(preloaded_dataset(train), batch_size=args.batch_size, shuffle=True,
                       generator=generator)
    validation = DataLoader(preloaded_dataset(validation), batch_size=args.batch_size)
    batches = list(DataLoader(preloaded_dataset(test), batch_size=args.batch_size))

    cnn = DigitCNN()
    history, training_seconds = train_model(
        cnn_log_probs, cnn, train, args.epochs, 0.001, validation
    )
    quantum_path = args.quantum_dir / "quantum.pt"
    quantum_configuration = json.loads((args.quantum_dir / "metrics.json").read_text())["configuration"]
    if (quantum_configuration["train_examples"], quantum_configuration["validation_examples"],
            quantum_configuration["test_examples"]) != (55000, 5000, 10000):
        raise ValueError("The quantum checkpoint must use the full-data training and test split.")
    quantum = load_quantum_checkpoint(quantum_path)
    models = {"quantum": quantum, "cnn": cnn.eval()}
    metrics = {
        "quantum": evaluate(quantum_log_probs, quantum, batches),
        "cnn": evaluate(cnn_log_probs, cnn, batches),
    }
    timings = inference_times(models, batches)
    for name, model in models.items():
        metrics[name].update(
            trainable_parameters=sum(p.numel() for p in model.parameters()),
            median_inference_seconds=statistics.median(timings[name]),
            inference_trials_seconds=timings[name],
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cnn_path = args.output_dir / "cnn.pt"
    torch.save(cnn.state_dict(), cnn_path)
    best = max(history, key=lambda row: (row["validation_accuracy_pct"], -row["validation_loss"]))
    configuration = {
        "train_examples": len(train.dataset), "validation_examples": len(validation.dataset),
        "test_examples": len(test.dataset), "batch_size": args.batch_size, "seed": 7,
        "cpu_threads": torch.get_num_threads(), "timed_passes": TRIALS,
        "quantum_epochs": quantum_configuration["epochs"],
        "quantum_selected_epoch": quantum_configuration["best_epoch"],
        "cnn_epochs": args.epochs, "cnn_selected_epoch": best["epoch"],
        "cnn_learning_rate": 0.001, "cnn_training_seconds": training_seconds,
        "platform": platform.platform(), "torch": str(torch.__version__),
        "checkpoint_sha256": {name: checkpoint_hash(path) for name, path in
                              (("quantum", quantum_path), ("cnn", cnn_path))},
        "timing": "Seven alternating forward-and-argmax passes after warming up each "
                  "model. Preloaded CPU tensors. Excludes data loading and scoring.",
    }
    write_csv(args.output_dir / "training_history.csv", history)
    (args.output_dir / "metrics.json").write_text(
        json.dumps({"configuration": configuration, "models": metrics}, indent=2) + "\n",
        encoding="utf-8",
    )
    for name, result in metrics.items():
        print(f"{name}: {result['accuracy_pct']:.2f}% accuracy | "
              f"{result['median_inference_seconds'] * 1000:.2f} ms median")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--quantum-dir", type=Path, default=FULL_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=COMPARISON_DIR)
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--epochs", type=positive_int, default=5)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
