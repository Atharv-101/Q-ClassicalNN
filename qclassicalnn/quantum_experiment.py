"""Train, benchmark, and export the ten-digit variational quantum classifier."""

import argparse
import json
import math
import platform
import time
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from qclassicalnn.data import get_data_loaders
from qclassicalnn.experiment_report import write_csv
from qclassicalnn.quantum_classifier import (
    GRID,
    N_CLASSES,
    N_QUBITS,
    QuantumDigitClassifier,
    image_features,
)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def quantum_log_probs(model, images):
    return log_probabilities(model(images))


def log_probabilities(probabilities):
    return probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log()


def train_model(predict, model, train_loader, epochs, learning_rate, validation_loader=None, *, n_classes=N_CLASSES):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    start = time.perf_counter()
    best_score = None
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        for images, labels in train_loader:
            optimizer.zero_grad()
            log_probs = predict(model, images)
            loss = F.nll_loss(log_probs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.numel()
            correct += (log_probs.argmax(dim=1) == labels).sum().item()
        count = len(train_loader.dataset)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / count,
            "train_accuracy_pct": 100 * correct / count,
        }
        message = f"  Epoch {epoch:2d} | loss {total_loss / count:.4f} | accuracy {correct / count:.2%}"
        if validation_loader is not None:
            validation = evaluate(predict, model, validation_loader, n_classes=n_classes)
            row.update(validation_accuracy_pct=validation["accuracy_pct"],
                       validation_loss=validation["test_loss"])
            score = (row["validation_accuracy_pct"], -row["validation_loss"])
            if best_score is None or score > best_score:
                best_score = score
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            message += f" | validation {score[0]:.2f}%"
        history.append(row)
        print(message, flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    return history, time.perf_counter() - start


@torch.no_grad()
def evaluate(predict, model, test_batches, *, n_classes=N_CLASSES):
    from sklearn.metrics import classification_report, confusion_matrix

    model.eval()
    actual = []
    predicted = []
    total_loss = 0.0
    start = time.perf_counter()
    for images, labels in test_batches:
        log_probs = predict(model, images)
        total_loss += F.nll_loss(log_probs, labels, reduction="sum").item()
        actual.extend(labels.tolist())
        predicted.extend(log_probs.argmax(dim=1).tolist())
    elapsed = time.perf_counter() - start
    digits = list(range(n_classes))
    report = classification_report(
        actual, predicted, labels=digits, output_dict=True, zero_division=0
    )
    return {
        "accuracy_pct": 100 * report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "test_loss": total_loss / len(actual),
        "test_evaluation_seconds": elapsed,
        "confusion_matrix": confusion_matrix(actual, predicted, labels=digits).tolist(),
        "classification_report": report,
    }


def pooled_log_probs(model, images):
    return model(image_features(images)).log_softmax(dim=1)


def run_experiment(args):
    train_limit = None if args.full_mnist else args.train_per_class
    test_limit = None if args.full_mnist else args.test_per_class
    generator = torch.Generator()
    train_loader, test_loader = get_data_loaders(
        args.data_dir, train_limit, test_limit,
        args.batch_size, classes=range(N_CLASSES), generator=generator,
    )
    test_batches = list(test_loader)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configuration = {
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "train_examples": len(train_loader.dataset), "test_examples": len(test_loader.dataset),
        "learning_rate": args.learning_rate, "qubits": N_QUBITS,
        "image_grid": [GRID, GRID], "simulator": "default.qubit", "shots": None,
        "sampled_test_shots": args.shots,
        "dataset_selection": "All official MNIST examples" if args.full_mnist
        else "First examples per digit in each official MNIST split",
        "test_timing": "One CPU pass over preloaded batches including metrics collection",
        "torch_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in ("torch", "torchvision", "pennylane")},
    }
    results = {}
    curves = []
    for name, build, predict in (
        ("quantum", QuantumDigitClassifier, quantum_log_probs),
        ("pooled_linear", lambda: nn.Linear(GRID * GRID, N_CLASSES), pooled_log_probs),
    ):
        torch.manual_seed(args.seed)
        generator.manual_seed(args.seed)
        model = build()
        print(name, flush=True)
        history, elapsed = train_model(predict, model, train_loader, args.epochs, args.learning_rate)
        curves.extend({"model": name, **row} for row in history)
        result = evaluate(predict, model, test_batches)
        result.update(
            training_seconds=elapsed,
            trainable_parameters=sum(p.numel() for p in model.parameters()),
        )
        results[name] = result
        print(f"  Test accuracy {result['accuracy_pct']:.2f}% | "
              f"macro F1 {result['macro_f1']:.3f}", flush=True)
        torch.save(model.state_dict(), args.output_dir / f"{name}.pt")
        if name == "quantum" and args.shots:
            sample = model.sampled_predictor(args.shots, args.seed)

            def sampled_log_probs(_model, images):
                return log_probabilities(sample(images))

            sampled = evaluate(sampled_log_probs, model, test_batches)
            results["quantum_sampled"] = sampled
            print(f"  {args.shots} shots per image | accuracy {sampled['accuracy_pct']:.2f}% "
                  f"| macro F1 {sampled['macro_f1']:.3f}", flush=True)

    write_csv(args.output_dir / "training_history.csv", curves)
    (args.output_dir / "metrics.json").write_text(
        json.dumps({"configuration": configuration, "models": results}, indent=2) + "\n",
        encoding="utf-8",
    )


def export_circuit(args):
    from torchvision import datasets, transforms

    from qclassicalnn.quantum_reflections import load_quantum_checkpoint

    test_set = datasets.MNIST(args.data_dir, train=False, download=True,
                              transform=transforms.ToTensor())
    if not 0 <= args.index < len(test_set):
        raise SystemExit(f"test index must be between 0 and {len(test_set) - 1}")
    image, label = test_set[args.index]
    model = load_quantum_checkpoint(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(model.export_qasm(image), encoding="utf-8")
    print(f"Exported test example {args.index} (true digit {label}) to {args.output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    train = commands.add_parser("train", help="Train the circuit and pooled-pixel baseline")
    train.add_argument("--data-dir", default="./data")
    train.add_argument("--output-dir", type=Path, default=Path("results/quantum_digits"))
    train.add_argument("--train-per-class", type=positive_int, default=200)
    train.add_argument("--test-per-class", type=positive_int, default=100)
    train.add_argument("--full-mnist", action="store_true",
                       help="Use all official train and test images instead of per-digit subsets")
    train.add_argument("--epochs", type=positive_int, default=5)
    train.add_argument("--batch-size", type=positive_int, default=32)
    train.add_argument("--learning-rate", type=float, default=0.03)
    train.add_argument("--threads", type=positive_int, default=1)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--shots", type=positive_int,
                       help="Also evaluate the trained circuit with this many shots per image")
    train.set_defaults(run=run_experiment)

    export = commands.add_parser("export", help="Export a trained circuit for one test image")
    export.add_argument("--data-dir", default="./data")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--index", type=int, default=0)
    export.add_argument("--output", type=Path, required=True)
    export.set_defaults(run=export_circuit)

    args = parser.parse_args(argv)
    if args.run is run_experiment:
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error("--learning-rate must be a finite positive number")
        torch.set_num_threads(args.threads)
    args.run(args)


if __name__ == "__main__":
    main()
