"""Train the amplitude-encoded circuit and compare against the saved original model."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from qclassicalnn.data import get_data_loaders
from qclassicalnn.experiment_report import write_csv
from qclassicalnn.quantum_classifier import N_CLASSES, N_QUBITS, QuantumDigitClassifier
from qclassicalnn.quantum_experiment import evaluate, log_probabilities, positive_int, quantum_log_probs, train_model
from qclassicalnn.quantum_reflections import (
    GRID, N_REFLECTIONS, QuantumReflectionClassifier, load_quantum_checkpoint,
)

ORIGINAL_DIR = Path("results/quantum_digits")
RESULTS_DIR = Path("results/quantum_reflections")
FULL_RESULTS_DIR = Path("results/quantum_reflections_full")


def split_training(dataset, sizes, batch_size, generator):
    train_size, validation_size = sizes
    available = torch.as_tensor(dataset.indices)
    targets = dataset.dataset.targets[available]
    partitions = ([], [])
    for label in range(N_CLASSES):
        indices = available[targets == label].tolist()
        count = len(indices) - validation_size if train_size is None else train_size
        if count < 1 or len(indices) < count + validation_size:
            raise ValueError(f"Digit {label} has only {len(indices)} training-split examples.")
        partitions[0].extend(indices[:count])
        partitions[1].extend(indices[count:count + validation_size])
    train, validation = [Subset(dataset.dataset, indices) for indices in partitions]
    return (DataLoader(train, batch_size=batch_size, shuffle=True, generator=generator),
            DataLoader(validation, batch_size=batch_size))


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    sizes = (None if args.full_mnist else args.train_per_class, args.validation_per_class)
    data_limits = (None, None) if args.full_mnist else (sum(sizes), 100)
    train_source, test = get_data_loaders(
        args.data_dir, *data_limits, args.batch_size, classes=range(N_CLASSES)
    )
    train, validation = split_training(train_source.dataset, sizes, args.batch_size, generator)
    model = QuantumReflectionClassifier()
    history, elapsed = train_model(
        quantum_log_probs, model, train, args.epochs, args.learning_rate, validation
    )
    results = {"quantum": evaluate(quantum_log_probs, model, test)}
    results["quantum"].update(
        trainable_parameters=sum(parameter.numel() for parameter in model.parameters()),
        training_seconds=elapsed,
    )

    sample = model.sampled_predictor(args.shots, args.seed)
    results["quantum_sampled"] = evaluate(
        lambda _, images: log_probabilities(sample(images)), model, test
    )
    comparison = None
    if args.full_mnist:
        previous = load_quantum_checkpoint(args.previous_dir / "quantum.pt")
        results["quantum_previous"] = evaluate(quantum_log_probs, previous, test)
        test_subset = test.dataset
        available = torch.as_tensor(test_subset.indices)
        labels = test_subset.dataset.targets[available]
        reference = [index for label in range(N_CLASSES)
                     for index in available[labels == label][:100].tolist()]
        reference_loader = DataLoader(
            Subset(test_subset.dataset, reference), batch_size=args.batch_size
        )
        comparison = {
            "test_examples": len(reference),
            "quantum": evaluate(quantum_log_probs, model, reference_loader),
            "quantum_previous": evaluate(quantum_log_probs, previous, reference_loader),
        }
    else:
        original = QuantumDigitClassifier()
        original.load_state_dict(torch.load(args.original_dir / "quantum.pt", map_location="cpu",
                                            weights_only=True))
        results["quantum_original"] = evaluate(quantum_log_probs, original, test)
        previous = json.loads((args.original_dir / "metrics.json").read_text(encoding="utf-8"))
        configuration = previous["configuration"]
        if (configuration["test_examples"] == len(test.dataset)
                and configuration["dataset_selection"].startswith("First examples per digit")):
            results["pooled_linear"] = previous["models"]["pooled_linear"]

    best = max(history, key=lambda row: (row["validation_accuracy_pct"], -row["validation_loss"]))
    report = {
        "configuration": {
            "architecture": "reflections", "seed": args.seed, "epochs": args.epochs,
            "best_epoch": best["epoch"], "train_examples": len(train.dataset),
            "validation_examples": len(validation.dataset), "test_examples": len(test.dataset),
            "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "image_grid": [GRID, GRID], "qubits": N_QUBITS,
            "reflections": N_REFLECTIONS, "sampled_test_shots": args.shots,
            "dataset_selection": (
                "Official training split with the last validation examples per digit held out. "
                "All official test images." if args.full_mnist else
                "First training examples per digit, then a disjoint validation "
                                 "subset from the official training split. First 100 per digit "
                                 "from the official test split."
            ),
            "checkpoint_selection": "Highest validation accuracy, then lowest validation loss",
            "simulator": "Exact real statevector, ideal sampling from the Born distribution",
        },
        "models": results,
    }
    if comparison is not None:
        report["reference_subset"] = comparison
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output_dir / "quantum.pt")
    write_csv(args.output_dir / "training_history.csv", history)
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, result in results.items():
        print(f"{name}: {result['accuracy_pct']:.2f}% accuracy, macro F1 {result['macro_f1']:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--full-mnist", action="store_true", help="Use all official train/test images")
    parser.add_argument("--previous-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--original-dir", type=Path, default=ORIGINAL_DIR)
    parser.add_argument("--train-per-class", type=positive_int, default=3000)
    parser.add_argument("--validation-per-class", type=positive_int)
    parser.add_argument("--epochs", type=positive_int)
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.012)
    parser.add_argument("--shots", type=positive_int, default=1024)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be a finite positive number")
    if args.output_dir is None:
        args.output_dir = FULL_RESULTS_DIR if args.full_mnist else RESULTS_DIR
    if args.epochs is None:
        args.epochs = 24 if args.full_mnist else 16
    if args.validation_per_class is None:
        args.validation_per_class = 500 if args.full_mnist else 200
    run(args)


if __name__ == "__main__":
    main()
