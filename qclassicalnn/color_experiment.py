"""Train the eight-qubit reflection classifier on CIFAR-10 color photographs."""

import argparse
import json
import platform
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10

from qclassicalnn.cnn_comparison import cnn_log_probs
from qclassicalnn.experiment_report import write_csv
from qclassicalnn.quantum_experiment import evaluate, log_probabilities, positive_int, train_model
from qclassicalnn.quantum_reflections import N_REFLECTIONS, STATE_SIZE, QuantumReflectionClassifier

OUTPUT_DIR = Path("results/cifar10")
ARCHITECTURE = "cifar10_reflections"
VALIDATION_PER_CLASS = 500
SEED = 7


class ColorReflectionClassifier(QuantumReflectionClassifier):
    """Encode fine and coarse RGB grids in the same 256-amplitude register."""

    @staticmethod
    def features(images):
        fine = F.avg_pool2d(images, kernel_size=4).flatten(start_dim=1)
        coarse = F.avg_pool2d(images, kernel_size=8).flatten(start_dim=1)
        return torch.cat((fine, coarse), dim=1)

    def encode(self, images):
        features = self.features(images) - 0.5
        padded = F.pad(features, (0, STATE_SIZE - features.shape[1]), value=0.23)
        return F.normalize(padded, dim=1)


def load_color_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["architecture"] != ARCHITECTURE:
        raise ValueError("Expected a CIFAR-10 reflection checkpoint.")
    model = ColorReflectionClassifier()
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


class ColorCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 8 * 8, 10),
        )


def get_loaders(data_dir, batch_size):
    official_train = CIFAR10(data_dir, train=True, download=True)
    official_test = CIFAR10(data_dir, train=False, download=False)
    raw_train = torch.from_numpy(official_train.data).permute(0, 3, 1, 2)
    labels = torch.as_tensor(official_train.targets)
    validation_indices = torch.cat([
        (labels == digit).nonzero(as_tuple=True)[0][-VALIDATION_PER_CLASS:]
        for digit in range(len(official_train.classes))
    ])
    train_mask = torch.ones(len(labels), dtype=torch.bool)
    train_mask[validation_indices] = False
    train_indices = train_mask.nonzero(as_tuple=True)[0]
    raw_test = torch.from_numpy(official_test.data).permute(0, 3, 1, 2)
    generator = torch.Generator()
    train = DataLoader(TensorDataset(raw_train[train_indices], labels[train_indices]),
                       batch_size=batch_size, shuffle=True, generator=generator)
    validation = DataLoader(TensorDataset(raw_train[validation_indices], labels[validation_indices]),
                            batch_size=batch_size)
    test = DataLoader(TensorDataset(raw_test, torch.as_tensor(official_test.targets)),
                      batch_size=batch_size)
    return train, validation, test, generator, official_train.classes


def to_rgb(images):
    return images.float().div_(255)


def color_quantum_log_probs(model, images):
    return log_probabilities(model(to_rgb(images)))


def color_cnn_log_probs(model, images):
    return cnn_log_probs(model, to_rgb(images))


def evaluate_model(model, predict, test, classes):
    result = evaluate(predict, model, test)
    report = result["classification_report"]
    for index, label in enumerate(classes):
        report[label] = report.pop(str(index))
    return result


def run(args):
    torch.set_num_threads(args.threads)
    train, validation, test, generator, classes = get_loaders(args.data_dir, args.batch_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs = {}
    curves = []
    for name, constructor, predict, epochs, lr in (
        ("quantum", ColorReflectionClassifier, color_quantum_log_probs, args.epochs, 0.012),
        ("cnn", ColorCNN, color_cnn_log_probs, args.cnn_epochs, 0.001),
    ):
        torch.manual_seed(SEED)
        generator.manual_seed(SEED)
        model = constructor()
        print(f"{name} | CIFAR-10", flush=True)
        history, elapsed = train_model(predict, model, train, epochs, lr, validation)
        curves.extend({"model": name, **row} for row in history)
        best = max(history, key=lambda row: (row["validation_accuracy_pct"], -row["validation_loss"]))
        result = evaluate_model(model, predict, test, classes)
        result.update(
            training_seconds=elapsed, epochs=epochs, selected_epoch=best["epoch"],
            validation_accuracy_pct=best["validation_accuracy_pct"], learning_rate=lr,
            trainable_parameters=sum(parameter.numel() for parameter in model.parameters()),
        )
        runs[name] = result
        print(f"  Test accuracy {result['accuracy_pct']:.2f}% | macro F1 {result['macro_f1']:.3f}",
              flush=True)
        if name == "quantum":
            torch.save({"architecture": ARCHITECTURE, "state_dict": model.state_dict()},
                       args.output_dir / "quantum.pt")
            sample = model.sampled_predictor(args.shots, SEED)
            runs["quantum_sampled"] = evaluate_model(
                model, lambda _, images: log_probabilities(sample(to_rgb(images))), test, classes
            )
            print(f"  {args.shots} shots per image | accuracy "
                  f"{runs['quantum_sampled']['accuracy_pct']:.2f}%", flush=True)
        else:
            torch.save(model.state_dict(), args.output_dir / "cnn.pt")

    report = {
        "configuration": {
            "dataset": "CIFAR-10", "classes": classes, "input_shape": [3, 32, 32],
            "train_examples": len(train.dataset), "validation_examples": len(validation.dataset),
            "test_examples": len(test.dataset), "validation_per_class": VALIDATION_PER_CLASS,
            "split": "Last 500 training examples per class for validation; all official test images",
            "seed": SEED, "batch_size": args.batch_size, "cpu_threads": args.threads,
            "platform": platform.platform(), "torch": str(torch.__version__),
            "architecture": ARCHITECTURE, "qubits": 8, "reflections": N_REFLECTIONS,
            "encoding": "8x8 and 4x4 RGB averages; center by 0.5, pad with 0.23, L2 normalize",
            "sampled_test_shots": args.shots, "execution": "CPU statevector and ideal sampling",
            "checkpoint_selection": "Highest validation accuracy, then lowest validation loss",
        },
        "models": runs,
    }
    write_csv(args.output_dir / "training_history.csv", curves)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--epochs", type=positive_int, default=12)
    parser.add_argument("--cnn-epochs", type=positive_int, default=5)
    parser.add_argument("--shots", type=positive_int, default=1024)
    parser.add_argument("--threads", type=positive_int, default=1)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
