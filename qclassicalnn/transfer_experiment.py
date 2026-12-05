"""CIFAR-10 transfer learning with the dressed quantum circuit of Mari et al."""

import argparse
import json
import time
from pathlib import Path

import pennylane as qml
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10
from torchvision.models import ResNet18_Weights, resnet18

from qclassicalnn.cnn_comparison import cnn_log_probs
from qclassicalnn.experiment_report import write_csv
from qclassicalnn.quantum_experiment import evaluate, positive_int, train_model

WIRES = (0, 1, 2, 3)
TASKS = {
    "all-classes": (tuple(range(10)), 5),
    "cats-dogs": ((3, 5), 5),
    "planes-cars": ((0, 1), 4),
}
SEED = 7
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
OUTPUT = Path("results/transfer_learning")


def dressed_circuit(inputs, weights):
    for wire in WIRES:
        qml.Hadamard(wires=wire)
        qml.RY(inputs[..., wire], wires=wire)
    for layer in weights:
        for wire in WIRES:
            qml.RY(layer[wire], wires=wire)
        for pair in ((1, 2), (2, 3), (0, 1)):
            qml.CNOT(wires=pair)
    return [qml.expval(qml.PauliZ(wire)) for wire in WIRES]


class DressedClassifier(nn.Module):
    def __init__(self, classes, depth, *, quantum):
        super().__init__()
        self.encoder = nn.Linear(512, 4)
        self.quantum = quantum
        if quantum:
            device = qml.device("default.qubit", wires=WIRES)
            circuit = qml.QNode(dressed_circuit, device, interface="torch", diff_method="backprop")
            self.middle = qml.qnn.TorchLayer(
                circuit, {"weights": (depth, 4)}, init_method={"weights": .01 * torch.randn(depth, 4)}
            )
        else:
            self.middle = nn.Sequential(nn.Linear(4, 4), nn.Tanh())
        self.decoder = nn.Linear(4, classes)

    def forward(self, features):
        hidden = self.encoder(features).tanh()
        if self.quantum:
            hidden = hidden * (torch.pi / 2)
        return self.decoder(self.middle(hidden))


def feature_extractor(weights_cache):
    torch.hub.set_dir(str(weights_cache))
    backbone = resnet18(weights=WEIGHTS)
    backbone.fc = nn.Identity()
    return backbone.eval().requires_grad_(False)


@torch.no_grad()
def extract_features(model, images, resolution):
    images = F.interpolate(images.float().div(255), size=(resolution, resolution),
                           mode="bilinear", align_corners=False, antialias=True)
    transform = WEIGHTS.transforms()
    mean = images.new_tensor(transform.mean)[None, :, None, None]
    std = images.new_tensor(transform.std)[None, :, None, None]
    return model((images - mean) / std)


def split_indices(dataset, labels, count, validation_count=0):
    targets = torch.as_tensor(dataset.targets)
    training_indices, validation_indices = [], []
    for label in labels:
        indices = (targets == label).nonzero(as_tuple=True)[0]
        train_count = len(indices) - validation_count if count is None else count
        if train_count < 1 or train_count + validation_count > len(indices):
            raise ValueError("Requested split exceeds the available images per class.")
        training_indices.append(indices[:train_count])
        if validation_count:
            validation_indices.append(indices[-validation_count:])
    return torch.cat(training_indices), torch.cat(validation_indices) if validation_count else None


def cache_features(dataset, indices, backbone, args):
    images = torch.from_numpy(dataset.data).permute(0, 3, 1, 2)
    labels = torch.as_tensor(dataset.targets)[indices]
    device = next(backbone.parameters()).device
    features = []
    for batch in indices.split(args.feature_batch_size):
        features.append(extract_features(backbone, images[batch].to(device), args.resolution).cpu())
    return TensorDataset(torch.cat(features), labels)


def task_loader(dataset, class_ids, batch_size, generator=None):
    features, labels = dataset.tensors
    remap = torch.full((10,), -1, dtype=torch.long)
    remap[list(class_ids)] = torch.arange(len(class_ids))
    mapped = remap[labels]
    keep = mapped >= 0
    return DataLoader(TensorDataset(features[keep], mapped[keep]), batch_size=batch_size,
                      shuffle=generator is not None, generator=generator)


def run(args):
    torch.set_num_threads(args.threads)
    official_train = CIFAR10(args.data_dir, train=True, download=True)
    official_test = CIFAR10(args.data_dir, train=False)
    labels = sorted({label for task in args.tasks for label in TASKS[task][0]})
    train_indices, validation_indices = split_indices(
        official_train, labels, None if args.full else args.train_per_class, args.validation_per_class
    )
    test_indices, _ = split_indices(official_test, labels, None if args.full else args.test_per_class)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    backbone = feature_extractor(args.weights_cache).to(device)
    print(f"Extracting frozen ResNet-18 features on {device}: "
          f"{len(train_indices)} train, {len(validation_indices)} validation, {len(test_indices)} test.",
          flush=True)
    start = time.perf_counter()
    train = cache_features(official_train, train_indices, backbone, args)
    validation = cache_features(official_train, validation_indices, backbone, args)
    test = cache_features(official_test, test_indices, backbone, args)
    feature_seconds = time.perf_counter() - start
    print(f"Feature extraction complete ({feature_seconds:.2f} seconds).", flush=True)

    report = {
        "configuration": {
            "backbone": WEIGHTS.name, "input_resolution": args.resolution,
            "feature_dim": 512, "feature_extraction_device": device, "feature_extraction_seconds": feature_seconds,
            "head_device": "cpu", "quantum_execution": "PennyLane default.qubit, exact expectations",
            "qubits": 4, "batch_size": args.batch_size, "seed": SEED,
            "split": "First requested training images and last validation images per class; "
                     "first requested official test images per class (all test images with --full)",
            "source_doi": "10.22331/q-2020-10-09-340",
        },
        "tasks": {},
    }
    curves = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in args.tasks:
        class_ids, depth = TASKS[name]
        classes = [official_train.classes[index] for index in class_ids]
        validation_loader = task_loader(validation, class_ids, args.batch_size)
        test_loader = task_loader(test, class_ids, args.batch_size)
        task = {"classes": classes, "depth": depth, "models": {}}
        for model_name in ("quantum", "classical"):
            torch.manual_seed(SEED)
            generator = torch.Generator().manual_seed(SEED)
            train_loader = task_loader(train, class_ids, args.batch_size, generator)
            model = DressedClassifier(len(classes), depth, quantum=model_name == "quantum")
            epochs = args.epochs if name == "all-classes" else args.binary_epochs
            print(f"{name} | {model_name}", flush=True)
            history, seconds = train_model(
                cnn_log_probs, model, train_loader, epochs, args.learning_rate,
                validation_loader, n_classes=len(classes)
            )
            result = evaluate(cnn_log_probs, model, test_loader, n_classes=len(classes))
            class_report = result["classification_report"]
            for index, label in enumerate(classes):
                class_report[label] = class_report.pop(str(index))
            best = max(history, key=lambda row: (row["validation_accuracy_pct"], -row["validation_loss"]))
            result.update(selected_epoch=best["epoch"], training_seconds=seconds,
                          trainable_parameters=sum(parameter.numel() for parameter in model.parameters()))
            task["models"][model_name] = result
            curves.extend({"task": name, "model": model_name, **row} for row in history)
            torch.save({
                "state_dict": model.state_dict(), "classes": classes, "depth": depth,
                "quantum": model.quantum, "resolution": args.resolution,
            }, args.output_dir / f"{name}-{model_name}.pt")
            print(f"  Test accuracy {result['accuracy_pct']:.2f}%", flush=True)
        task.update(train_examples=len(train_loader.dataset),
                    validation_examples=len(validation_loader.dataset), test_examples=len(test_loader.dataset))
        report["tasks"][name] = task
    write_csv(args.output_dir / "training_history.csv", curves)
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


@torch.no_grad()
def predict(args):
    torch.set_num_threads(args.threads)
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    classes = saved["classes"]
    model = DressedClassifier(len(classes), saved["depth"], quantum=saved["quantum"])
    model.load_state_dict(saved["state_dict"])
    dataset = CIFAR10(args.data_dir, train=False)
    if not 0 <= args.index < len(dataset):
        raise SystemExit(f"Choose an official CIFAR-10 test index between 0 and {len(dataset) - 1}.")
    backbone = feature_extractor(args.weights_cache)
    rgb = torch.from_numpy(dataset.data[args.index]).permute(2, 0, 1).unsqueeze(0)
    features = extract_features(backbone, rgb, saved["resolution"])
    probabilities = model.eval()(features).softmax(dim=1)[0]
    print(json.dumps({
        "index": args.index, "true_class": dataset.classes[dataset.targets[args.index]],
        "prediction": classes[probabilities.argmax().item()],
        "probabilities": dict(zip(classes, probabilities.tolist(), strict=True)),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    training = commands.add_parser("train")
    training.add_argument("--output-dir", type=Path, default=OUTPUT)
    training.add_argument("--task", dest="tasks", choices=TASKS, action="append")
    training.add_argument("--full", action="store_true", help="Use full train and test splits")
    training.add_argument("--train-per-class", type=positive_int, default=250)
    training.add_argument("--validation-per-class", type=positive_int, default=100)
    training.add_argument("--test-per-class", type=positive_int, default=200)
    training.add_argument("--epochs", type=positive_int, default=12)
    training.add_argument("--binary-epochs", type=positive_int, default=3)
    training.add_argument("--resolution", type=positive_int, default=96)
    training.add_argument("--batch-size", type=positive_int, default=64)
    training.add_argument("--feature-batch-size", type=positive_int, default=128)
    training.add_argument("--learning-rate", type=float, default=0.003)
    training.set_defaults(action=run)
    inference = commands.add_parser("predict")
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--index", type=int, default=0)
    inference.set_defaults(action=predict)
    for command in (training, inference):
        command.add_argument("--data-dir", default="./data")
        command.add_argument("--weights-cache", type=Path, default=Path("data/torch-hub"))
        command.add_argument("--threads", type=positive_int, default=2)
    args = parser.parse_args()
    if args.action is run:
        args.tasks = list(dict.fromkeys(args.tasks or TASKS))
        if not 0 < args.learning_rate < float("inf"):
            parser.error("--learning-rate must be finite and positive")
    args.action(args)


if __name__ == "__main__":
    main()
