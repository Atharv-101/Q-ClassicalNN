"""Train a wider CIFAR-10 quantum readout on the transfer benchmark split."""

import argparse
import json
from pathlib import Path

import pennylane as qml
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from qclassicalnn.cnn_comparison import checkpoint_hash, cnn_log_probs
from qclassicalnn.experiment_report import write_csv
from qclassicalnn.quantum_experiment import evaluate, positive_int, train_model
from qclassicalnn.transfer_experiment import (
    DressedClassifier, OUTPUT, SEED, WIRES, cache_features, dressed_circuit,
    feature_extractor, split_indices,
)

BRANCHES = 8
DEPTH = 3


class WideQuantumHead(nn.Module):
    """Run eight feature groups through a shared four-qubit circuit."""

    def __init__(self, classes, depth=DEPTH):
        super().__init__()
        self.normalize = nn.LayerNorm(512, elementwise_affine=False)
        self.encoder = nn.Linear(512, BRANCHES * len(WIRES))
        circuit = qml.QNode(dressed_circuit, qml.device("default.qubit", wires=WIRES),
                            interface="torch", diff_method="backprop")
        self.middle = qml.qnn.TorchLayer(
            circuit, {"weights": (depth, len(WIRES))},
            init_method={"weights": .01 * torch.randn(depth, len(WIRES))},
        )
        self.decoder = nn.Linear(BRANCHES * len(WIRES), classes)

    def encode(self, features):
        return self.encoder(self.normalize(features)).tanh().reshape(-1, BRANCHES, len(WIRES)) * (torch.pi / 2)

    def forward(self, features):
        angles = self.encode(features).flatten(0, 1)
        measured = self.middle(angles).reshape(len(features), BRANCHES * len(WIRES))
        return self.decoder(measured)


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    base = json.loads((args.results_dir / "metrics.json").read_text())
    task = base["tasks"]["all-classes"]
    classes = task["classes"]
    args.resolution = base["configuration"]["input_resolution"]
    original_path = args.results_dir / "all-classes-quantum.pt"
    original = torch.load(original_path, weights_only=True, map_location="cpu")
    if original["classes"] != classes or original["resolution"] != args.resolution:
        raise ValueError("The baseline checkpoint and benchmark configuration must match.")
    train_source = CIFAR10(args.data_dir, train=True)
    test_source = CIFAR10(args.data_dir, train=False)
    ids = tuple(train_source.class_to_idx[label] for label in classes)
    train_ids, validation_ids = split_indices(
        train_source, ids, task["train_examples"] // len(classes),
        task["validation_examples"] // len(classes)
    )
    test_ids, _ = split_indices(test_source, ids, task["test_examples"] // len(classes))
    backbone = feature_extractor(Path(args.data_dir) / "torch-hub")
    print("Extracting features on the original ten-class split.", flush=True)
    generator = torch.Generator().manual_seed(SEED)
    train = DataLoader(cache_features(train_source, train_ids, backbone, args),
                       batch_size=args.batch_size, shuffle=True, generator=generator)
    validation = DataLoader(cache_features(train_source, validation_ids, backbone, args),
                            batch_size=args.batch_size)
    test = DataLoader(cache_features(test_source, test_ids, backbone, args), batch_size=args.batch_size)
    torch.manual_seed(SEED)
    wide = WideQuantumHead(len(classes))
    history, seconds = train_model(cnn_log_probs, wide, train, args.epochs, .001, validation)
    result = evaluate(cnn_log_probs, wide, test)
    base_model = DressedClassifier(len(classes), original["depth"], quantum=True)
    base_model.load_state_dict(original["state_dict"])
    original_result = evaluate(cnn_log_probs, base_model, test)
    best = max(history, key=lambda row: (row["validation_accuracy_pct"], -row["validation_loss"]))
    result.update(selected_epoch=best["epoch"], training_seconds=seconds,
                  trainable_parameters=sum(p.numel() for p in wide.parameters()))
    summary = {
        "classes": classes, "branches": BRANCHES, "depth": DEPTH, "train_examples": len(train.dataset),
        "validation_examples": len(validation.dataset), "test_examples": len(test.dataset),
        "epochs": args.epochs, "learning_rate": .001, "resolution": args.resolution,
        "baseline_checkpoint_sha256": checkpoint_hash(original_path),
        "model": result, "baseline": original_result,
    }
    output = args.results_dir / "all-classes-wide.pt"
    torch.save({"state_dict": wide.state_dict(), "classes": classes, "depth": DEPTH,
                "resolution": args.resolution}, output)
    summary["checkpoint_sha256"] = checkpoint_hash(output)
    (args.results_dir / "wide_metrics.json").write_text(json.dumps(summary, indent=2) + chr(10))
    write_csv(args.results_dir / "wide_training_history.csv", history)
    print(f"Original {original_result['accuracy_pct']:.2f}% | Wide {result['accuracy_pct']:.2f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--results-dir", type=Path, default=OUTPUT)
    parser.add_argument("--epochs", type=positive_int, default=16)
    parser.add_argument("--batch-size", type=positive_int, default=64)
    parser.add_argument("--feature-batch-size", type=positive_int, default=128)
    parser.add_argument("--threads", type=positive_int, default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
