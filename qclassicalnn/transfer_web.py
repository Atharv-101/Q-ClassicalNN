"""Serve the saved CIFAR-10 transfer-learning models on the local dashboard."""

import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import pennylane as qml
import torch
from torchvision.datasets import CIFAR10

from qclassicalnn.cnn_comparison import checkpoint_hash
from qclassicalnn.transfer_experiment import (
    DressedClassifier, WIRES, dressed_circuit, extract_features, feature_extractor,
)
from qclassicalnn.wide_transfer import WideQuantumHead

IMAGE_SIDE = 32
IMAGE_BYTES = IMAGE_SIDE ** 2 * 3


class TransferSetupError(RuntimeError):
    """A data or weights setup failure with a message suitable for the dashboard."""


class TransferDemo:
    def __init__(self, data_dir, results_dir):
        self.results_dir = results_dir
        self.report = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
        try:
            self.dataset = CIFAR10(data_dir, train=False, download=True)
        except (OSError, RuntimeError) as exc:
            raise TransferSetupError(
                "Could not prepare CIFAR-10. Check your internet connection and that "
                "the data folder is writable, then reload this page."
            ) from exc
        targets = torch.as_tensor(self.dataset.targets)
        self.gallery = {
            name: (targets == index).nonzero(as_tuple=True)[0][:12].tolist()
            for index, name in enumerate(self.dataset.classes)
        }
        try:
            self.backbone = feature_extractor(Path(data_dir) / "torch-hub")
        except (OSError, RuntimeError) as exc:
            raise TransferSetupError(
                "Could not load the pretrained ResNet-18 weights. Check your internet "
                "connection and that the data folder is writable, then reload this page."
            ) from exc
        self.heads = {}
        self.configure_wide_model()

    def configure_wide_model(self):
        report = self.results_dir / "wide_metrics.json"
        weights = self.results_dir / "all-classes-wide.pt"
        baseline = self.results_dir / "all-classes-quantum.pt"
        if not (report.is_file() and weights.is_file() and baseline.is_file()):
            return
        wide = json.loads(report.read_text(encoding="utf-8"))
        task = self.report["tasks"].get("all-classes")
        if (task and wide["classes"] == task["classes"]
                and all(wide[key] == task[key] for key in
                        ("train_examples", "validation_examples", "test_examples"))
                and wide["resolution"] == self.report["configuration"]["input_resolution"]
                and checkpoint_hash(weights) == wide["checkpoint_sha256"]
                and checkpoint_hash(baseline) == wide["baseline_checkpoint_sha256"]):
            task["models"]["wide"] = wide["model"]
            task["wide"] = {"depth": wide["depth"], "branches": wide["branches"]}

    def load_heads(self, task):
        if task not in self.heads:
            heads = {}
            resolution = self.report["configuration"]["input_resolution"]
            task_report = self.report["tasks"][task]
            for name in task_report["models"]:
                saved = torch.load(self.results_dir / f"{task}-{name}.pt",
                                   map_location="cpu", weights_only=True)
                classes = task_report["classes"]
                if saved["classes"] != classes or saved["resolution"] != resolution:
                    raise ValueError("Checkpoints and benchmark configuration do not match.")
                if name == "wide":
                    model = WideQuantumHead(len(classes), saved["depth"])
                else:
                    if saved["quantum"] != (name == "quantum"):
                        raise ValueError("Checkpoint has an unexpected model type.")
                    model = DressedClassifier(len(classes), saved["depth"], quantum=saved["quantum"])
                model.load_state_dict(saved["state_dict"])
                heads[name] = model.eval()
            self.heads[task] = heads
        return self.heads[task]

    def sample(self, task, label, variant):
        if task not in self.report["tasks"]:
            raise ValueError("Choose a valid task.")
        if label not in self.report["tasks"][task]["classes"] or not 0 <= variant < len(self.gallery[label]):
            raise ValueError("Choose a valid sample for this task.")
        index = self.gallery[label][variant]
        return torch.from_numpy(self.dataset.data[index]), index

    def features(self, pixels):
        image = pixels.permute(2, 0, 1).unsqueeze(0)
        return extract_features(self.backbone, image,
                                self.report["configuration"]["input_resolution"])

    @torch.no_grad()
    def classify(self, task, pixels, label=None, index=None):
        if task not in self.report["tasks"]:
            raise ValueError("Choose a valid task.")
        classes = self.report["tasks"][task]["classes"]
        features = self.features(pixels)
        predictions = {}
        for name, head in self.load_heads(task).items():
            probabilities = head(features).softmax(dim=1)[0]
            predictions[name] = {
                "label": classes[probabilities.argmax().item()],
                "probabilities": probabilities.tolist(),
            }
        return {
            "index": index, "label": label, "pixels": pixels.flatten().tolist(),
            "variants": len(self.gallery[label]) if label is not None else None,
            "predictions": predictions,
        }

    def predict(self, task, label, variant):
        pixels, index = self.sample(task, label, variant)
        return self.classify(task, pixels, label, index)

    @torch.no_grad()
    def circuit_archive(self, task, pixels):
        if task not in self.report["tasks"]:
            raise ValueError("Choose a valid task.")
        features = self.features(pixels)
        circuits = {}
        heads = self.load_heads(task)
        original = heads["quantum"]
        circuits["original"] = (original.encoder(features).tanh() * (torch.pi / 2),
                                original.middle.weights)
        if "wide" in heads:
            wide = heads["wide"]
            circuits["wide"] = (wide.encode(features)[0], wide.middle.weights)
        buffer = io.BytesIO()
        tape = qml.tape.make_qscript(dressed_circuit)
        with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
            decoders = {}
            for name, (angles, weights) in circuits.items():
                files = []
                for number, branch in enumerate(angles, start=1):
                    filename = f"{name}-{number}.qasm"
                    archive.writestr(filename, tape(branch, weights).to_openqasm(wires=WIRES))
                    files.append(filename)
                decoders[name] = {
                    "circuits_in_order": files,
                    "decoder_weights": heads["quantum" if name == "original" else name].decoder.weight.tolist(),
                    "decoder_bias": heads["quantum" if name == "original" else name].decoder.bias.tolist(),
                }
            archive.writestr("readout.json", json.dumps({
                "classes": self.report["tasks"][task]["classes"], "models": decoders,
                "readout": "Estimate Pauli-Z on wires 0 through 3 for each circuit in order. "
                           "Concatenate the expectations and apply the decoder and softmax.",
            }, indent=2))
        return buffer.getvalue()
