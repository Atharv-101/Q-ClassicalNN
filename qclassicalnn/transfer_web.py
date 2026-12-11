"""Serve the saved CIFAR-10 transfer-learning models on the local dashboard."""

import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from qclassicalnn.cnn_comparison import checkpoint_hash

IMAGE_SIDE = 32
IMAGE_BYTES = IMAGE_SIDE ** 2 * 3


class TransferSetupError(RuntimeError):
    """A data or weights setup failure with a message suitable for the dashboard."""


class TransferDemo:
    def __init__(self, data_dir, results_dir):
        self.results_dir = results_dir
        self.report = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
        self.gallery = torch.load(results_dir / "demo_gallery.pt", map_location="cpu", weights_only=True)
        self.gallery_classes = {label: row for row, label in enumerate(self.gallery["classes"])}
        self.weights_dir = Path(data_dir) / "torch-hub"
        self.backbone = None
        self.heads = {}
        self.configure_wide_model()
        self.gallery_predictions = self.load_gallery_predictions()

    def load_gallery_predictions(self):
        path = self.results_dir / "demo_predictions.pt"
        config = self.report["configuration"]
        if (not path.is_file() or self.gallery["resolution"] != config["input_resolution"]
                or self.gallery["backbone"] != config["backbone"]):
            return {}
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["gallery_sha256"] != checkpoint_hash(self.results_dir / "demo_gallery.pt"):
            return {}
        predictions = {}
        for task, report in self.report["tasks"].items():
            hashes = saved["checkpoints"].get(task, {})
            models = report["models"]
            checkpoints = {name: self.results_dir / f"{task}-{name}.pt" for name in models}
            if (saved["classes"].get(task) == report["classes"]
                    and hashes.keys() == models.keys() and all(
                file.is_file() and checkpoint_hash(file) == hashes[name]
                for name, file in checkpoints.items()
            )):
                predictions[task] = saved["probabilities"][task]
        return predictions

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
            from qclassicalnn.transfer_experiment import DressedClassifier
            from qclassicalnn.wide_transfer import WideQuantumHead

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
        variants = self.gallery["indices"].shape[1]
        if label not in self.report["tasks"][task]["classes"] or not 0 <= variant < variants:
            raise ValueError("Choose a valid sample for this task.")
        row = self.gallery_classes[label]
        offset = row * variants + variant
        index = self.gallery["indices"][row, variant].item()
        pixels = self.gallery["pixels"][offset]
        config = self.report["configuration"]
        if (self.gallery["resolution"] == config["input_resolution"]
                and self.gallery["backbone"] == config["backbone"]):
            return pixels, index, self.gallery["features"][offset:offset + 1]
        return pixels, index, self.features(pixels)

    def features(self, pixels):
        from qclassicalnn.transfer_experiment import extract_features, feature_extractor

        if self.backbone is None:
            try:
                self.backbone = feature_extractor(self.weights_dir)
            except (OSError, RuntimeError) as exc:
                raise TransferSetupError(
                    "Could not load the ResNet-18 weights for this image. Check your "
                    "internet connection and data folder permissions, then try again. "
                    "Bundled photos are available without this download."
                ) from exc
        image = pixels.permute(2, 0, 1).unsqueeze(0)
        return extract_features(self.backbone, image,
                                self.report["configuration"]["input_resolution"])

    @torch.no_grad()
    def classify(self, task, pixels, label=None, index=None, *, features=None, probabilities=None):
        if task not in self.report["tasks"]:
            raise ValueError("Choose a valid task.")
        classes = self.report["tasks"][task]["classes"]
        if probabilities is None:
            if features is None:
                features = self.features(pixels)
            probabilities = {
                name: head(features).softmax(dim=1)[0]
                for name, head in self.load_heads(task).items()
            }
        predictions = {
            name: {"label": classes[scores.argmax().item()], "probabilities": scores.tolist()}
            for name, scores in probabilities.items()
        }
        return {
            "index": index, "label": label, "pixels": pixels.flatten().tolist(),
            "variants": self.gallery["indices"].shape[1] if label is not None else None,
            "predictions": predictions,
        }

    def predict(self, task, label, variant):
        pixels, index, features = self.sample(task, label, variant)
        cached = self.gallery_predictions.get(task)
        probabilities = None
        if cached is not None:
            offset = self.gallery_classes[label] * self.gallery["indices"].shape[1] + variant
            probabilities = {name: scores[offset] for name, scores in cached.items()}
        return self.classify(task, pixels, label, index, features=features, probabilities=probabilities)

    @torch.no_grad()
    def circuit_archive(self, task, pixels, *, features=None):
        import pennylane as qml
        from qclassicalnn.transfer_experiment import WIRES, dressed_circuit

        if task not in self.report["tasks"]:
            raise ValueError("Choose a valid task.")
        if features is None:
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
