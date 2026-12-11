"""Serve the local MNIST dashboard using the saved PennyLane model."""

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import torch
from torchvision import datasets, transforms

from qclassicalnn.cnn_comparison import DigitCNN, checkpoint_hash
from qclassicalnn.quantum_classifier import image_features
from qclassicalnn.quantum_reflections import QuantumReflectionClassifier, load_quantum_checkpoint

WEB = Path(__file__).with_name("web")
RESULTS = Path(__file__).resolve().parent.parent / "results"
DEFAULT_RESULTS = RESULTS / "quantum_reflections_full"
DEFAULT_HARDWARE = RESULTS / "quantum_hardware"
DEFAULT_COMPARISON = RESULTS / "cnn_comparison"
DEFAULT_TRANSFER = RESULTS / "transfer_learning"
GALLERY_SIZE = 12
SHOTS = 1024
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
    "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
    "/compare": ("compare.html", "text/html; charset=utf-8"),
    "/compare.css": ("compare.css", "text/css; charset=utf-8"),
    "/compare.js": ("compare.js", "text/javascript; charset=utf-8"),
    "/transfer": ("transfer.html", "text/html; charset=utf-8"),
    "/transfer.js": ("transfer.js", "text/javascript; charset=utf-8"),
}


class DigitDashboard:
    def __init__(self, results, data_dir, hardware_dir=DEFAULT_HARDWARE,
                 comparison_dir=DEFAULT_COMPARISON):
        self.hardware_results = hardware_dir / "results.json"
        self.data_dir = data_dir
        self.transfer = None
        self.comparison_dir = comparison_dir
        self.comparison = None
        self.benchmark = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
        self.model = load_quantum_checkpoint(results / "quantum.pt")
        self.features = self.model.features if isinstance(self.model, QuantumReflectionClassifier) else image_features
        self.sampled = self.model.sampled_predictor(shots=SHOTS, seed=7)
        self.dataset = datasets.MNIST(data_dir, train=False, download=True,
                                      transform=transforms.ToTensor())
        self.gallery = [
            (self.dataset.targets == digit).nonzero(as_tuple=True)[0][:GALLERY_SIZE].tolist()
            for digit in range(10)
        ]

    def sample(self, digit, variant):
        index = self.gallery[digit][variant]
        image, label = self.dataset[index]
        return image, label, index

    def preview(self, digit, variant):
        image, label, index = self.sample(digit, variant)
        return {
            "label": label,
            "index": index,
            "pixels": image.flatten().tolist(),
            "pooled": self.features(image.unsqueeze(0))[0].tolist(),
        }

    @torch.no_grad()
    def predict(self, digit, variant, mode):
        image, _, index = self.sample(digit, variant)
        predict = self.sampled if mode == "sampled" else self.model
        probabilities = predict(image.unsqueeze(0))[0]
        return {
            "index": index,
            "prediction": probabilities.argmax().item(),
            "probabilities": probabilities.tolist(),
            "shots": SHOTS if mode == "sampled" else None,
        }

    def handle(self, handler):
        url = urlsplit(handler.path)
        static_path = "/transfer" if url.path == "/" and parse_qs(url.query).get("dataset") == ["cifar10"] else url.path
        if static_path in STATIC:
            name, mime = STATIC[static_path]
            handler.respond((WEB / name).read_bytes(), mime)
            return
        if url.path == "/api/benchmark":
            handler.json_response(self.benchmark)
            return
        if url.path in ("/api/compare", "/api/compare/sample"):
            self.handle_comparison(handler, url)
            return
        if url.path in ("/api/transfer", "/api/transfer/sample", "/api/transfer/circuit"):
            self.handle_transfer(handler, url)
            return
        if url.path == "/api/hardware":
            result = (json.loads(self.hardware_results.read_text(encoding="utf-8"))
                      if self.hardware_results.is_file() else None)
            handler.json_response(result)
            return
        if url.path not in ("/api/sample", "/api/predict", "/api/circuit"):
            handler.json_response({"error": "Page unavailable."}, HTTPStatus.NOT_FOUND)
            return

        query = parse_qs(url.query)
        try:
            digit = int(query.get("digit", ["0"])[0])
            variant = int(query.get("variant", ["0"])[0])
            mode = query.get("mode", ["exact"])[0]
            if not (0 <= digit <= 9 and 0 <= variant < len(self.gallery[digit])):
                raise ValueError
            if mode not in ("exact", "sampled"):
                raise ValueError
        except ValueError:
            handler.json_response({"error": "Choose a valid digit, sample and inference mode."},
                                  HTTPStatus.BAD_REQUEST)
            return

        if url.path == "/api/sample":
            handler.json_response(self.preview(digit, variant))
        elif url.path == "/api/predict":
            handler.json_response(self.predict(digit, variant, mode))
        else:
            image, _, index = self.sample(digit, variant)
            handler.respond(
                self.model.export_qasm(image).encode("utf-8"),
                "text/plain; charset=utf-8",
                filename=f"mnist_{index}.qasm",
            )

    def load_comparison(self):
        if self.comparison is None:
            report = json.loads((self.comparison_dir / "metrics.json").read_text(encoding="utf-8"))
            cnn_path = self.comparison_dir / "cnn.pt"
            quantum_path = DEFAULT_RESULTS / "quantum.pt"
            expected = report["configuration"]["checkpoint_sha256"]
            if any(checkpoint_hash(path) != expected[name] for name, path in
                   (("quantum", quantum_path), ("cnn", cnn_path))):
                raise ValueError("The model checkpoints changed. Regenerate the comparison benchmark.")
            quantum = load_quantum_checkpoint(quantum_path)
            cnn = DigitCNN()
            cnn.load_state_dict(torch.load(cnn_path, weights_only=True, map_location="cpu"))
            self.comparison = (report, quantum, cnn.eval())
        return self.comparison

    @torch.inference_mode()
    def handle_comparison(self, handler, url):
        try:
            report, quantum, cnn = self.load_comparison()
        except FileNotFoundError:
            handler.json_response({"error": "Run python -m qclassicalnn.cnn_comparison to create the benchmark."},
                                  HTTPStatus.SERVICE_UNAVAILABLE)
            return
        except ValueError:
            handler.json_response({"error": "Comparison files are stale or invalid. Regenerate the benchmark."},
                                  HTTPStatus.SERVICE_UNAVAILABLE)
            return
        if url.path == "/api/compare":
            handler.json_response(report)
            return
        query = parse_qs(url.query)
        try:
            digit = int(query.get("digit", ["7"])[0])
            variant = int(query.get("variant", ["0"])[0])
            if not 0 <= digit < len(self.gallery) or not 0 <= variant < len(self.gallery[digit]):
                raise ValueError
        except ValueError:
            handler.json_response({"error": "Choose a valid digit and sample."}, HTTPStatus.BAD_REQUEST)
            return
        image, label, index = self.sample(digit, variant)
        images = image.unsqueeze(0)
        predictions = {}
        for name, values in (("quantum", quantum(images)), ("cnn", cnn(images).softmax(dim=1))):
            predictions[name] = {
                "digit": values[0].argmax().item(),
                "probabilities": values[0].tolist(),
            }
        handler.json_response({
            "index": index, "label": label, "pixels": image.flatten().tolist(),
            "variants": len(self.gallery[digit]), "predictions": predictions,
        })


    def handle_transfer(self, handler, url, pixels=None):
        from qclassicalnn.transfer_web import TransferDemo, TransferSetupError

        try:
            if self.transfer is None:
                self.transfer = TransferDemo(self.data_dir, DEFAULT_TRANSFER)
            if url.path == "/api/transfer":
                handler.json_response(self.transfer.report)
                return
            query = parse_qs(url.query)
            task = query.get("task", ["cats-dogs"])[0]
            label = query.get("label", ["cat"])[0]
            variant = int(query.get("variant", ["0"])[0])
            if url.path == "/api/transfer/circuit":
                features = None
                if pixels is None:
                    pixels, _, features = self.transfer.sample(task, label, variant)
                handler.respond(self.transfer.circuit_archive(task, pixels, features=features),
                                "application/zip", filename=f"{task}-circuits.zip")
            elif pixels is not None:
                handler.json_response(self.transfer.classify(task, pixels))
            else:
                handler.json_response(self.transfer.predict(task, label, variant))
        except ValueError as exc:
            handler.json_response({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except TransferSetupError as exc:
            handler.log_error("Transfer setup failed: %s", exc.__cause__)
            handler.json_response({"error": str(exc)}, HTTPStatus.SERVICE_UNAVAILABLE)
        except (OSError, RuntimeError) as exc:
            handler.log_error("Transfer models unavailable: %s", exc)
            handler.json_response({
                "error": "The saved transfer checkpoints or metrics could not be loaded. "
                         "Check that results/transfer_learning was included in the GitHub download."
            }, HTTPStatus.SERVICE_UNAVAILABLE)


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.dashboard.handle(self)

    def do_POST(self):
        from qclassicalnn.transfer_web import IMAGE_BYTES, IMAGE_SIDE

        url = urlsplit(self.path)
        if url.path not in ("/api/transfer/upload", "/api/transfer/circuit"):
            self.json_response({"error": "Page unavailable."}, HTTPStatus.NOT_FOUND)
            return
        if (self.headers.get_content_type() != "application/octet-stream"
                or self.headers.get("Content-Length") != str(IMAGE_BYTES)):
            self.json_response({"error": "Expected a 32 × 32 RGB image."}, HTTPStatus.BAD_REQUEST)
            return
        pixels = bytearray(self.rfile.read(IMAGE_BYTES))
        if len(pixels) != IMAGE_BYTES:
            self.json_response({"error": "Incomplete image."}, HTTPStatus.BAD_REQUEST)
            return
        image = torch.frombuffer(pixels, dtype=torch.uint8).reshape(IMAGE_SIDE, IMAGE_SIDE, 3)
        self.server.dashboard.handle_transfer(self, url, image)

    def respond(self, body, mime, status=HTTPStatus.OK, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def json_response(self, data, status=HTTPStatus.OK):
        self.respond(json.dumps(data).encode("utf-8"), "application/json", status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--hardware-dir", type=Path, default=DEFAULT_HARDWARE)
    parser.add_argument("--comparison-dir", type=Path, default=DEFAULT_COMPARISON)
    args = parser.parse_args()
    # PennyLane imports Matplotlib. Reuse its font cache on subsequent launches.
    os.environ.setdefault("MPLCONFIGDIR", str(Path(args.data_dir).resolve() / "matplotlib"))
    torch.set_num_threads(1)
    try:
        dashboard = DigitDashboard(args.results_dir, args.data_dir, args.hardware_dir, args.comparison_dir)
    except FileNotFoundError as exc:
        parser.exit(1, f"Missing dashboard input: {exc.filename}\n"
                    "Run python -m qclassicalnn.accuracy_experiment --full-mnist first.\n")
    with HTTPServer(("127.0.0.1", args.port), DashboardHandler) as server:
        server.dashboard = dashboard
        print(f"Local dashboard: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
