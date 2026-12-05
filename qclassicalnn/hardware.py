"""Prepare, submit, and collect real IBM Quantum inference jobs."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

DEFAULT_CHECKPOINT = Path("results/quantum_reflections_full/quantum.pt")
DEFAULT_RUN = Path("results/quantum_hardware")
WIRES = 8
CLASSES = 10


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digit_probabilities(counts, architecture):
    totals = [0.0] * CLASSES
    for bitstring, weight in counts.items():
        bits = bitstring.replace(" ", "")
        if len(bits) != WIRES or any(bit not in "01" for bit in bits):
            raise ValueError(f"Expected an {WIRES}-bit measurement from register c.")
        # Qiskit prints c[7] first. In the PennyLane model, wire 0 is the MSB.
        basis = int(bits[::-1], 2)
        digit = basis % CLASSES if architecture == "reflections" else basis * CLASSES // 2**WIRES
        totals[digit] += weight
    total = sum(totals)
    if total <= 0 or not math.isfinite(total):
        raise ValueError("The measurement distribution is empty or invalid.")
    return [count / total for count in totals]


def prepare(args):
    import torch
    from torchvision import datasets, transforms

    from qclassicalnn.quantum_reflections import QuantumReflectionClassifier, load_quantum_checkpoint

    torch.set_num_threads(1)
    model = load_quantum_checkpoint(args.checkpoint)
    architecture = "reflections" if isinstance(model, QuantumReflectionClassifier) else "angle"
    dataset = datasets.MNIST(args.data_dir, train=False, download=True,
                             transform=transforms.ToTensor())
    indices = list(dict.fromkeys(args.index or [0]))
    if not all(0 <= index < len(dataset) for index in indices):
        raise SystemExit(f"Choose test indices between 0 and {len(dataset) - 1}.")
    args.run_dir.mkdir(parents=True, exist_ok=False)
    samples = []
    for index in indices:
        image, label = dataset[index]
        with torch.no_grad():
            probabilities = model(image.unsqueeze(0))[0].tolist()
        qasm = model.export_qasm(image)
        filename = f"mnist_{index}.qasm"
        (args.run_dir / filename).write_text(qasm, encoding="utf-8")
        samples.append({
            "index": index, "true_digit": label, "qasm": filename,
            "sha256": hashlib.sha256(qasm.encode()).hexdigest(),
            "gate_instructions": len(qasm.splitlines()) - 4 - WIRES,
            "ideal_probabilities": probabilities,
        })
        print(f"Prepared image {index} with {samples[-1]['gate_instructions']:,} gate instructions.")
    write_json(args.run_dir / "manifest.json", {
        "architecture": architecture, "checkpoint": str(args.checkpoint),
        "register": "c", "samples": samples,
    })


def circuits_from(run_dir):
    from qiskit import qasm2

    manifest = read_json(run_dir / "manifest.json")
    circuits = []
    for sample in manifest["samples"]:
        qasm = (run_dir / sample["qasm"]).read_text(encoding="utf-8")
        if hashlib.sha256(qasm.encode()).hexdigest() != sample["sha256"]:
            raise SystemExit(f"Circuit changed after preparation: {sample['qasm']}")
        circuits.append(qasm2.loads(qasm, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS))
    return manifest, circuits


def check(args):
    from qiskit.quantum_info import Statevector

    manifest, circuits = circuits_from(args.run_dir)
    for sample, circuit in zip(manifest["samples"], circuits, strict=True):
        basis = Statevector.from_instruction(circuit.remove_final_measurements(inplace=False)).probabilities_dict()
        probabilities = digit_probabilities(basis, manifest["architecture"])
        error = max(abs(actual - expected) for actual, expected in
                    zip(probabilities, sample["ideal_probabilities"], strict=True))
        print(f"Image {sample['index']}: max probability error {error:.2e}")
        if error > 1e-5:
            raise SystemExit("Exported circuit differs from the saved model.")


def service_connection():
    from qiskit_ibm_runtime import QiskitRuntimeService

    token = os.environ.get("IBM_QUANTUM_TOKEN")
    instance = os.environ.get("IBM_QUANTUM_INSTANCE")
    kwargs = {"channel": "ibm_quantum_platform"}
    if instance:
        kwargs["instance"] = instance
    if token:
        kwargs["token"] = token
    return QiskitRuntimeService(**kwargs)


def submit(args):
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime import SamplerV2

    job_file = args.run_dir / "job.json"
    if job_file.exists():
        raise SystemExit("This directory already has a job. Use collect or prepare a new directory.")
    manifest, circuits = circuits_from(args.run_dir)
    service = service_connection()
    backend = (service.backend(args.backend) if args.backend else
               service.least_busy(operational=True, simulator=False, min_num_qubits=WIRES))
    if backend.configuration().simulator:
        raise SystemExit("Select a physical IBM QPU.")
    passes = generate_preset_pass_manager(backend=backend, optimization_level=2, seed_transpiler=7)
    transpiled = passes.run(circuits)
    operations = [{"depth": circuit.depth(), "operations": circuit.size()}
                  for circuit in transpiled]
    for index, circuit in enumerate(operations, start=1):
        print(f"Circuit {index}: ISA depth {circuit['depth']:,}, {circuit['operations']:,} operations.")
    if args.transpile_only:
        return
    job = SamplerV2(mode=backend).run(transpiled, shots=args.shots)
    job_id = job.job_id()
    print(f"Submitted job {job_id} to {backend.name}.", flush=True)
    write_json(job_file, {
        "job_id": job_id, "backend": backend.name, "shots_per_image": args.shots,
        "manifest_sha256": hashlib.sha256((args.run_dir / "manifest.json").read_bytes()).hexdigest(),
        "circuits": operations, "architecture": manifest["architecture"],
    })


def collect(args):
    job_record = read_json(args.run_dir / "job.json")
    manifest_path = args.run_dir / "manifest.json"
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != job_record["manifest_sha256"]:
        raise SystemExit("The circuit manifest changed after submission.")
    manifest = read_json(manifest_path)
    job = service_connection().job(job_record["job_id"])
    result = job.result()
    rows = []
    for sample, pub in zip(manifest["samples"], result, strict=True):
        counts = getattr(pub.data, manifest["register"]).get_counts()
        probabilities = digit_probabilities(counts, manifest["architecture"])
        rows.append({
            "index": sample["index"], "true_digit": sample["true_digit"],
            "prediction": max(range(CLASSES), key=probabilities.__getitem__),
            "ideal_prediction": max(range(CLASSES), key=sample["ideal_probabilities"].__getitem__),
            "probabilities": probabilities, "counts": counts,
        })
    write_json(args.run_dir / "results.json", {
        **job_record, "execution": "ibm_quantum_hardware", "samples": rows,
    })
    print(f"Saved {len(rows)} measured predictions to {args.run_dir / 'results.json'}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, action in (("prepare", prepare), ("check", check), ("submit", submit), ("collect", collect)):
        command = commands.add_parser(name)
        command.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
        command.set_defaults(action=action)
        if name == "prepare":
            command.add_argument("--data-dir", default="./data")
            command.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
            command.add_argument("--index", type=int, action="append")
        if name == "submit":
            command.add_argument("--backend")
            command.add_argument("--transpile-only", action="store_true",
                                 help="Compile for the selected IBM backend without running it")
            command.add_argument("--shots", type=positive, default=1024)
    args = parser.parse_args()
    try:
        args.action(args)
    except ModuleNotFoundError as exc:
        if exc.name in ("qiskit", "qiskit_ibm_runtime"):
            parser.exit(1, "Install requirements-hardware.txt to use the IBM Quantum workflow.\n")
        raise


if __name__ == "__main__":
    main()
