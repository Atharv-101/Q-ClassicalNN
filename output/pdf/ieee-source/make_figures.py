"""Generate the paper figures from saved experiment results and the full checkpoint."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--project-root", type=Path, default=Path.cwd())
args = parser.parse_args()
project = args.project_root
results = project / "results"
out = Path(__file__).resolve().parent / "figures"
out.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": "#20243b", "text.color": "#20243b",
    "axes.titleweight": "bold",
})
purple, blue, rust = "#493491", "#166686", "#b25b31"


def save(fig, name):
    for extension in ("pdf", "png"):
        fig.savefig(out / f"{name}.{extension}", dpi=300)
    plt.close(fig)


def report(dir_name):
    return json.loads((results / dir_name / "metrics.json").read_text())


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


base = report("quantum_digits")
small = report("quantum_reflections")
full = report("quantum_reflections_full")

fig, axes = plt.subplots(2, 1, figsize=(7.05, 1.82), layout="constrained")
pipelines = [
    ("Original binary hybrid", "#e5eff6", (
        ("MNIST input", "28 × 28 grayscale"),
        ("Classical encoder", "784 → 4 features"),
        ("Angle encoding", "4 qubits · 2 layers"),
        ("Pauli-Z readout", "4 expectations"),
        ("Classical output", "Digits 0 and 1"),
    )),
    ("Ten-digit reflection classifier", "#eee9fa", (
        ("MNIST input", "28 × 28 grayscale"),
        ("Average pooling", "14 × 14 features"),
        ("Amplitude state", "256 entries · 8 qubits"),
        ("Learned reflections", "28 unitary updates"),
        ("Digit probabilities", "256 outcomes → 10 bins"),
    )),
]
for ax, (name, fill, steps) in zip(axes, pipelines):
    ax.set_axis_off()
    ax.text(.01, .84, name, weight="bold", transform=ax.transAxes, fontsize=8)
    for i, (title, detail) in enumerate(steps):
        left = .01 + .20 * i
        ax.add_patch(plt.Rectangle((left, .07), .18, .64, color=fill,
                                  transform=ax.transAxes, linewidth=0))
        ax.text(left + .09, .48, title, weight="bold", ha="center",
                transform=ax.transAxes, fontsize=7.6)
        ax.text(left + .09, .25, detail, ha="center", transform=ax.transAxes, fontsize=6.7)
        if i < 4:
            ax.annotate("", (left+.199, .40), (left+.181, .40), xycoords=ax.transAxes,
                        arrowprops={"arrowstyle": "->", "color": purple})

save(fig, "pipeline")

fig, (loss, timing, matrix) = plt.subplots(1, 3, figsize=(7.05, 2.0),
                                         width_ratios=(1.4, 1.35, .8), layout="constrained")
stage = rows(results / "stage_i" / "learning_curves.csv")
summary = rows(results / "stage_i" / "summary.csv")
for row, label, color in zip(summary, ("Hybrid", "MLP"), (purple, blue)):
    model = [r for r in stage if r["model"] == row["model"]]
    for key, style, split in (("train_loss", "-", "train"), ("test_loss", "--", "test")):
        values = [np.mean([float(r[key]) for r in model if int(r["epoch"]) == epoch])
                  for epoch in (1, 2, 3)]
        loss.plot((1, 2, 3), values, style, color=color, marker="o",
                  linewidth=1.3, markersize=3, label=f"{label} {split}")
loss.set(xlabel="Epoch", xticks=(1, 2, 3), ylabel="Cross-entropy loss", yscale="log",
         title="Binary loss (three seeds)")
loss.legend(fontsize=6.8, ncol=2, frameon=False)
comparisons = [rows(results / name)[1] for name in
               ("model_comparison.csv", "model_comparison02.csv")]
x = np.arange(3)
for index, (column, color, label) in enumerate((
    ("Q-ClassicalNN", purple, "Hybrid"), ("Classical NN", blue, "MLP"),
)):
    values = [float(row[column]) * 1000 for row in comparisons]
    values.append(float(summary[index]["median_inference_seconds"]) * 1000)
    timing.bar(x + (index - .5) * .33, values, width=.33, label=label, color=color)
timing.set(yscale="log", ylabel="Time (ms, log scale)", title="Binary inference timing",
           xticks=x, xticklabels=("Other run", "Draft", "Repeated"))
matrix.imshow([[500, 0], [0, 500]], cmap="Purples", vmin=0, vmax=500)
for i in range(2):
    for j in range(2):
        matrix.text(j, i, 500 if i == j else 0, ha="center", va="center",
                    color="white" if i == j else "#20243b", fontsize=8)
matrix.set(title="Hybrid counts", xlabel="Predicted digit", ylabel="True digit",
           xticks=(0, 1), yticks=(0, 1))
save(fig, "binary_results")

fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.1), layout="constrained")
groups = [
    (("Angle exact", base["models"]["quantum"]["accuracy_pct"]),
     ("Angle 1,024 shots", base["models"]["quantum_sampled"]["accuracy_pct"]),
     ("Pooled linear", base["models"]["pooled_linear"]["accuracy_pct"]),
     ("CNN", 86.9),
     ("Reflection 30k", small["models"]["quantum"]["accuracy_pct"]),
     ("Reflection 30k, shots", small["models"]["quantum_sampled"]["accuracy_pct"]),
     ("Reflection 55k", full["reference_subset"]["quantum"]["accuracy_pct"])),
    (("Reflection 30k", full["models"]["quantum_previous"]["accuracy_pct"]),
     ("Reflection 55k", full["models"]["quantum"]["accuracy_pct"]),
     ("Reflection 55k, shots", full["models"]["quantum_sampled"]["accuracy_pct"])),
]
for ax, items, title in zip(axes, groups, ("Balanced reference test (1,000)", "Official test split (10,000)")):
    items = list(reversed(items))
    labels, values = zip(*items)
    colors = [blue if name in ("CNN", "Pooled linear") else purple for name in labels]
    bars = ax.barh(np.arange(len(labels)), values, color=colors, height=.58)
    for bar, value in zip(bars, values):
        ax.text(value + 1.3, bar.get_y() + bar.get_height() / 2,
                f"{value:.2f}".rstrip("0").rstrip(".") + "%", va="center", fontsize=7)
    ax.set(yticks=np.arange(len(labels)), yticklabels=labels, xlim=(0, 112),
           xticks=(0, 25, 50, 75, 100), xlabel="Accuracy (%)", title=title)
    ax.tick_params(axis="y", labelsize=7, length=0)
save(fig, "accuracy")

fig, axes = plt.subplots(2, 5, figsize=(7.05, 3.2), layout="constrained")
panels = [
    (base, "quantum", "Angle · exact"),
    (base, "quantum_sampled", "Angle · 1,024 shots"),
    (base, "pooled_linear", "Pooled linear"),
    (small, "quantum", "30k reflection · exact"),
    (small, "quantum_sampled", "30k reflection · shots"),
    ({"models": full["reference_subset"]}, "quantum", "55k · reference"),
    (full, "quantum_previous", "30k · full, exact"),
    (full, "quantum", "55k · full, exact"),
    (full, "quantum_sampled", "55k · full, shots"),
]
for index, (ax, (run, model, title)) in enumerate(zip(axes.flat, panels)):
    counts = np.array(run["models"][model]["confusion_matrix"])
    percent = counts / counts.sum(axis=1, keepdims=True) * 100
    heat = ax.imshow(percent, cmap="Purples", vmin=0, vmax=100)
    ax.set(title=title, xticks=range(10), yticks=range(10))
    ax.title.set_fontsize(6.7)
    ax.tick_params(length=0, labelsize=5.7, pad=1.0)
    if index % 5 == 0:
        ax.set_ylabel("True digit", fontsize=7, labelpad=2)
    if index >= 5:
        ax.set_xlabel("Predicted digit", fontsize=7, labelpad=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
axes.flat[-1].set_axis_off()
bar = fig.colorbar(heat, ax=axes, fraction=.025, pad=.025, ticks=(0, 50, 100), shrink=.9)
bar.set_label("Row share (%)", fontsize=7.0)
bar.ax.tick_params(labelsize=6.3)
save(fig, "confusion_matrices")

fig, (left, right) = plt.subplots(1, 2, figsize=(7.05, 2.0), layout="constrained")
for directory, label, color in (("quantum_reflections", "30k training", blue),
                                ("quantum_reflections_full", "55k training", purple)):
    data = rows(results / directory / "training_history.csv")
    epoch = [int(r["epoch"]) for r in data]
    left.plot(epoch, [float(r["train_loss"]) for r in data], color=color, label=label)
    left.plot(epoch, [float(r["validation_loss"]) for r in data], "--", color=color)
    validation = [float(r["validation_accuracy_pct"]) for r in data]
    right.plot(epoch, validation, color=color, label=label)
    best = int(report(directory)["configuration"]["best_epoch"])
    right.scatter([best], [validation[best - 1]], color=color, zorder=4, s=23)
left.set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Training (solid) and validation (dashed)")
right.set(xlabel="Epoch", ylabel="Validation accuracy (%)", title="Checkpoint selection")
right.legend(frameon=False, fontsize=7.5)
save(fig, "reflection_learning")

fig, (curve, latency) = plt.subplots(1, 2, figsize=(7.05, 1.9), layout="constrained")
history = rows(results / "quantum_digits" / "training_history.csv")
for model, color, label in (("quantum", purple, "Angle circuit"), ("pooled_linear", blue, "Pooled linear")):
    data = [row for row in history if row["model"] == model]
    curve.plot([int(row["epoch"]) for row in data], [float(row["train_loss"]) for row in data],
               marker="o", markersize=3, color=color, label=label)
curve.set(xlabel="Epoch", ylabel="Training loss", xticks=range(1, 6), title="Original ten-digit run")
curve.legend(frameon=False, fontsize=7)
labels = ["Classical CNN", "Angle circuit"]
values = [31.0945, 877.2366]
latency.barh(labels, values, color=(blue, purple), height=.54)
latency.set(xlabel="Median time (ms)", xlim=(0, 1050), title="CPU inference on 1,000 images")
for i, value in enumerate(values):
    latency.text(value + 16, i, f"{value:.0f} ms", va="center", fontsize=7.5)
save(fig, "angle_and_cnn")

import torch
from torchvision import datasets, transforms
from qclassicalnn.quantum_reflections import load_quantum_checkpoint

torch.set_num_threads(1)
dataset = datasets.MNIST(project / "data", train=False, download=False,
                         transform=transforms.ToTensor())
classifier = load_quantum_checkpoint(results / "quantum_reflections_full" / "quantum.pt")
indices = [(dataset.targets == digit).nonzero(as_tuple=True)[0][0].item() for digit in range(10)]
samples = [dataset[index] for index in indices]
images = torch.stack([image for image, label in samples])
with torch.no_grad():
    predicted = classifier(images).argmax(dim=1).tolist()
    pooled = classifier.features(images).reshape(-1, 14, 14)
fig, axes = plt.subplots(2, 10, figsize=(7.05, 1.65), layout="constrained")
for digit in range(10):
    axes[0, digit].imshow(images[digit, 0], cmap="gray", vmin=0, vmax=1)
    axes[1, digit].imshow(pooled[digit], cmap="gray", vmin=0, vmax=1)
    axes[0, digit].set_title(str(digit), fontsize=7.5)
    axes[1, digit].set_xlabel(str(predicted[digit]), fontsize=7.5,
                              color=purple if predicted[digit] == digit else rust, labelpad=2)
    for ax in axes[:, digit]:
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
save(fig, "sample_predictions")
