# Q-ClassicalNN

Q-ClassicalNN is a final-year AI & Data Science Engineering project at Matoshri College of Engineering and Research Centre, Nashik. It compares a hybrid quantum-classical neural network and a classical multilayer perceptron on handwritten MNIST digits 0 and 1.

## Transfer-learning redesign based on Mari et al.

[Mari et al. (2020), *Transfer learning in hybrid classical-quantum neural networks*](https://doi.org/10.22331/q-2020-10-09-340) uses an ImageNet-pretrained ResNet-18 to extract 512 features. Its dressed classifier compresses them to four values, encodes them with Hadamard and Y-rotation gates, applies trainable Y rotations and CNOT entanglers, and sends four Pauli-Z expectations into a classical output layer. The CIFAR-10 examples use cats versus dogs and planes versus cars.

The project reproduces this architecture pattern in `transfer_experiment.py`. It uses a frozen ResNet-18, the paper's five- and four-layer circuit depths for the two binary tasks, and a five-layer extension with ten outputs. It also evaluates a classical four-unit control with the same frozen features and data splits. The existing amplitude-reflection models use direct pixel features and remain available as separate experiments.

```sh
python -m qclassicalnn.transfer_experiment train
python -m qclassicalnn.transfer_experiment predict \
  --checkpoint results/transfer_learning/all-classes-quantum.pt --index 0
```

By default, the experiment uses 250 training, 100 validation, and 200 test images per class, with inputs resized to 96 × 96 and normalized with the pretrained weights' ImageNet statistics. The feature extractor stays frozen while the classifier head is trained on cached features. Pass `--full` to use the whole official dataset outside the validation split, or select a single task with `--task cats-dogs`, `--task planes-cars`, or `--task all-classes`. Checkpoints, reports, and training history are saved in `results/transfer_learning/`. Predictions and benchmarks use a simulator. Dataset sizes, preprocessing and optimizer settings differ from the paper's experiments.

To use the browser demo, run `python -m qclassicalnn.webapp` and pick **CIFAR-10 photos** in the [Digit Lab](http://127.0.0.1:8765/?dataset=cifar10). Choose a task, browse labeled test photos, or upload a JPEG, PNG, or WebP of up to 8 MB. The browser center-crops uploads and sends only 32 × 32 RGB pixels to the local server. The models always predict one of the selected task's classes. The lab shows class probabilities and confusion matrices and can export the selected image's OpenQASM circuits and decoder parameters.

The ten-class view also includes a wider quantum head. It uses eight groups of features and reuses the same four-qubit circuit for each group, yielding 32 measured values for the decoder. On the original 2,000-image test split it scored 77.25% versus 36.10% for the original quantum head and 63.05% for the original classical control. The wider model uses more trainable parameters and a different training schedule. The comparison measures the change in this project on an exact simulator.

```sh
python -m qclassicalnn.wide_transfer
```

This command uses the train, validation, and test sizes recorded by the ten-class transfer run. It saves its own checkpoint, metrics, and training history alongside the original transfer artifacts.

## CIFAR-10 color-image experiment

```sh
python -m qclassicalnn.color_experiment
```

This trains a separate version of the eight-qubit reflection classifier on [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), which contains 32 × 32 RGB images of animals and vehicles. It encodes two pooled RGB grids, 8 × 8 and 4 × 4, as 240 values. It centers and pads those values to 256, normalizes the vector, and applies the same 28 trainable unitary reflections used for MNIST.

The experiment trains on 45,000 images, reserves 500 images per class from the official training split for validation, and evaluates on all 10,000 official test images. The CNN baseline uses the same splits with its own training schedule. Checkpoints are selected by validation accuracy. The quantum model runs on the CPU and also reports ideal 1,024-shot evaluation.

The command writes both checkpoints, per-class classification metrics, confusion matrices, and learning curves to `results/cifar10/`. Load the quantum checkpoint using `qclassicalnn.color_experiment.load_color_checkpoint` with float RGB tensors of shape `[batch, 3, 32, 32]` scaled to [0, 1]. The existing dashboard displays the MNIST experiments.

## Train on the full MNIST dataset

```sh
python -m qclassicalnn.accuracy_experiment --full-mnist
```

The full-data run trains for 24 epochs using 55,000 images. It reserves the last 500 examples of each digit in the official training split for validation and selects the checkpoint by validation accuracy. It evaluates all 10,000 official test images. The run also reevaluates the earlier 30,000-image checkpoint on that same test split.

| Checkpoint | Full test accuracy | Earlier 1,000-image reference subset |
| --- | ---: | ---: |
| 55,000-image run | 88.96% | 86.0% |
| 30,000-image run | 89.49% | 86.5% |

The larger run reached 88.49% with 1,024 simulated shots per image. Its checkpoint, training history, and metrics are saved in [results/quantum_reflections_full](results/quantum_reflections_full). Use `python -m qclassicalnn.webapp --results-dir results/quantum_reflections` to load the earlier checkpoint, which scored higher in this comparison.

## Run inference on an IBM Quantum processor

Training runs on the local simulator. The hardware workflow exports a circuit for each chosen test image, transpiles it for a physical IBM backend, submits a Sampler job, and turns measured counts into digit probabilities. It writes the real backend name and job ID into the result. The dashboard displays those results after collection.

Install the optional client with `python -m pip install -r requirements-hardware.txt`. A separate Python 3.12 environment can run the `check`, `submit`, and `collect` commands if the runtime client is incompatible with the model environment. Run `prepare` with the model environment. Configure an IBM Quantum account using the [official authentication instructions](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/initialize-account). The client accepts a saved IBM account or the `IBM_QUANTUM_TOKEN` and optional `IBM_QUANTUM_INSTANCE` environment variables. Keep credentials outside the project.

```sh
python -m qclassicalnn.hardware prepare --index 0
python -m qclassicalnn.hardware check
python -m qclassicalnn.hardware submit --transpile-only
python -m qclassicalnn.hardware submit --shots 1024
python -m qclassicalnn.hardware collect
```

Commands share `results/quantum_hardware` by default. Pass the same `--run-dir` to each command for a separate run and start the dashboard with `--hardware-dir` pointing to that directory. Add `--index` multiple times to prepare more images. Use `--backend` on submission to choose a specific physical backend. Submission consumes the selected IBM instance’s hardware allocation.

The full-data circuit exports roughly 61,500 instructions per image before device-specific transpilation. Inspect its transpiled depth first because a device may reject the workload or produce noisy measurements. For a smaller first hardware run, pass `--checkpoint results/quantum_digits/quantum.pt` to `prepare`. That checkpoint implements the original 196-instruction circuit and has its own accuracy profile.

## Improved eight-qubit classifier

The amplitude-encoded model pools the image to a 14 × 14 grid, centers and pads the 196 input values, and normalizes them into the 256 amplitudes of an eight-qubit state. It applies 28 learned unitary reflections and groups the final basis probabilities by `basis_index % 10`. As in the original model, wire 0 is the most significant bit.

The statevector simulator applies each reflection directly as `x − 2v(vᵀx)`, where `v` is a learned unit vector. This has the same effect as an inverse state-preparation gate, a phase flip, and the forward state-preparation gate in the exported circuit. Finite-shot results draw from the ideal Born distribution. Training and evaluation ran on a CPU, and the exported circuit has not been run on quantum hardware.

```sh
python -m qclassicalnn.accuracy_experiment
python -m qclassicalnn.webapp
```

The saved run used 30,000 training images and 2,000 separate validation images from the official training split. It restored epoch 10 based on validation accuracy. On the same 1,000 test images used by the original circuit, the improved model reached **86.5%** exact accuracy and **86.6%** at 1,024 shots per image, compared with **34.3%** for the original circuit. Both the architecture and training budget changed. See [metrics](results/quantum_reflections/metrics.json) and [training history](results/quantum_reflections/training_history.csv).

To export the improved circuit, pass `--checkpoint results/quantum_reflections/quantum.pt` to the export command below. To open the original circuit in the dashboard, run `python -m qclassicalnn.webapp --results-dir results/quantum_digits`.

## Original eight-qubit classifier for all ten digits

The ten-digit extension uses fixed 4 × 4 average pooling to reduce each MNIST image to a 7 × 7 grid. Seven circuit blocks encode the 49 pooled values as Y rotations, apply trainable Z and Y rotations, and entangle alternating pairs of qubits with CNOT gates. All 112 learned parameters are gate angles. The image pooling, probability aggregation, and optimizer run classically, as does the simulation itself.

The circuit measures all eight qubits in the computational basis. Read the bits in wire order with wire 0 as the most significant bit. For basis index `i` from 0 to 255, add its probability or measured count to digit `floor(10 * i / 256)`. The predicted digit has the highest total.

```sh
python -m qclassicalnn.quantum_experiment train --shots 1024
python -m qclassicalnn.quantum_experiment export \
  --checkpoint results/quantum_digits/quantum.pt \
  --index 0 --output results/quantum_digits/digit_0.qasm
```

The default run trains for five epochs on 200 images per digit and tests on 100 images per digit from the official MNIST splits. Use `--full-mnist` to train and evaluate on the complete splits, or adjust `--epochs` and the per-class counts. The command uses the same pooled image features, data, and batch order for the variational circuit and a linear classical baseline. It writes checkpoints, epoch loss and accuracy, per-class metrics, and confusion matrices to `results/quantum_digits/`.

Training uses exact simulation and classical backpropagation. The optional finite-shot pass samples the trained circuit on an ideal simulator. OpenQASM 2 export produces the measured circuit for one test image with the trained gate angles embedded. Physical execution would require importing and transpiling that circuit for the chosen device and decoding its measurement counts.

Run the circuit tests with `python -m unittest discover -s tests -v`.

### Open the web dashboard

```sh
source .venv/bin/activate
python -m qclassicalnn.webapp
```

Open [the local dashboard](http://127.0.0.1:8765). Choose a digit or cycle through its samples, then run exact or 1,024-shot inference. The dashboard displays the true and predicted labels, all ten class probabilities, the pooled input, and a downloadable OpenQASM circuit for the selected image. The benchmark section reads the saved accuracy, macro F1, and confusion matrices for the quantum and classical runs.

The dashboard loads the full-data checkpoint and metrics from `results/quantum_reflections_full/` by default. Restart it after retraining to load new results. Use `--results-dir` for a different saved run or `--port` to choose another local port.

### Compare the quantum model with a classical CNN

Open [Quantum vs. CNN](http://127.0.0.1:8765/compare) from the dashboard. Both saved models classify the same selected image live. The page shows class probabilities, test accuracy, macro F1, and confusion matrices.

The comparison uses the full-data quantum checkpoint and a two-layer PyTorch CNN. Both models used the same 55,000 training images and 5,000 validation images and were tested on all 10,000 official MNIST test images. The CNN trained for five epochs. The quantum checkpoint came from the 24-epoch run. Each checkpoint was chosen by validation accuracy. The timing compares exact quantum statevector simulation and classical CNN inference on a single CPU thread using preloaded batches of 128 images, one warm-up pass per model, and the median of seven measured passes. These are CPU measurements.

Regenerate the saved comparison and CNN checkpoint with:

```sh
python -m qclassicalnn.cnn_comparison
```

This saves the report, CNN checkpoint, and training history under `results/cnn_comparison/`. Restart the dashboard after rerunning the benchmark.

## Architecture

The hybrid model flattens each 28 × 28 image and maps the 784 pixels to four features with a linear layer and tanh. It scales the features by π/2 and encodes them with Y rotations on four qubits. Two circuit layers apply RY and RZ rotations and a ring of CNOT gates. Four Pauli-Z expectation values feed a linear classifier with two output scores. PennyLane runs the circuit on its local `default.qubit` simulator and PyTorch trains the full model by backpropagation.

The classical baseline uses two fully connected hidden layers with 128 and 64 units and ReLU activations. The hybrid model has 3,166 parameters and the baseline has 108,866. The final four RZ parameters are redundant under the current CNOT and Z-measurement sequence. They are included in the counts to match the documented model and its checkpoints.

## Reproduce the Stage I experiment

Run from the project root. The first run downloads MNIST if it is absent from `data/`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m qclassicalnn.repeated_experiments --report-dir results/stage_i
```

Both models use the first 1,000 examples per class from the official training split and the first 500 per class from the official test split. Pixel values are scaled to [0, 1]. Each model trains for three fixed epochs using batch size 16, cross-entropy loss, Adam, and seeds 7, 21, and 42. The hybrid learning rate is 0.01 and the baseline learning rate is 0.001. Per-epoch test metrics are logged for the Stage I learning curves. They do not drive model selection or early stopping.

| Output | Contents |
| --- | --- |
| [configuration.json](results/stage_i/configuration.json) | Dataset selection, training settings, timing protocol, and package versions |
| [repeated_experiments.csv](results/stage_i/repeated_experiments.csv) | Per-seed loss, accuracy, training time, and parameter count |
| [learning_curves.csv](results/stage_i/learning_curves.csv) | Per-epoch training and test metrics for both models |
| [inference_trials.csv](results/stage_i/inference_trials.csv) | Five timed inference passes per model and seed after one warm-up |
| [summary.csv](results/stage_i/summary.csv) | Mean accuracy, sample standard deviation, mean training time, and median inference time |
| [experiment_summary.png](results/stage_i/experiment_summary.png) | Loss curves and cross-seed accuracy comparison |

Without `--report-dir`, the command writes the original CSV format to `results/repeated_experiments.csv`. Inference timing in the Stage I report covers model execution and argmax on preloaded CPU tensors. Timings vary by host and exclude data loading. The paper’s single-run timing uses the separate checkpoint comparison below.

## Train and evaluate the checkpoints

```sh
python -m qclassicalnn.train
python -m qclassicalnn.classical_baseline
python -m qclassicalnn.evaluate
python -m qclassicalnn.compare_models
```

The training commands save both checkpoints under `models/`. Evaluation prints a per-class report and writes `results/confusion_matrix02.png`. The comparison loads both checkpoints and writes `results/model_comparison02.csv`.

## Interpretation

Across the three documented runs, the hybrid and classical models reach approximately 99.93% and 99.87% mean accuracy, respectively. The test task is limited to two classes and both models perform near the accuracy ceiling. Their architectures and learning rates differ, so a four-feature classical control would be needed to isolate the quantum layer’s effect. These results establish feasibility on a local simulator. Physical quantum hardware and additional datasets are future work.

## Team

Academic year 2026–2027

- Bhamare Paksha
- Singh Sakshi
- Gangurde Nidhi
- Chaudhari Sakshi

Project guide · Mrs. Deore Sonali K
