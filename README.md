# Q-ClassicalNN

Q-ClassicalNN is a final-year AI and Data Science project at Matoshri College of Engineering and Research Centre, Nashik. It classifies handwritten digits and color photos. The web lab lets you compare a classical model with a hybrid model that uses a small quantum circuit followed by a classical output layer.

**[Run the project](#run-from-github)** · **[Try the live demo](#open-the-live-preview)** · **[Learn how it works](#how-the-project-works)** · **[Read the results](#saved-results)**

## Run from GitHub

Use a desktop or laptop running Windows, macOS, or Linux with a supported Python and PyTorch build. You’ll need a terminal, a modern browser, and internet access for the initial dependency, dataset, and pretrained-weight downloads. A CPU works for the local demo. This setup was verified with the project’s Python 3.10 environment on macOS. Windows and Linux use the commands below and were not tested here.

### 1. Get the project

With Git installed, open a terminal and run:

```text
git clone https://github.com/Atharv-101/Q-ClassicalNN.git
cd Q-ClassicalNN
```

You can also open the [GitHub repository](https://github.com/Atharv-101/Q-ClassicalNN), choose **Code → Download ZIP**, extract it, and open a terminal inside the extracted folder. Run the remaining commands in the folder that contains `README.md`, `requirements.txt`, and `qclassicalnn/`. The repository includes the saved demo checkpoints under `results/`.

### 2. Create an environment and install the libraries

A virtual environment keeps the project’s Python packages together. The commands below call its Python directly, so you can use them without activating the environment.

**Windows (PowerShell)**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux (Terminal)**

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

If your Python 3.10 installation is named `python3` or `python`, use that executable for the environment creation command. A package installation error about available builds typically requires checking the installed Python version and whether the package supports your operating system and processor.

### 3. Start the local server

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\python.exe -m qclassicalnn.webapp
```

**macOS / Linux (Terminal)**

```bash
.venv/bin/python -m qclassicalnn.webapp
```

Wait for `Local dashboard: http://127.0.0.1:8765`. Keep the terminal open while you use the app. Press **Ctrl+C** in that terminal to stop it. On a fresh install, the server downloads MNIST before it starts. The **CIFAR-10 photos** page uses a bundled gallery of 120 test images and their precomputed ResNet-18 features and saved predictions. The app compares the cached predictions with the saved checkpoint hashes and runs inference again if the checkpoints change. Browsing these photos and exporting their circuits works without downloading CIFAR-10 or ResNet-18. Your first personal photo upload downloads and caches the pretrained ResNet-18 weights if needed. Downloads are cached in `data/`; the saved classifiers are loaded from the repository, so no training is needed.

## Open the live preview

The links work in a browser on the machine where you started the server.

| Page | What to try |
| --- | --- |
| [Digit Lab](http://127.0.0.1:8765/) | Pick a digit and compare the dataset label with the model prediction. Switch between exact inference and 1,024 simulated measurements. |
| [Quantum vs. CNN](http://127.0.0.1:8765/compare) | Compare predictions on the same digit and review saved accuracy, inference timings, and confusion matrices. |
| [Classify a photo](http://127.0.0.1:8765/?dataset=cifar10#upload-photo) | Keep **All ten classes** selected. Choose a JPEG, PNG, or WebP up to 8 MB and click **Classify image**. |

For a classroom demo, save this [sample truck image](docs/images/demo-truck.png) and upload it. In the captured run, the original quantum, classical, and wide quantum heads all predicted **truck**. The bars show each model’s score for every label. Photos of objects outside the selected task’s classes still receive a prediction from those classes.

![Live upload result with the truck preview, predictions from all three models, and class probability bars](docs/images/photo-upload-result.png)

### If the preview does not open

- **Connection refused:** Check that the Python server is still running. If port 8765 is in use, add `--port 8766` to the start command and use `http://127.0.0.1:8766/`.
- **Missing checkpoint:** Run from the extracted or cloned project folder and check that `results/quantum_reflections_full/quantum.pt` and its `metrics.json` are present. The comparison and photo lab also use `results/cnn_comparison/` and `results/transfer_learning/`.
- **Photo upload fails while loading ResNet-18:** Check the internet connection and that the project’s `data/` folder is writable. The server terminal shows the underlying download error. Reload the page after fixing it. If the error mentions checkpoints, check that `results/transfer_learning/` came with the download.
- **Blank digit controls:** Start the Python server and open its printed localhost address in a current browser with JavaScript enabled. Open the dashboard through that address instead of opening an HTML file directly.
- **Image could not be opened:** Try a JPEG, PNG, or WebP file smaller than 8 MB.

## How the project works

### Data and training

The project uses **MNIST**, which contains labeled 28 × 28 grayscale digit images, and **CIFAR-10**, which contains labeled 32 × 32 RGB photos. The following examples are from the CIFAR-10 test set. From left to right they show an airplane, automobile, cat, dog, and truck. The original pixels are enlarged for display.

![Five examples from the CIFAR-10 test set](docs/images/cifar10-test-photos.png)

An image is stored as numbers. A **label** is the correct answer for a training or test image. During **training**, the model predicts labels for groups of images called batches. A **loss** measures prediction error, and an optimizer uses gradients from **backpropagation** to adjust the model’s trainable weights. The validation set helps choose a checkpoint. A separate test set measures its performance on held-out images.

```mermaid
flowchart LR
    A[Labeled images] --> B[Training set]
    A --> C[Validation set]
    A --> D[Test set]
    B --> E[Learn model weights]
    E --> F[Choose and save a checkpoint]
    C --> F
    F --> G[Measure test accuracy]
    D --> G
```

### What happens after a photo upload?

Once the model is trained, making a new prediction is called **inference**. The browser center-crops and resizes the photo to 32 × 32 RGB pixels. It sends the pixel array to the local Python server. ResNet-18 converts the image into **512 features**, numbers that describe patterns in the image. The heads use the same features to predict a label.

```mermaid
flowchart LR
    A[Upload or choose a sample] --> B[32 × 32 RGB pixels]
    B --> C[ResNet-18 produces 512 features]
    C --> D[Classical head]
    C --> E[Four-qubit quantum head]
    C --> F[Wide quantum head on ten-class task]
    D --> G[Labels and class scores]
    E --> G
    F --> G
    G --> H[Dashboard preview and results]
```

**Transfer learning** means we reuse ResNet-18’s pretrained ability to find image patterns. Its weights stay frozen while we train the classifier heads. The **classical head** uses regular PyTorch layers. The **quantum head** first turns the 512 features into four angles, processes them in a simulator, then passes four measurement values to a classical output layer. The **wide quantum head** uses eight groups of four angles with the same circuit, giving the output layer 32 measurement values.

### Where is the quantum circuit?

A **qubit** is a unit of quantum information. A **gate** changes the qubit’s state. The CIFAR-10 circuit uses Hadamard gates and Y rotations to encode the input, followed by trainable Y rotations and CNOT gates to process the qubits jointly. The final **Pauli-Z expectation** for each qubit describes the balance of 0 and 1 outcomes. A classical layer converts those four values into class scores.

```mermaid
flowchart LR
    A[Four feature angles] --> B[Hadamard and Y rotations]
    B --> C[Trainable Y rotations and CNOT gates]
    C --> D[Four Pauli-Z expectation values]
    D --> E[Classical output layer]
```

The **MNIST reflection model** is a separate design. It turns digit pixels into the amplitudes of an eight-qubit state, applies trainable reflections, and adds the resulting basis probabilities into ten digit scores. The simulator computes the quantum operations on a classical CPU. The optional IBM Quantum workflow below covers physical execution.

## Technologies and files

| What we used | Role in the project |
| --- | --- |
| Python and PyTorch | Define models, train weights, evaluate predictions, and serve the API. |
| torchvision | Load MNIST and CIFAR-10 and provide pretrained ResNet-18. |
| PennyLane | Define quantum gates and measurements and connect simulated circuits to PyTorch. |
| HTML, CSS, and JavaScript | Build the dashboard, handle uploads, and show predictions. |
| Checkpoints, JSON, and CSV | Store model weights, evaluation metrics, and epoch-by-epoch training history. |

| Path | Where to start reading |
| --- | --- |
| [qclassicalnn/webapp.py](qclassicalnn/webapp.py) | Dashboard routes, comparison API, and upload request handling |
| [qclassicalnn/web/transfer.js](qclassicalnn/web/transfer.js) | Browser crop and resize, upload, and rendering the result |
| [qclassicalnn/transfer_web.py](qclassicalnn/transfer_web.py) | Loads the saved CIFAR-10 heads and runs predictions |
| [qclassicalnn/transfer_experiment.py](qclassicalnn/transfer_experiment.py) | ResNet-18 features, four-qubit circuit, classical control, and training |
| [qclassicalnn/wide_transfer.py](qclassicalnn/wide_transfer.py) | Wide head with eight feature groups |
| [qclassicalnn/quantum_reflections.py](qclassicalnn/quantum_reflections.py) | Eight-qubit MNIST reflection classifier |
| [qclassicalnn/cnn_comparison.py](qclassicalnn/cnn_comparison.py) | Classical CNN and the MNIST accuracy and timing benchmark |
| [results/](results/) | Saved checkpoints and measurements |
| [tests/](tests/) | Automated tests for the models and readout |

## Saved results

| Experiment | Hybrid result | Classical result |
| --- | --- | --- |
| MNIST accuracy, 10,000 test images | 88.96% reflection simulator | 98.26% CNN |
| MNIST median inference time, one CPU thread | 49.1 ms per test set | 336.3 ms per test set |
| CIFAR-10 ten-class accuracy, 2,000 test images | 36.10% original head, 77.25% wide head | 63.05% classical control |

The MNIST timing covers forward inference and label selection on preloaded batches. It reflects these two implementations and the benchmark machine. The CIFAR-10 wide head used more trainable parameters and a different training schedule. [MNIST metrics](results/cnn_comparison/metrics.json) · [CIFAR-10 metrics](results/transfer_learning/metrics.json) · [Wide head metrics](results/transfer_learning/wide_metrics.json)

![MNIST dashboard screenshot comparing quantum reflection and CNN test accuracy, macro F1, and CPU timings](docs/images/mnist-dashboard.png)

## Optional training and experiments

Activate the environment for the shorter commands in this section. On macOS or Linux use `source .venv/bin/activate`. On PowerShell you can use `.\.venv\Scripts\Activate.ps1` or substitute `.\.venv\Scripts\python.exe` for `python` if activation is disabled. The training commands write model files and reports to their default results folders unless an output directory is supplied.

```bash
# Reproduce the full MNIST reflection model and benchmark it against the CNN.
python -m qclassicalnn.accuracy_experiment --full-mnist
python -m qclassicalnn.cnn_comparison

# Train the original classical and quantum transfer heads, then the wide head.
python -m qclassicalnn.transfer_experiment train
python -m qclassicalnn.wide_transfer

# Run the automated checks.
python -m unittest discover -s tests -v
```

The CIFAR-10 transfer run defaults to 250 training, 100 validation, and 200 test images per class. The encoder uses 96 × 96 ResNet inputs internally. Use `--full` for the official splits outside validation, or `--task cats-dogs`, `--task planes-cars`, or `--task all-classes` for an individual task. The architecture follows the approach of Mari et al. and extends it to the ten-class and wide-head experiments. [Base paper](https://doi.org/10.22331/q-2020-10-09-340)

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

## Original Stage I architecture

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

## Train and evaluate the original binary checkpoints

```sh
python -m qclassicalnn.train
python -m qclassicalnn.classical_baseline
python -m qclassicalnn.evaluate
python -m qclassicalnn.compare_models
```

The training commands save both checkpoints under `models/`. Evaluation prints a per-class report and writes `results/confusion_matrix02.png`. The comparison loads both checkpoints and writes `results/model_comparison02.csv`.

## Team

Academic year 2026–2027

- Bhamare Paksha
- Singh Sakshi
- Gangurde Nidhi
- Chaudhari Sakshi

Project guide · Mrs. Deore Sonali K
