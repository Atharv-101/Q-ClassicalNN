const byId = (id) => document.getElementById(id);
const state = { digit: 7, variant: 0, label: null, request: 0 };
const gallerySize = 12;
const names = {
  quantum: "Quantum · exact",
  quantum_sampled: "Quantum · finite shots",
  quantum_previous: "Previous quantum checkpoint",
  quantum_original: "Original quantum circuit",
  pooled_linear: "Classical · pooled linear",
};
const digits = Array.from({ length: 10 }, (_, digit) => digit);

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("The dashboard could not load this request. Try again.");
  return response.json();
}

function query() {
  return new URLSearchParams({
    digit: state.digit, variant: state.variant, mode: byId("mode").value,
  });
}

function showError(message = "") {
  const error = byId("error");
  error.textContent = message;
  error.hidden = !message;
}

function drawPixels(canvas, pixels, floor, tint) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const image = ctx.createImageData(canvas.width, canvas.height);
  pixels.forEach((pixel, index) => {
    for (let channel = 0; channel < 3; channel++) {
      image.data[4 * index + channel] = floor[channel] + pixel * (tint[channel] - floor[channel]);
    }
    image.data[4 * index + 3] = pixel === 0 ? 0 : 255;
  });
  ctx.putImageData(image, 0, 0);
}

const selectors = digits.map((digit) => {
  const button = node("button", digit);
  button.type = "button";
  button.setAttribute("aria-label", `Select digit ${digit}`);
  button.addEventListener("click", () => {
    state.digit = digit;
    state.variant = 0;
    showSample();
  });
  byId("digits").append(button);
  return button;
});

const bars = digits.map((digit) => {
  const row = node("div", undefined, "bar-row");
  const track = node("div", undefined, "track");
  const fill = node("i");
  track.append(fill);
  const value = node("span", "—");
  row.append(node("span", digit), track, value);
  byId("probabilities").append(row);
  return { row, fill, value };
});

function clearPrediction(message) {
  byId("prediction").textContent = "—";
  byId("confidence").textContent = message;
  byId("status").textContent = "";
  bars.forEach(({ row, fill, value }) => {
    row.classList.remove("best");
    fill.style.width = "0%";
    value.textContent = "—";
  });
}

async function showSample(run = false) {
  const request = ++state.request;
  state.label = null;
  showError();
  clearPrediction("Awaiting simulation");
  byId("label").textContent = "—";
  byId("index").textContent = "—";
  byId("image").getContext("2d").clearRect(0, 0, 28, 28);
  byId("pooled").getContext("2d").clearRect(0, 0, 7, 7);
  byId("download").removeAttribute("href");
  byId("run").disabled = true;
  selectors.forEach((button, digit) => button.setAttribute("aria-pressed", digit === state.digit));
  const params = query();
  try {
    const sample = await getJSON(`/api/sample?${params}`);
    if (request !== state.request) return;
    state.label = sample.label;
    byId("label").textContent = sample.label;
    byId("index").textContent = sample.index;
    byId("image").setAttribute("aria-label", `Handwritten digit ${sample.label}, MNIST index ${sample.index}`);
    drawPixels(byId("image"), sample.pixels, [23, 17, 36], [243, 229, 255]);
    byId("pooled").width = byId("pooled").height = Math.sqrt(sample.pooled.length);
    drawPixels(byId("pooled"), sample.pooled, [34, 26, 52], [227, 208, 255]);
    byId("download").href = `/api/circuit?${params}`;
    byId("run").disabled = false;
    if (run) await runCircuit();
  } catch (error) {
    if (request === state.request) showError(error.message);
  }
}

async function runCircuit() {
  const request = ++state.request;
  byId("run").disabled = true;
  showError();
  clearPrediction("Running simulator…");
  try {
    const result = await getJSON(`/api/predict?${query()}`);
    if (request !== state.request) return;
    const digit = result.prediction;
    byId("prediction").textContent = digit;
    byId("confidence").textContent = `${(100 * result.probabilities[digit]).toFixed(1)}% class probability`;
    byId("status").textContent = digit === state.label
      ? "Matches the true label" : `True label is ${state.label}`;
    bars.forEach(({ row, fill, value }, index) => {
      const amount = (100 * result.probabilities[index]).toFixed(1);
      row.classList.toggle("best", digit === index);
      fill.style.width = `${amount}%`;
      value.textContent = `${amount}%`;
    });
  } catch (error) {
    if (request === state.request) {
      clearPrediction("Simulation unavailable");
      showError(error.message);
    }
  } finally {
    if (request === state.request) byId("run").disabled = false;
  }
}

byId("run").addEventListener("click", runCircuit);
byId("next").addEventListener("click", () => {
  state.variant = (state.variant + 1) % gallerySize;
  showSample();
});
byId("mode").addEventListener("change", () => {
  byId("mode-tag").textContent = byId("mode").value === "exact" ? "STATEVECTOR" : "1,024 SHOTS";
  if (state.label !== null) {
    ++state.request;
    clearPrediction("Ready to simulate");
    byId("run").disabled = false;
  }
});

function renderMatrix(matrix) {
  const table = node("table", undefined, "matrix-table");
  table.setAttribute("aria-label", "Confusion matrix");
  const header = table.createTHead().insertRow();
  header.append(node("td"));
  digits.forEach((digit) => {
    const th = node("th", digit);
    th.scope = "col";
    header.append(th);
  });
  const body = table.createTBody();
  const maximum = Math.max(1, ...matrix.flat());
  matrix.forEach((values, digit) => {
    const row = body.insertRow();
    const th = node("th", digit);
    th.scope = "row";
    row.append(th);
    values.forEach((value) => {
      const cell = row.insertCell();
      cell.textContent = value;
      const ratio = value / maximum;
      cell.style.background = `rgb(97 61 192 / ${0.06 + 0.89 * ratio})`;
      if (ratio >= 0.65) cell.style.color = "white";
    });
  });
  byId("matrix").replaceChildren(table);
}

async function showBenchmark() {
  try {
    const { configuration, models } = await getJSON("/api/benchmark");
    if (configuration.architecture !== "reflections") {
      const legacy = {
        "circuit-size": "112",
        "circuit-size-label": "Gate angles",
        "pool-description": "Average 4 × 4 tiles to get 49 input values.",
        "encoding-title": "Encode rotations",
        "encoding-formula": "RY(πx)",
        "encoding-description": "Load pixel values as Y rotations across seven circuit blocks.",
        "circuit-title": "Entangle qubits",
        "circuit-formula": "RZ · RY · CNOT",
        "circuit-description": "Apply trainable rotations and alternate the pairs connected by CNOT gates.",
      };
      Object.entries(legacy).forEach(([id, value]) => { byId(id).textContent = value; });
    }
    const testCount = configuration.test_examples.toLocaleString();
    byId("benchmark-meta").textContent = configuration.architecture === "reflections"
      ? `${testCount} shared test images · Improved circuit trained on ${configuration.train_examples.toLocaleString()} images`
      : `${testCount} test images · ${configuration.epochs} training epochs · seed ${configuration.seed}`;
    for (const [name, label] of Object.entries(names)) {
      if (!models[name]) continue;
      const result = models[name];
      const row = node("div", undefined, "score-row");
      const title = node("div", label);
      title.append(node("br"), node("small", `Macro F1 ${result.macro_f1.toFixed(3)}`));
      const track = node("div", undefined, "track");
      const fill = node("i");
      fill.style.width = `${result.accuracy_pct}%`;
      track.append(fill);
      row.append(title, node("strong", `${result.accuracy_pct.toFixed(1)}%`), track);
      byId("scores").append(row);

      const option = node("option", label);
      option.value = name;
      byId("matrix-mode").append(option);
    }
    function updateMatrix() {
      renderMatrix(models[byId("matrix-mode").value].confusion_matrix);
    }
    byId("matrix-mode").addEventListener("change", updateMatrix);
    updateMatrix();
  } catch {
    byId("benchmark-meta").textContent = "Saved benchmark is unavailable.";
    byId("matrix-mode").disabled = true;
  }
}

byId("startup-status").hidden = true;
showSample(true);
showBenchmark();


async function showHardware() {
  try {
    const run = await getJSON("/api/hardware");
    if (run?.execution !== "ibm_quantum_hardware") return;
    byId("hardware-meta").textContent =
      `${run.backend} · ${run.shots_per_image.toLocaleString()} shots per image · Job ${run.job_id}`;
    const rows = run.samples.map((sample) => node("p",
      `MNIST ${sample.index} · True digit ${sample.true_digit} · QPU ${sample.prediction} · Ideal simulator ${sample.ideal_prediction}`));
    byId("hardware-samples").replaceChildren(...rows);
    byId("hardware").hidden = false;
  } catch {
    // The simulator and its benchmarks are available independently of hardware results.
  }
}

showHardware();
