const get = (id) => document.getElementById(id);
const names = { quantum: "Quantum reflection", cnn: "Classical CNN" };
const modes = Object.keys(names);
const digits = Array.from({ length: 10 }, (_, digit) => digit);
const state = { variant: 0, variants: 1, request: 0 };
const percent = (value) => value.toFixed(2) + "%";

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function fetchData(url) {
  const response = await fetch(url);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The comparison could not be loaded.");
  return data;
}

function showError(id, message = "") {
  get(id).textContent = message;
  get(id).hidden = !message;
}

function renderStats(container, items) {
  container.replaceChildren(...items.map(([label, value]) => {
    const item = element("div");
    item.append(element("dt", label), element("dd", value));
    return item;
  }));
}

function renderMatrix(name, values) {
  const table = element("table", undefined, "matrix-table");
  table.setAttribute("aria-label", names[name] + " confusion matrix");
  const heading = table.createTHead().insertRow();
  heading.append(element("td"));
  for (const digit of digits) {
    const header = element("th", digit);
    header.scope = "col";
    heading.append(header);
  }
  const body = table.createTBody();
  for (const [digit, counts] of values.entries()) {
    const row = body.insertRow();
    const header = element("th", digit);
    header.scope = "row";
    row.append(header);
    const total = counts.reduce((sum, count) => sum + count, 0);
    for (const count of counts) {
      const cell = row.insertCell();
      const share = total ? count / total : 0;
      cell.textContent = count;
      cell.title = percent(share * 100) + " of true digit " + digit;
      cell.style.background = "rgb(var(--model-rgb) / " + (0.055 + 0.91 * share) + ")";
      if (share >= 0.65) cell.style.color = "#fff";
    }
  }
  get(name + "-matrix").replaceChildren(table);
}

function drawImage(pixels) {
  const context = get("sample-image").getContext("2d");
  const image = context.createImageData(28, 28);
  pixels.forEach((pixel, index) => {
    const intensity = Math.round(255 * pixel);
    image.data.set([intensity, intensity, intensity, 255], index * 4);
  });
  context.putImageData(image, 0, 0);
}

function renderDistribution(predictions) {
  const rows = digits.map((digit) => {
    const row = element("div", undefined, "pair-row");
    row.append(element("span", digit));
    for (const name of modes) {
      const probability = percent(predictions[name].probabilities[digit] * 100);
      const track = element("div", undefined, "track " + name);
      track.setAttribute("aria-hidden", "true");
      const bar = element("i");
      bar.style.width = probability;
      track.append(bar);
      const amount = element("span", probability, "amount");
      amount.setAttribute("aria-label", names[name] + ": digit " + digit + ", " + probability);
      row.append(track, amount);
    }
    return row;
  });
  get("distribution").replaceChildren(...rows);
}

async function showSample() {
  const request = ++state.request;
  showError("sample-error");
  get("advance").disabled = true;
  get("live-title").setAttribute("aria-busy", "true");
  try {
    const params = new URLSearchParams({ digit: get("digit").value, variant: state.variant });
    const sample = await fetchData("/api/compare/sample?" + params);
    if (request !== state.request) return;
    state.variants = sample.variants;
    get("sample-label").textContent = sample.label;
    get("sample-index").textContent = sample.index;
    get("sample-image").setAttribute("aria-label", "Handwritten digit " + sample.label + ", MNIST index " + sample.index);
    drawImage(sample.pixels);
    for (const name of modes) {
      const digit = sample.predictions[name].digit;
      get(name + "-guess").textContent = digit;
      get(name + "-status").textContent = digit === sample.label ? "Correct" : "Incorrect";
    }
    renderDistribution(sample.predictions);
  } catch (error) {
    if (request === state.request) {
      get("sample-label").textContent = "—";
      get("sample-index").textContent = "—";
      get("sample-image").getContext("2d").clearRect(0, 0, 28, 28);
      get("distribution").replaceChildren();
      for (const name of modes) {
        get(name + "-guess").textContent = "—";
        get(name + "-status").textContent = "";
      }
      showError("sample-error", error.message);
    }
  } finally {
    if (request === state.request) {
      get("advance").disabled = false;
      get("live-title").removeAttribute("aria-busy");
    }
  }
}

async function loadComparison() {
  try {
    const { models, configuration: config } = await fetchData("/api/compare");
    for (const name of modes) {
      const result = models[name];
      renderStats(get(name + "-metrics"), [
        ["Test accuracy", percent(result.accuracy_pct)],
        ["Macro F1", result.macro_f1.toFixed(3)],
        ["Median inference", (result.median_inference_seconds * 1000).toFixed(1) + " ms"],
      ]);
      renderMatrix(name, result.confusion_matrix);
    }
    const accuracyGap = models.cnn.accuracy_pct - models.quantum.accuracy_pct;
    get("verdict").textContent = accuracyGap === 0 ? "Same test accuracy"
      : (accuracyGap > 0 ? "CNN" : "Quantum simulator") + " is more accurate";
    const ratio = models.cnn.median_inference_seconds / models.quantum.median_inference_seconds;
    const performance = ratio >= 1
      ? "The quantum simulator ran " + ratio.toFixed(1) + "× as fast as the CNN."
      : "The CNN ran " + (1 / ratio).toFixed(1) + "× as fast as the quantum simulator.";
    const gap = accuracyGap === 0 ? "" : Math.abs(accuracyGap).toFixed(2) + " percentage points. ";
    get("verdict-detail").textContent = gap + performance;
    get("protocol-split").textContent = [
      [config.train_examples, "training images"], [config.validation_examples, "validation images"],
      [config.test_examples, "test images"],
    ].map(([value, label]) => value.toLocaleString() + " " + label).join(" · ");
    renderStats(get("protocol-details"), [
      ["Quantum training", config.quantum_epochs + " epochs · selected " + config.quantum_selected_epoch],
      ["CNN training", config.cnn_epochs + " epochs · selected " + config.cnn_selected_epoch],
      ["Timing", config.timed_passes + " passes · batch " + config.batch_size + " · " + config.cpu_threads + " CPU thread"],
    ]);
    get("comparison-content").hidden = false;
    await showSample();
  } catch (error) {
    get("verdict").textContent = "Comparison unavailable";
    showError("load-error", error.message);
  }
}

for (const digit of digits) get("digit").append(element("option", digit));
get("digit").value = "7";
get("digit").addEventListener("change", () => {
  state.variant = 0;
  showSample();
});
get("advance").addEventListener("click", () => {
  state.variant = (state.variant + 1) % state.variants;
  showSample();
});
loadComparison();
