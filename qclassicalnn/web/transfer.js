const get = (id) => document.getElementById(id);
const titles = { "cats-dogs": "Cats vs. dogs", "planes-cars": "Planes vs. cars", "all-classes": "All ten classes" };
const models = {
  quantum: { title: "Original quantum classifier", color: "quantum" },
  classical: { title: "Classical control", color: "cnn" },
  wide: { title: "Wide quantum classifier", color: "wide" },
};
const tasks = {};
let variant = 0;
let variants = 1;
let requestId = 0;
let uploadId = 0;
let uploadedPixels = null;
let selectedPixels = null;
let uploadedName = "";
const percentage = (value) => value.toFixed(2) + "%";

function element(tag, text, css) {
  const node = document.createElement(tag);
  if (css) node.className = css;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function fetchJSON(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

function showError(id, message = "") {
  get(id).textContent = message;
  get(id).hidden = !message;
}

function renderStats(name, result) {
  const metrics = [
    ["Test accuracy", percentage(result.accuracy_pct)],
    ["Macro F1", result.macro_f1.toFixed(3)],
    ["Selected epoch", result.selected_epoch],
  ];
  get(name + "-metrics").replaceChildren(...metrics.map(([label, value]) => {
    const item = element("div");
    item.append(element("dt", label), element("dd", value));
    return item;
  }));
}

function confusionMatrix(name, classes, matrix) {
  const card = element("article", undefined, "benchmark-card " + models[name].color);
  const table = element("table", undefined, "matrix-table");
  table.setAttribute("aria-label", models[name].title + " confusion matrix");
  const heading = table.createTHead().insertRow();
  heading.append(element("td"));
  function addHeader(row, label, scope) {
    const header = element("th");
    header.scope = scope;
    const abbr = element("abbr", label.slice(0, classes.length > 2 ? 3 : 5));
    abbr.title = label;
    header.append(abbr);
    row.append(header);
  }
  classes.forEach((label) => addHeader(heading, label, "col"));
  const body = table.createTBody();
  matrix.forEach((counts, index) => {
    const row = body.insertRow();
    addHeader(row, classes[index], "row");
    const total = counts.reduce((sum, count) => sum + count, 0);
    counts.forEach((count, col) => {
      const cell = row.insertCell();
      const share = total ? count / total : 0;
      cell.textContent = count;
      cell.title = classes[index] + " predicted as " + classes[col] + " · " + percentage(100 * share);
      cell.style.background = "rgb(var(--model-rgb) / " + (0.055 + 0.91 * share) + ")";
      if (share >= 0.65) cell.style.color = "white";
    });
  });
  card.append(element("h3", models[name].title), table);
  return card;
}

function drawImage(pixels) {
  const ctx = get("image").getContext("2d");
  const image = ctx.createImageData(32, 32);
  for (let i = 0; i < 32 * 32; i++) {
    image.data.set([pixels[3*i], pixels[3*i+1], pixels[3*i+2], 255], 4*i);
  }
  ctx.putImageData(image, 0, 0);
}

function renderProbabilities(classes, predictions) {
  const names = Object.keys(predictions);
  const rows = classes.map((label, index) => {
    const row = element("div", undefined, "pair-row transfer-row" + (names.length > 2 ? " three" : ""));
    row.append(element("span", label));
    for (const name of names) {
      const probability = percentage(predictions[name].probabilities[index] * 100);
      const track = element("div", undefined, "track " + models[name].color);
      track.setAttribute("aria-hidden", "true");
      const bar = element("i");
      bar.style.width = probability;
      track.append(bar);
      const amount = element("span", probability, "amount");
      amount.setAttribute("aria-label", models[name].title + " probability for " + label + ": " + probability);
      row.append(track, amount);
    }
    return row;
  });
  get("distribution").replaceChildren(...rows);
}

function query() {
  return new URLSearchParams({ task: get("task").value, label: get("label").value, variant });
}

function imageOptions() {
  return { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: uploadedPixels };
}

async function showSample() {
  const id = ++requestId;
  const task = get("task").value;
  const names = Object.keys(tasks[task].models);
  get("next").disabled = true;
  get("export-circuit").disabled = true;
  showError("sample-error");
  get("true-class").textContent = "—";
  get("image-source").textContent = uploadedPixels ? "PHOTO" : "TEST INDEX";
  get("image-index").textContent = "—";
  get("image").getContext("2d").clearRect(0, 0, 32, 32);
  get("distribution").replaceChildren();
  for (const name of names) get(name + "-prediction").textContent = "Running…";
  try {
    const sample = uploadedPixels
      ? await fetchJSON("/api/transfer/upload?" + query(), imageOptions())
      : await fetchJSON("/api/transfer/sample?" + query());
    if (id !== requestId) return;
    variants = sample.variants ?? variants;
    drawImage(sample.pixels);
    get("image").setAttribute("aria-label", sample.label === null
      ? "Uploaded photograph" : "CIFAR-10 " + sample.label + ", test index " + sample.index);
    get("true-class").textContent = sample.label ?? "Unknown";
    get("image-index").textContent = sample.index ?? uploadedName;
    for (const name of names) get(name + "-prediction").textContent = sample.predictions[name].label;
    renderProbabilities(tasks[task].classes, sample.predictions);
    get("export-circuit").disabled = false;
  } catch (error) {
    if (id === requestId) {
      for (const name of names) get(name + "-prediction").textContent = "—";
      showError("sample-error", error.message);
    }
  } finally {
    if (id === requestId) get("next").disabled = false;
  }
}

function selectTask() {
  const task = tasks[get("task").value];
  get("label").replaceChildren(...task.classes.map((label) => element("option", label)));
  get("task-detail").textContent = task.train_examples.toLocaleString() + " train · "
    + task.validation_examples.toLocaleString() + " validation · "
    + task.test_examples.toLocaleString() + " test images";
  const names = Object.keys(task.models);
  for (const name of names) renderStats(name, task.models[name]);
  const hasWide = "wide" in task.models;
  for (const id of ["wide-card", "wide-guess", "wide-legend", "wide-note"]) get(id).hidden = !hasWide;
  for (const id of ["transfer-benchmark", "transfer-predictions", "transfer-matrices"]) {
    get(id).classList.toggle("three", hasWide);
  }
  get("wide-note").textContent = hasWide
    ? "The wide model runs " + task.wide.branches + " groups of features through the same four-qubit circuit. "
      + "It combines their measurements into a wider output layer. These results use the same test split as the original quantum classifier."
    : "";
  get("transfer-matrices").replaceChildren(...names.map((name) =>
    confusionMatrix(name, task.classes, task.models[name].confusion_matrix)));
  variant = 0;
  showSample();
}

async function rgbPixels(file) {
  if (file.size > 8 * 1024 * 1024) {
    throw new Error("Choose an image up to 8 MB.");
  }
  let bitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    throw new Error("This image could not be opened. Try a JPEG, PNG, or WebP file.");
  }
  try {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 32;
    const side = Math.min(bitmap.width, bitmap.height);
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, 32, 32);
    ctx.drawImage(bitmap, (bitmap.width - side) / 2, (bitmap.height - side) / 2,
                  side, side, 0, 0, 32, 32);
    const rgba = ctx.getImageData(0, 0, 32, 32).data;
    const pixels = new Uint8Array(3072);
    for (let i = 0; i < 1024; i++) pixels.set(rgba.subarray(4*i, 4*i+3), 3*i);
    return pixels;
  } finally {
    bitmap.close();
  }
}

get("task").disabled = true;
get("task").addEventListener("change", selectTask);
get("label").addEventListener("change", () => {
  uploadedPixels = null;
  variant = 0;
  showSample();
});
get("next").addEventListener("click", () => {
  variant = uploadedPixels ? 0 : (variant + 1) % variants;
  uploadedPixels = null;
  showSample();
});
get("upload").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  const id = ++uploadId;
  selectedPixels = null;
  get("classify").disabled = true;
  get("upload-status").textContent = "";
  showError("upload-error");
  if (!file) return;
  try {
    const pixels = await rgbPixels(file);
    if (id !== uploadId) return;
    selectedPixels = pixels;
    get("classify").disabled = false;
    get("upload-status").textContent = "Ready to classify " + file.name;
  } catch (error) {
    if (id === uploadId) showError("upload-error", error.message);
  }
});
get("classify").addEventListener("click", () => {
  if (!selectedPixels) return;
  uploadedPixels = selectedPixels;
  uploadedName = get("upload").files[0].name;
  showSample();
});
get("export-circuit").addEventListener("click", async () => {
  const task = get("task").value;
  const button = get("export-circuit");
  const currentRequest = requestId;
  button.disabled = true;
  try {
    const response = await fetch("/api/transfer/circuit?" + query(), uploadedPixels ? imageOptions() : undefined);
    if (!response.ok) throw new Error((await response.json()).error);
    const url = URL.createObjectURL(await response.blob());
    const link = element("a");
    link.href = url;
    link.download = task + "-circuits.zip";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (error) {
    if (currentRequest === requestId) showError("sample-error", error.message);
  } finally {
    if (currentRequest === requestId) button.disabled = false;
  }
});
fetchJSON("/api/transfer").then((report) => {
  Object.assign(tasks, report.tasks);
  for (const [key, title] of Object.entries(titles)) {
    if (!tasks[key]) continue;
    const option = element("option", title);
    option.value = key;
    get("task").append(option);
  }
  get("task").disabled = false;
  if (location.hash === "#upload-photo" && tasks["all-classes"]) {
    get("task").value = "all-classes";
  }
  get("content").hidden = false;
  if (location.hash === "#upload-photo") get("upload-photo").scrollIntoView();
  selectTask();
}).catch((error) => showError("load-error", error.message))
  .finally(() => { get("load-status").hidden = true; });
