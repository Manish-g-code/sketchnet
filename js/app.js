import { createNetwork, HIDDEN_SIZE, INPUT_SIZE, NUM_CLASSES } from "./network.js";
import { toMnistInput } from "./preprocess.js";

const PAD_SIZE = 280;
const STROKE = 22;

const DEFAULT_SEEN_NOTE =
  "Your drawing is fitted into a 20×20 box and centred on a 28×28 grid, the same way MNIST digits are made. The network gets these 784 grey values.";
const DEFAULT_TEACH_NOTE =
  "The hidden layer stays fixed. Your correction only adjusts the last layer, so the network shifts its decision a little. Reset brings back the original weights.";

const els = {
  pad: document.getElementById("pad"),
  clearBtn: document.getElementById("clearBtn"),
  resetBtn: document.getElementById("resetBtn"),
  teachDigits: document.getElementById("teachDigits"),
  teachNote: document.getElementById("teachNote"),
  answerDigit: document.getElementById("answerDigit"),
  answerConf: document.getElementById("answerConf"),
  answerNote: document.getElementById("answerNote"),
  bars: document.getElementById("bars"),
  preview: document.getElementById("preview"),
  seenNote: document.getElementById("seenNote"),
  filters: document.getElementById("filtersCanvas"),
  testSummary: document.getElementById("testSummary"),
  testStrip: document.getElementById("testStrip"),
  statsGrid: document.getElementById("statsGrid"),
  trainingMixups: document.getElementById("trainingMixups"),
};

let network = null;
let evalNetwork = null; // untouched copy of the model, used for the test strip
let baseWeights = null;
let meta = null;
let currentInput = null;
let corrections = 0;
let barRows = [];

const padCtx = els.pad.getContext("2d");
const previewCtx = els.preview.getContext("2d");

/* ---------- Drawing pad ---------- */

function clearPad() {
  padCtx.fillStyle = "#000000";
  padCtx.fillRect(0, 0, PAD_SIZE, PAD_SIZE);
}

function padPoint(ev) {
  const rect = els.pad.getBoundingClientRect();
  return {
    x: (ev.clientX - rect.left) * (PAD_SIZE / rect.width),
    y: (ev.clientY - rect.top) * (PAD_SIZE / rect.height),
  };
}

let drawing = false;
let lastPoint = null;
let rafPending = false;

function schedulePredict() {
  if (rafPending) return;
  rafPending = true;
  requestAnimationFrame(() => {
    rafPending = false;
    predictFromPad();
  });
}

function setupPad() {
  padCtx.fillStyle = "#000000";
  padCtx.fillRect(0, 0, PAD_SIZE, PAD_SIZE);
  padCtx.lineCap = "round";
  padCtx.lineJoin = "round";

  els.pad.addEventListener("pointerdown", (ev) => {
    ev.preventDefault();
    drawing = true;
    els.pad.setPointerCapture(ev.pointerId);
    lastPoint = padPoint(ev);

    padCtx.fillStyle = "#ffffff";
    padCtx.beginPath();
    padCtx.arc(lastPoint.x, lastPoint.y, STROKE / 2, 0, Math.PI * 2);
    padCtx.fill();

    els.seenNote.textContent = DEFAULT_SEEN_NOTE;
    els.teachNote.textContent = DEFAULT_TEACH_NOTE;
    schedulePredict();
  });

  els.pad.addEventListener("pointermove", (ev) => {
    if (!drawing) return;
    const p = padPoint(ev);
    padCtx.strokeStyle = "#ffffff";
    padCtx.lineWidth = STROKE;
    padCtx.beginPath();
    padCtx.moveTo(lastPoint.x, lastPoint.y);
    padCtx.lineTo(p.x, p.y);
    padCtx.stroke();
    lastPoint = p;
    schedulePredict();
  });

  const endStroke = () => {
    drawing = false;
    lastPoint = null;
  };
  els.pad.addEventListener("pointerup", endStroke);
  els.pad.addEventListener("pointercancel", endStroke);
}

function predictFromPad() {
  if (!network) return;

  const data = padCtx.getImageData(0, 0, PAD_SIZE, PAD_SIZE).data;
  const pixels = new Float32Array(PAD_SIZE * PAD_SIZE);
  for (let i = 0; i < pixels.length; i++) pixels[i] = data[i * 4];

  const input = toMnistInput(pixels, PAD_SIZE, PAD_SIZE);
  currentInput = input;
  drawPreview(input);
  showAnswer(input ? network.forward(input).probs : null);
}

/* ---------- Preview of the 28x28 input ---------- */

function drawPreview(input) {
  const image = previewCtx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = input ? Math.round(Math.max(0, Math.min(1, input[i])) * 255) : 0;
    image.data[i * 4] = v;
    image.data[i * 4 + 1] = v;
    image.data[i * 4 + 2] = v;
    image.data[i * 4 + 3] = 255;
  }
  previewCtx.putImageData(image, 0, 0);
}

/* ---------- Answer and probability bars ---------- */

function buildBars() {
  els.bars.innerHTML = "";
  barRows = [];
  for (let d = 0; d < NUM_CLASSES; d++) {
    const row = document.createElement("div");
    row.className = "bar-row";

    const digit = document.createElement("span");
    digit.className = "bar-digit";
    digit.textContent = String(d);

    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    track.appendChild(fill);

    const pct = document.createElement("span");
    pct.className = "bar-pct";
    pct.textContent = "0.0%";

    row.append(digit, track, pct);
    els.bars.appendChild(row);
    barRows.push({ row, fill, pct });
  }
}

function updateBars(probs) {
  let best = -1;
  if (probs) {
    best = 0;
    for (let c = 1; c < NUM_CLASSES; c++) {
      if (probs[c] > probs[best]) best = c;
    }
  }

  barRows.forEach((bar, d) => {
    const p = probs ? probs[d] : 0;
    bar.fill.style.width = `${(p * 100).toFixed(1)}%`;
    bar.pct.textContent = `${(p * 100).toFixed(1)}%`;
    bar.row.classList.toggle("best", d === best);
  });
  return best;
}

function showAnswer(probs) {
  const best = updateBars(probs);
  if (!probs || best < 0) {
    els.answerDigit.textContent = "–";
    els.answerConf.textContent = "";
    els.answerNote.textContent = "";
    return;
  }

  els.answerDigit.textContent = String(best);
  els.answerConf.textContent = `${(probs[best] * 100).toFixed(1)}% sure`;
  els.answerNote.textContent =
    probs[best] < 0.6
      ? "It is not very sure about this one. Draw the digit bigger and in the middle of the pad."
      : "";
}

/* ---------- Teaching the network ---------- */

function buildTeachButtons() {
  els.teachDigits.innerHTML = "";
  for (let d = 0; d < NUM_CLASSES; d++) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = String(d);
    btn.addEventListener("click", () => teach(d));
    els.teachDigits.appendChild(btn);
  }
}

function teach(label) {
  if (!network) return;
  if (!currentInput) {
    els.teachNote.textContent = "Draw a digit on the pad first, or pick one from the test digits, then tap the correct answer.";
    return;
  }

  network.learn(currentInput, label, { steps: 30, lr: 0.05 });
  corrections++;

  const probs = network.forward(currentInput).probs;
  let best = 0;
  for (let c = 1; c < NUM_CLASSES; c++) {
    if (probs[c] > probs[best]) best = c;
  }

  if (best === label) {
    els.teachNote.textContent = `Thanks. It learned from this example and now says ${best}. Corrections so far: ${corrections}.`;
  } else {
    els.teachNote.textContent = `Thanks. It changed its weights, but it still says ${best}. One example is not always enough. Corrections so far: ${corrections}.`;
  }
  showAnswer(probs);
}

function resetLearning() {
  if (!network) return;
  network.reset();
  corrections = 0;
  els.teachNote.textContent = "Network reset to the original trained weights. " + DEFAULT_TEACH_NOTE;
  if (currentInput) showAnswer(network.forward(currentInput).probs);
}

/* ---------- Hidden neuron filters ---------- */

function renderFilters() {
  const cols = 16;
  const rows = Math.ceil(HIDDEN_SIZE / cols);
  const cell = 42;
  const gap = 10;
  const width = cols * cell + (cols - 1) * gap;
  const height = rows * cell + (rows - 1) * gap;

  const canvas = els.filters;
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "#ece7db";
  ctx.fillRect(0, 0, width, height);

  for (let h = 0; h < HIDDEN_SIZE; h++) {
    const ox = (h % cols) * (cell + gap);
    const oy = Math.floor(h / cols) * (cell + gap);

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(ox, oy, cell, cell);

    // The 784 weights of this neuron, reshaped as a 28x28 image.
    const weights = new Float32Array(INPUT_SIZE);
    let max = 0;
    for (let i = 0; i < INPUT_SIZE; i++) {
      const w = baseWeights[i * HIDDEN_SIZE + h];
      weights[i] = w;
      if (w > max) max = w;
    }
    if (max <= 0) continue;

    // Draw each 28x28 pixel as a small block, nearest neighbour.
    const image = ctx.createImageData(cell, cell);
    for (let y = 0; y < cell; y++) {
      const srcRow = Math.floor((y * 28) / cell);
      for (let x = 0; x < cell; x++) {
        const srcCol = Math.floor((x * 28) / cell);
        let t = (weights[srcRow * 28 + srcCol] / max - 0.3) / 0.7;
        if (t < 0) t = 0;
        t = Math.pow(t, 0.7);
        const p = (y * cell + x) * 4;
        image.data[p] = Math.round(255 - t * (255 - 28));
        image.data[p + 1] = Math.round(255 - t * (255 - 62));
        image.data[p + 2] = Math.round(255 - t * (255 - 128));
        image.data[p + 3] = 255;
      }
    }
    ctx.putImageData(image, ox, oy);
  }
}

/* ---------- Test strip ---------- */

function decodeBase64(text) {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

function renderTestStrip(samples) {
  els.testStrip.innerHTML = "";
  let correct = 0;

  samples.forEach((sample) => {
    const bytes = decodeBase64(sample.pixels);
    const tensor = new Float32Array(INPUT_SIZE);
    for (let i = 0; i < INPUT_SIZE; i++) tensor[i] = bytes[i] / 255;

    const probs = evalNetwork.forward(tensor).probs;
    let guess = 0;
    for (let c = 1; c < NUM_CLASSES; c++) {
      if (probs[c] > probs[guess]) guess = c;
    }
    const isCorrect = guess === sample.label;
    if (isCorrect) correct++;

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample " + (isCorrect ? "ok" : "miss");
    btn.title = `Real digit: ${sample.label}. Network said ${guess}.`;

    const canvas = document.createElement("canvas");
    canvas.width = 28;
    canvas.height = 28;
    const cctx = canvas.getContext("2d");
    const image = cctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      image.data[i * 4] = bytes[i];
      image.data[i * 4 + 1] = bytes[i];
      image.data[i * 4 + 2] = bytes[i];
      image.data[i * 4 + 3] = 255;
    }
    cctx.putImageData(image, 0, 0);

    const label = document.createElement("span");
    label.className = "sample-label";
    label.textContent = String(sample.label);

    btn.append(canvas, label);
    if (!isCorrect) {
      const said = document.createElement("span");
      said.className = "sample-guess";
      said.textContent = `said ${guess}`;
      btn.appendChild(said);
    }

    btn.addEventListener("click", () => {
      if (!network) return;
      currentInput = tensor;
      drawPreview(tensor);
      els.seenNote.textContent = `Showing a real MNIST test digit. The real answer is ${sample.label}. The network did not train on this image.`;
      showAnswer(network.forward(tensor).probs);
    });

    els.testStrip.appendChild(btn);
  });

  els.testSummary.textContent = `${correct} of ${samples.length} correct on these unseen test digits.`;
}

/* ---------- Training numbers ---------- */

function renderTrainingStats() {
  const items = [
    ["Training digits", meta.trainSamples.toLocaleString("en-US")],
    ["Test digits", meta.testSamples.toLocaleString("en-US")],
    ["Network", meta.architecture.join(" → ")],
    ["Hidden layer", "128 units, ReLU"],
    ["Output layer", "10 digits, softmax"],
    ["Epochs", String(meta.epochs)],
    ["Batch size", String(meta.batchSize)],
    ["Optimizer", `Adam, lr ${meta.learningRate}`],
    ["Train accuracy", `${(meta.trainAccuracy * 100).toFixed(1)}%`],
    ["Test accuracy", `${(meta.testAccuracy * 100).toFixed(1)}%`],
    ["Training time", `${meta.trainingTimeSec} s`],
    ["Weights", `${meta.weightsCount.toLocaleString("en-US")} numbers`],
  ];

  els.statsGrid.innerHTML = "";
  items.forEach(([name, value]) => {
    const wrap = document.createElement("div");
    wrap.className = "stat";
    const dt = document.createElement("dt");
    dt.textContent = name;
    const dd = document.createElement("dd");
    dd.textContent = value;
    wrap.append(dt, dd);
    els.statsGrid.appendChild(wrap);
  });

  const mixups = meta.topMixups.map(([pair, count]) => {
    const [from, to] = pair.split("->");
    return `${from} read as ${to} (${count} times)`;
  });
  els.trainingMixups.textContent = `Most common mix-ups on the test set: ${mixups.join(", ")}. Most of these are messy handwriting, where even a human has to look twice.`;
}

/* ---------- Start ---------- */

async function init() {
  clearPad();
  setupPad();
  buildBars();
  buildTeachButtons();
  drawPreview(null);
  showAnswer(null);
  els.seenNote.textContent = DEFAULT_SEEN_NOTE;
  els.teachNote.textContent = DEFAULT_TEACH_NOTE;

  els.clearBtn.addEventListener("click", () => {
    clearPad();
    currentInput = null;
    drawPreview(null);
    showAnswer(null);
    els.seenNote.textContent = DEFAULT_SEEN_NOTE;
    els.teachNote.textContent = DEFAULT_TEACH_NOTE;
  });
  els.resetBtn.addEventListener("click", resetLearning);

  try {
    const [weightsBuffer, metaData, samplesData] = await Promise.all([
      fetch("model/weights.bin").then((r) => {
        if (!r.ok) throw new Error("Could not load model/weights.bin");
        return r.arrayBuffer();
      }),
      fetch("model/meta.json").then((r) => r.json()),
      fetch("model/test-samples.json").then((r) => r.json()),
    ]);

    baseWeights = new Float32Array(weightsBuffer);
    network = createNetwork(baseWeights);
    evalNetwork = createNetwork(baseWeights);
    meta = metaData;

    renderFilters();
    renderTestStrip(samplesData.samples);
    renderTrainingStats();
  } catch (err) {
    console.error(err);
    els.seenNote.textContent =
      "The model files did not load. Run a local server from the project folder (python3 -m http.server 3001) and open the page through it.";
  }
}

init();
