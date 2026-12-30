// Runs the trained network in the browser: 784 -> 128 (ReLU) -> 10 (softmax).
// The weight layout is the one exported by train/train.py:
// w1[784x128], b1[128], w2[128x10], b2[10], float32 little endian.

export const INPUT_SIZE = 784;
export const HIDDEN_SIZE = 128;
export const NUM_CLASSES = 10;

const W1_SIZE = INPUT_SIZE * HIDDEN_SIZE;
const B1_START = W1_SIZE;
const W2_START = B1_START + HIDDEN_SIZE;
const B2_START = W2_START + HIDDEN_SIZE * NUM_CLASSES;

export function createNetwork(weights) {
  const w1 = weights.slice(0, W1_SIZE);
  const b1 = weights.slice(B1_START, W2_START);
  const w2 = weights.slice(W2_START, B2_START);
  const b2 = weights.slice(B2_START, B2_START + NUM_CLASSES);

  // Original output layer, so "reset" can bring back the exact trained model.
  const baseW2 = w2.slice();
  const baseB2 = b2.slice();

  function outputProbs(hidden) {
    const logits = new Float32Array(NUM_CLASSES);
    for (let c = 0; c < NUM_CLASSES; c++) logits[c] = b2[c];

    for (let h = 0; h < HIDDEN_SIZE; h++) {
      const a = hidden[h];
      if (a === 0) continue;
      const rowOffset = h * NUM_CLASSES;
      for (let c = 0; c < NUM_CLASSES; c++) logits[c] += a * w2[rowOffset + c];
    }

    let max = logits[0];
    for (let c = 1; c < NUM_CLASSES; c++) if (logits[c] > max) max = logits[c];

    const probs = new Float32Array(NUM_CLASSES);
    let sum = 0;
    for (let c = 0; c < NUM_CLASSES; c++) {
      probs[c] = Math.exp(logits[c] - max);
      sum += probs[c];
    }
    for (let c = 0; c < NUM_CLASSES; c++) probs[c] /= sum;
    return probs;
  }

  function forward(input) {
    const hidden = new Float32Array(HIDDEN_SIZE);
    for (let h = 0; h < HIDDEN_SIZE; h++) hidden[h] = b1[h];

    for (let i = 0; i < INPUT_SIZE; i++) {
      const v = input[i];
      if (v === 0) continue;
      const rowOffset = i * HIDDEN_SIZE;
      for (let h = 0; h < HIDDEN_SIZE; h++) hidden[h] += v * w1[rowOffset + h];
    }

    for (let h = 0; h < HIDDEN_SIZE; h++) {
      if (hidden[h] < 0) hidden[h] = 0;
    }

    return { hidden, probs: outputProbs(hidden) };
  }

  // Teach one example: the hidden layer stays fixed and only the output
  // layer moves. It is plain gradient descent on a single sample.
  function learn(input, label, { steps = 30, lr = 0.05 } = {}) {
    const { hidden } = forward(input);
    for (let s = 0; s < steps; s++) {
      const probs = outputProbs(hidden);
      for (let c = 0; c < NUM_CLASSES; c++) {
        const d = probs[c] - (c === label ? 1 : 0);
        b2[c] -= lr * d;
        for (let h = 0; h < HIDDEN_SIZE; h++) {
          w2[h * NUM_CLASSES + c] -= lr * d * hidden[h];
        }
      }
    }
  }

  function reset() {
    w2.set(baseW2);
    b2.set(baseB2);
  }

  return { forward, learn, reset };
}
