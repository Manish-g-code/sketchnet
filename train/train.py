"""
Train a small neural network on MNIST from scratch.

Only numpy is used - the forward pass, backprop and the Adam optimizer are
written by hand in this file. The trained weights are exported to model/ so
the web page can run the network in the browser.

Run from the project root:
    python train/train.py
"""

import base64
import gzip
import json
import os
import struct
import time
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "model")

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

# Network and training settings
INPUT_SIZE = 784   # 28 x 28 pixels
HIDDEN_SIZE = 128
NUM_CLASSES = 10
EPOCHS = 15
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
SEED = 42


def download_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    for name, filename in FILES.items():
        path = os.path.join(DATA_DIR, filename)
        if not os.path.exists(path):
            print("downloading", filename)
            urllib.request.urlretrieve(BASE_URL + filename, path)


def load_images(filename):
    path = os.path.join(DATA_DIR, filename)
    with gzip.open(path, "rb") as f:
        data = f.read()
    num, rows, cols = struct.unpack(">III", data[4:16])
    images = np.frombuffer(data, dtype=np.uint8, offset=16).reshape(num, rows * cols)
    return images.astype(np.float32) / 255.0


def load_labels(filename):
    path = os.path.join(DATA_DIR, filename)
    with gzip.open(path, "rb") as f:
        data = f.read()
    return np.frombuffer(data, dtype=np.uint8, offset=8).astype(np.int64)


def init_params(rng):
    # He initialization for the ReLU layer, small random values for the output layer.
    w1 = rng.normal(0, np.sqrt(2.0 / INPUT_SIZE), (INPUT_SIZE, HIDDEN_SIZE)).astype(np.float32)
    b1 = np.zeros(HIDDEN_SIZE, dtype=np.float32)
    w2 = rng.normal(0, np.sqrt(1.0 / HIDDEN_SIZE), (HIDDEN_SIZE, NUM_CLASSES)).astype(np.float32)
    b2 = np.zeros(NUM_CLASSES, dtype=np.float32)
    return [w1, b1, w2, b2]


def forward(x, params):
    w1, b1, w2, b2 = params
    z1 = x @ w1 + b1
    a1 = np.maximum(z1, 0.0)          # ReLU
    logits = a1 @ w2 + b2
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)   # softmax
    return a1, probs


def backward(x, y, a1, probs, params):
    w1, b1, w2, b2 = params
    batch = x.shape[0]

    dlogits = probs.copy()
    dlogits[np.arange(batch), y] -= 1.0
    dlogits /= batch

    gw2 = a1.T @ dlogits
    gb2 = dlogits.sum(axis=0)

    da1 = dlogits @ w2.T
    dz1 = da1 * (a1 > 0)              # ReLU derivative

    gw1 = x.T @ dz1
    gb1 = dz1.sum(axis=0)
    return [gw1, gb1, gw2, gb2]


def accuracy(x, y, params):
    total_correct = 0
    for start in range(0, x.shape[0], 2000):
        chunk = x[start:start + 2000]
        _, probs = forward(chunk, params)
        total_correct += int((probs.argmax(axis=1) == y[start:start + 2000]).sum())
    return total_correct / x.shape[0]


def train():
    download_data()
    x_train = load_images(FILES["train_images"])
    y_train = load_labels(FILES["train_labels"])
    x_test = load_images(FILES["test_images"])
    y_test = load_labels(FILES["test_labels"])

    rng = np.random.default_rng(SEED)
    params = init_params(rng)

    # Adam optimizer state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    start_time = time.time()
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(x_train.shape[0])
        epoch_loss = 0.0
        batches = 0

        for start in range(0, len(order), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            xb, yb = x_train[idx], y_train[idx]

            a1, probs = forward(xb, params)
            loss = -np.log(probs[np.arange(len(yb)), yb] + 1e-9).mean()
            epoch_loss += float(loss)
            batches += 1

            grads = backward(xb, yb, a1, probs, params)

            step += 1
            for i in range(len(params)):
                g = grads[i]
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** step)
                v_hat = v[i] / (1 - beta2 ** step)
                params[i] -= LEARNING_RATE * m_hat / (np.sqrt(v_hat) + eps)

        test_acc = accuracy(x_test, y_test, params)
        print(f"epoch {epoch}/{EPOCHS}  loss {epoch_loss / batches:.4f}  test acc {test_acc * 100:.2f}%")

    training_time = round(time.time() - start_time, 1)

    train_acc = accuracy(x_train, y_train, params)
    _, test_probs = forward(x_test, params)
    test_pred = test_probs.argmax(axis=1)
    test_acc = float((test_pred == y_test).mean())

    # Confusion matrix and the most common mix-ups
    confusion = np.zeros((10, 10), dtype=np.int64)
    for true_label, predicted in zip(y_test, test_pred):
        confusion[true_label, predicted] += 1

    mixups = []
    for true_label in range(10):
        for predicted in range(10):
            if true_label != predicted:
                mixups.append((int(confusion[true_label, predicted]), true_label, predicted))
    mixups.sort(reverse=True)

    os.makedirs(MODEL_DIR, exist_ok=True)

    # Weights: float32, little endian, in the exact order the browser expects.
    flat = np.concatenate([p.ravel() for p in params]).astype("<f4")
    flat.tofile(os.path.join(MODEL_DIR, "weights.bin"))

    meta = {
        "architecture": [INPUT_SIZE, HIDDEN_SIZE, NUM_CLASSES],
        "activation": "relu",
        "output": "softmax",
        "optimizer": "adam",
        "learningRate": LEARNING_RATE,
        "batchSize": BATCH_SIZE,
        "epochs": EPOCHS,
        "trainSamples": int(x_train.shape[0]),
        "testSamples": int(x_test.shape[0]),
        "trainAccuracy": round(train_acc, 4),
        "testAccuracy": round(test_acc, 4),
        "trainingTimeSec": training_time,
        "topMixups": [[f"{a}->{b}", count] for count, a, b in mixups[:4]],
        "weightsLayout": "w1[784x128] b1[128] w2[128x10] b2[10], float32 little endian",
        "weightsCount": int(flat.size),
    }
    with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # 50 test digits (5 per class) for the "unseen digits" strip on the page.
    sample_rng = np.random.default_rng(SEED)
    raw_test = np.frombuffer(gzip.open(os.path.join(DATA_DIR, FILES["test_images"]), "rb").read(),
                             dtype=np.uint8, offset=16)
    samples = []
    for digit in range(10):
        indices = np.where(y_test == digit)[0]
        picked = sample_rng.choice(indices, size=5, replace=False)
        for idx in sorted(picked):
            pixels = raw_test[idx * 784:(idx + 1) * 784]
            samples.append({
                "label": int(digit),
                "pixels": base64.b64encode(pixels.tobytes()).decode("ascii"),
            })
    with open(os.path.join(MODEL_DIR, "test-samples.json"), "w") as f:
        json.dump({"samples": samples}, f)

    print()
    print(f"train accuracy : {train_acc * 100:.2f}%")
    print(f"test accuracy  : {test_acc * 100:.2f}%")
    print(f"training time  : {training_time} s")
    print("top mixups     :", ", ".join(f"{a}->{b} ({n})" for n, a, b in mixups[:4]))
    print(f"weights file   : model/weights.bin ({flat.nbytes} bytes)")
    print("saved          : model/meta.json, model/test-samples.json")


if __name__ == "__main__":
    train()
