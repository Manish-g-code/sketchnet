# SketchNet

A digit recognizer I built as a second-year B.Tech CSE (AI-ML) mini project.

Draw a digit from 0 to 9 with your mouse or finger. A small neural network, trained from scratch on the MNIST dataset, guesses it live. If the guess is wrong, you can tell it the right answer and it learns from your example. Everything runs in the browser, and there is no server, no API key and no machine learning library at runtime.

## What is on the page

- **Drawing pad.** The drawing is fitted into a 20×20 box and centred by its centre of mass, the same way MNIST digits are made. You can see the 28×28 image the network actually receives.
- **Live guess.** The digit 0 to 9 with the highest softmax probability, plus the full probability bars.
- **Teach it.** Tap the correct digit and the app runs 30 small gradient steps on the last layer for your example. The displayed result updates at once. "Reset learning" restores the original trained weights.
- **What the 128 hidden neurons look for.** Each hidden neuron's 784 weights drawn as a 28×28 image. It is a nice way to see that the network learned edges, loops and strokes by itself.
- **Tested on unseen digits.** 50 random MNIST test digits with the real label and the guess. Wrong ones are marked in red and show what the network said.
- **Training numbers.** Dataset size, epochs, optimizer, train and test accuracy, training time and the most common mix-ups.

## The model

A plain multi-layer perceptron:

```
784 inputs (28 × 28 grey pixels, 0 to 1)
        ↓
128 hidden units (ReLU)
        ↓
10 outputs (softmax, one per digit)
```

- Optimizer: Adam (learning rate 0.001)
- Batch size: 128
- Epochs: 15

Results from the training run in this repo (see `model/meta.json`):

| | |
|---|---|
| Training accuracy | 99.68% |
| Test accuracy | 97.70% |
| Training time | 11 s on CPU |
| Weights | 101,770 numbers (407 KB) |

Most common mix-ups on the 10,000 test digits: 8 read as 3 (18 times), 9 as 4 (16), 5 as 3 (13), 7 as 2 (10). These are messy digits where the loop or the top stroke is unclear.

## Training it yourself

The training script uses only numpy. The forward pass, backpropagation and the Adam optimizer are written by hand in `train/train.py`, with no deep learning framework.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install numpy
python train/train.py
```

The script downloads MNIST into `data/` (about 11 MB, git-ignored) and rewrites:

- `model/weights.bin` — float32 weights in the order w1[784×128], b1[128], w2[128×10], b2[10]
- `model/meta.json` — architecture, settings, accuracy, mix-ups
- `model/test-samples.json` — 50 test digits (5 per class) for the strip on the page

The result is deterministic: the script uses seed 42.

The repo also has a small GitHub Actions workflow (`.github/workflows/train.yml`). When `train/train.py` changes, it runs the training again on GitHub and commits the new model files back to the repo. That way the weights on the site always come from the script in the repo, and I do not have to upload the big file by hand.

## Running the page

ES modules and `fetch` need an HTTP server. Opening `index.html` straight from disk will not work.

```bash
python -m http.server 3001
# open http://localhost:3001
```

Any static server works, for example `npx serve .`.

## Project structure

```
.
├── index.html
├── styles.css
├── js/
│   ├── app.js          page logic: drawing, prediction view, teach mode, strips
│   ├── preprocess.js   drawing -> 28×28 tensor (fit to 20×20 box, centre by mass)
│   └── network.js      forward pass and last-layer fine-tuning in plain JS
├── model/
│   ├── weights.bin     trained weights (written by train.py)
│   ├── meta.json       training report
│   └── test-samples.json
├── train/
│   └── train.py        numpy training script (from scratch)
├── .github/workflows/
│   └── train.yml       retrains the model on push and commits the model files
└── README.md
```

## Notes for the viva

- **Why preprocess the drawing?** MNIST digits are 28×28, centred by mass and fitted in a 20×20 box. Matching that step on live drawings is the main reason the accuracy holds for mouse input.
- **How does "teach it" work?** The hidden activations for your image are computed once. Then the last layer (128×10 weights and 10 biases) is updated with gradient descent for 30 steps so the correct digit gets a higher score. It is real learning, limited to one example and one layer.
- **Why is train accuracy higher than test accuracy?** The model partly memorises the training set. The gap (99.7% vs 97.7%) is small, so it is not heavy overfitting.
- **Why numpy and not TensorFlow?** Writing backprop and Adam by hand helped me understand what the frameworks do. The script is short enough to read in one sitting.
- **Limitations.** Only single digits, only digits. Multi-digit numbers, letters and tilted or tiny drawings in a corner will be less reliable.

## Credits

MNIST dataset: Yann LeCun, Corinna Cortes and Christopher J.C. Burges.
Built by Manish Gautam, second-year B.Tech CSE (AI-ML).
