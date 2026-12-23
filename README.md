# Micrograd from scratch

How does a neural network learn when every calculation is a Python scalar? This project builds a reverse-mode automatic differentiation engine and uses it to train a small network on XOR.

**[Open the standalone walkthrough](Micrograd.ipynb)** to see how shared inputs affect gradients, then follow training from random weights to predictions.

## Run locally

Use Python 3.9 or newer. The scripts use only the standard library.

```bash
python train.py
python -m unittest -v
```

## Why repeated inputs matter

For `a = x*x` and `y = a*a + a`, the derivative at x = 3 is 114. The engine visits each node once in reverse topological order, but keeps each operand edge. That lets both occurrences of x contribute to the gradient.

Each backward pass clears gradients in the reachable graph. After updating weights, run a fresh forward pass to compute new local derivatives.

## XOR training run

A 2 → 4 → 1 network uses tanh activations and 17 trainable parameters. With seed 42 and a learning rate of 0.1, mean squared error dropped from **1.037266 to 0.007864** in 500 full-batch gradient descent updates.

| Inputs | Target | Output |
|---|---:|---:|
| 0, 0 | −1 | −0.9409 |
| 0, 1 | +1 | +0.9014 |
| 1, 0 | +1 | +0.9149 |
| 1, 1 | −1 | −0.8951 |

All four rows were used for training. This checks the learning loop and gives no estimate of generalization.

## Code guide

- [engine.py](engine.py) stores local derivatives and propagates gradients.
- [nn.py](nn.py) combines neurons into a multilayer perceptron.
- [train.py](train.py) computes loss and updates weights.
- [test_micrograd.py](test_micrograd.py) checks shared nodes, repeated passes, finite differences, deep graphs and XOR.

## Credit

This educational implementation was generated with ChatGPT and inspired by [Andrej Karpathy’s micrograd](https://github.com/karpathy/micrograd). It uses scalar operations and supports integer powers. It has no tensor or GPU support.
