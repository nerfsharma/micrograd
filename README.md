# micrograd from scratch

A scalar autograd engine and a small neural network built in pure Python. Every addition and multiplication records its inputs and local derivatives. Call `backward()` on the result and the engine walks the graph in reverse topological order, computing gradients all the way back to the inputs.

The same `Value` class that differentiates a polynomial below also trains a neural network to learn XOR.

### Getting started

Open [Micrograd.ipynb](./Micrograd.ipynb) in Jupyter or Google Colab and run the cells in order. The notebook is self-contained and uses only the Python standard library.

### Example usage

After running the cell that defines `Value`, try this in a new cell.

```python
x = Value(3.0)
a = x * x
y = a * a + a
y.backward()

print(y.data)  # 90.0
print(a.grad)  # 19.0
print(x.grad)  # 114.0
```

Why 114? The two copies of `a` in `a * a` each contribute 9 to its gradient. The final `+ a` contributes 1 more. That gives 19, and multiplying by the derivative of `x * x` gives 19 × 6 = 114.

The key detail is that the engine visits each node once but counts every use of that node.

### Training a neural net

The notebook trains a multilayer perceptron with two inputs, four hidden neurons and one output. Its 17 parameters are updated by full-batch gradient descent. A positive score means the two input bits differ.

```python
# After running the training cell
for bits, target in samples:
    score = model(bits).data
    print(bits, f"{score:+.4f}", target)
```

| Input | Score | Target |
|:-----:|------:|-------:|
| 0, 0 | -0.9409 | -1 |
| 0, 1 | +0.9014 | +1 |
| 1, 0 | +0.9149 | +1 |
| 1, 1 | -0.8951 | -1 |

With seed 42 and a learning rate of 0.1, mean squared error fell from **1.037266 to 0.007864** in 500 updates. All four rows are training examples.

### Checking gradients

The notebook checks backpropagation against a numerical derivative. It nudges the input slightly in both directions and compares the resulting slope with `x.grad`. Try changing the input from 3 to a negative number and rerunning the check.

### Credits

Inspired by [Andrej Karpathy’s micrograd](https://github.com/karpathy/micrograd). This educational implementation was generated with ChatGPT.
