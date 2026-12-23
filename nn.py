import random
from engine import Value


class Neuron:
    def __init__(self, width, rng):
        self.weights = [Value(rng.uniform(-1, 1)) for _ in range(width)]
        self.bias = Value(0)

    def __call__(self, inputs):
        if len(inputs) != len(self.weights):
            raise ValueError("Input width does not match neuron weights")
        total = sum((w*x for w, x in zip(self.weights, inputs)), self.bias)
        return total.tanh()


class MLP:
    """One hidden layer and a single tanh output."""
    def __init__(self, inputs, hidden, seed=42):
        rng = random.Random(seed)
        self.hidden = [Neuron(inputs, rng) for _ in range(hidden)]
        self.output = Neuron(hidden, rng)

    def __call__(self, x):
        return self.output([unit(x) for unit in self.hidden])

    def parameters(self):
        return [p for unit in self.hidden + [self.output]
                for p in unit.weights + [unit.bias]]
