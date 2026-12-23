import math
import unittest
from engine import Value
from train import train, samples


class TestMicrograd(unittest.TestCase):
    def test_shared_node(self):
        x = Value(3)
        a = x*x
        y = a*a + a
        y.backward()
        self.assertEqual(x.grad, 114)

    def test_repeated_backward(self):
        x = Value(2)
        y = x*x
        y.backward()
        y.backward()
        self.assertEqual(x.grad, 4)

    def test_numerical_gradient(self):
        def f(t):
            return math.tanh((t**3 - 2*t) / (t + 3))
        h = 1e-6
        for t in (-1.2, 0, 0.8):
            x = Value(t)
            y = ((x**3 - 2*x) / (x + 3)).tanh()
            y.backward()
            estimate = (f(t+h) - f(t-h)) / (2*h)
            self.assertAlmostEqual(x.grad, estimate, places=7)

    def test_deep_graph(self):
        x = y = Value(1)
        for _ in range(3000):
            y = y + 1
        y.backward()
        self.assertEqual(x.grad, 1)

    def test_xor(self):
        model = train()
        for x, label in samples:
            self.assertGreater(model(x).data * label, 0)
