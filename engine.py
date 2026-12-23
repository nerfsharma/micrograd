"""Scalar reverse-mode automatic differentiation."""
import math


class Value:
    def __init__(self, data, edges=(), op=""):
        self.data = float(data)
        self.grad = 0.0
        self.edges = tuple(edges)  # (input, local derivative) per operand
        self.op = op

    @staticmethod
    def wrap(x):
        return x if isinstance(x, Value) else Value(x)

    def __add__(self, other):
        other = Value.wrap(other)
        return Value(self.data + other.data, [(self, 1), (other, 1)], "+")

    __radd__ = __add__

    def __mul__(self, other):
        other = Value.wrap(other)
        return Value(self.data * other.data, [(self, other.data), (other, self.data)], "*")

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __pow__(self, n):
        if not isinstance(n, int):
            raise TypeError("Only integer powers are supported")
        slope = n * self.data ** (n - 1) if n else 0
        return Value(self.data ** n, [(self, slope)], f"**{n}")

    def __truediv__(self, other):
        return self * Value.wrap(other) ** -1

    def __rtruediv__(self, other):
        return other * self ** -1

    def tanh(self):
        y = math.tanh(self.data)
        return Value(y, [(self, 1 - y*y)], "tanh")

    def backward(self):
        """Recompute gradients for all nodes reachable from this output."""
        order, seen = [], set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                node.grad = 0.0
                stack.append((node, True))
                stack.extend((parent, False) for parent, _ in node.edges)

        self.grad = 1.0
        for node in reversed(order):
            for parent, slope in node.edges:
                parent.grad += node.grad * slope
