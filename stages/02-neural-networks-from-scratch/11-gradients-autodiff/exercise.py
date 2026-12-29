"""Teaching your autograd new operations

Instructions in README.md. Check your work with: python learn.py check 11
"""
import math


class Value:
    def __init__(self, data, parents=()):
        self.data, self.grad = float(data), 0.0
        self._parents, self._backward = parents, lambda: None

    @staticmethod
    def wrap(x):
        return x if isinstance(x, Value) else Value(x)

    def __add__(self, other):
        other = Value.wrap(other)
        out = Value(self.data + other.data, (self, other))

        def backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = backward
        return out

    def __mul__(self, other):
        other = Value.wrap(other)
        out = Value(self.data * other.data, (self, other))

        def backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = backward
        return out

    __radd__, __rmul__ = __add__, __mul__

    def exp(self):
        """e**self"""
        raise NotImplementedError("your turn")

    def log(self):
        """Natural logarithm"""
        raise NotImplementedError("your turn")

    def __pow__(self, k):
        """self**k for a constant number k"""
        raise NotImplementedError("your turn")

    def backward(self):
        order, seen = [], set()

        def visit(v):
            if v not in seen:
                seen.add(v)
                for p in v._parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            v._backward()


def sigmoid(x):
    """1 / (1 + e^-x), built only from Value operations"""
    raise NotImplementedError("your turn")
