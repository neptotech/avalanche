import numpy as np


def unbroadcast(grad, shape):
    """Sum grad back down to shape, undoing NumPy broadcasting."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    # makes ndarray + Tensor call our __radd__
    __array_ufunc__ = None

    def __init__(self, data, requires_grad=False, _parents=(), _backward=None):
        self.data = np.asarray(data)
        if self.data.dtype.kind != "f":
            self.data = self.data.astype(np.float32)
        self.grad = None
        self.requires_grad = requires_grad or any(p.requires_grad for p in _parents)
        self._parents = _parents if self.requires_grad else ()
        self._backward = _backward if self.requires_grad else None

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor({self.data}, requires_grad={self.requires_grad})"

    def _wrap(self, other):
        if isinstance(other, Tensor):
            return other
        return Tensor(np.asarray(other, dtype=self.data.dtype))

    def _add_grad(self, grad):
        if self.requires_grad:
            grad = unbroadcast(grad, self.shape)
            self.grad = grad if self.grad is None else self.grad + grad

    def backward(self):
        if self.data.size != 1:
            raise ValueError("backward() needs a single number, such as a loss")
        if not self.requires_grad:
            raise ValueError("nothing here has requires_grad=True")

        # topological sort with a stack, recursion would fail on deep graphs
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            node, parents_done = stack.pop()
            if parents_done:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                stack.extend((p, False) for p in node._parents)

        # only leaf tensors accumulate gradients between calls
        for node in order:
            if node._parents:
                node.grad = None

        self._add_grad(np.ones_like(self.data))
        for node in reversed(order):
            if node._backward is not None:
                node._backward(node.grad)

    def __add__(self, other):
        other = self._wrap(other)

        def backward(grad):
            self._add_grad(grad)
            other._add_grad(grad)

        return Tensor(self.data + other.data, _parents=(self, other), _backward=backward)

    def __mul__(self, other):
        other = self._wrap(other)

        def backward(grad):
            self._add_grad(grad * other.data)
            other._add_grad(grad * self.data)

        return Tensor(self.data * other.data, _parents=(self, other), _backward=backward)

    def __pow__(self, n):
        if not isinstance(n, (int, float)):
            raise TypeError("the power must be a plain number")

        def backward(grad):
            self._add_grad(grad * n * self.data ** (n - 1))

        return Tensor(self.data ** n, _parents=(self,), _backward=backward)

    def __matmul__(self, other):
        other = self._wrap(other)
        if self.data.ndim < 2 or other.data.ndim < 2:
            raise ValueError("@ needs tensors with at least 2 dimensions")

        def backward(grad):
            if self.requires_grad:
                self._add_grad(grad @ other.data.swapaxes(-1, -2))
            if other.requires_grad:
                other._add_grad(self.data.swapaxes(-1, -2) @ grad)

        return Tensor(self.data @ other.data, _parents=(self, other), _backward=backward)

    def exp(self):
        result = np.exp(self.data)

        def backward(grad):
            self._add_grad(grad * result)

        return Tensor(result, _parents=(self,), _backward=backward)

    def log(self):
        def backward(grad):
            self._add_grad(grad / self.data)

        return Tensor(np.log(self.data), _parents=(self,), _backward=backward)

    def relu(self):
        mask = self.data > 0

        def backward(grad):
            self._add_grad(grad * mask)

        return Tensor(self.data * mask, _parents=(self,), _backward=backward)

    def sum(self, axis=None, keepdims=False):
        def backward(grad):
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis)
            self._add_grad(np.broadcast_to(grad, self.shape))

        result = self.data.sum(axis=axis, keepdims=keepdims)
        return Tensor(result, _parents=(self,), _backward=backward)

    def mean(self, axis=None, keepdims=False):
        total = self.sum(axis=axis, keepdims=keepdims)
        return total * (total.data.size / self.data.size)

    def reshape(self, *shape):
        def backward(grad):
            self._add_grad(grad.reshape(self.shape))

        return Tensor(self.data.reshape(*shape), _parents=(self,), _backward=backward)

    @property
    def T(self):
        def backward(grad):
            self._add_grad(grad.T)

        return Tensor(self.data.T, _parents=(self,), _backward=backward)

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-self._wrap(other))

    def __truediv__(self, other):
        return self * self._wrap(other) ** -1

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return self._wrap(other) - self

    def __rtruediv__(self, other):
        return self._wrap(other) / self
