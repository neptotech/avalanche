import numpy as np

from .tensor import Tensor


class Module:
    def __call__(self, x):
        return self.forward(x)

    def parameters(self):
        return []


class Linear(Module):
    def __init__(self, n_in, n_out, rng=None):
        rng = rng or np.random.default_rng()
        # He init, works well with ReLU
        weight = rng.normal(0, np.sqrt(2 / n_in), size=(n_in, n_out))
        self.weight = Tensor(weight.astype(np.float32), requires_grad=True)
        self.bias = Tensor(np.zeros(n_out, dtype=np.float32), requires_grad=True)

    def forward(self, x):
        return x @ self.weight + self.bias

    def parameters(self):
        return [self.weight, self.bias]


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


def log_softmax(scores):
    # log-sum-exp trick: subtract the max so exp() can't overflow
    shifted = scores - scores.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def softmax(scores):
    return np.exp(log_softmax(scores))


def cross_entropy(scores, labels):
    """Mean loss for raw scores (batch, classes) and integer labels (batch,)."""
    labels = np.asarray(labels)
    n = len(labels)
    rows = np.arange(n)
    log_probs = log_softmax(scores.data)
    loss = -log_probs[rows, labels].mean()

    def backward(grad):
        # gradient of softmax + cross-entropy together is (probs - one_hot) / n
        g = np.exp(log_probs)
        g[rows, labels] -= 1
        scores._add_grad(grad * g / n)

    return Tensor(loss, _parents=(scores,), _backward=backward)
