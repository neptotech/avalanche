import numpy as np

from .nn import Module
from .tensor import Tensor


def im2col(images, size, stride):
    """Turn every size x size patch into a column: (c * size * size, patches)."""
    n, c, h, w = images.shape
    out_h = (h - size) // stride + 1
    out_w = (w - size) // stride + 1
    images = images.transpose(1, 0, 2, 3)
    cols = np.empty((c, size, size, n, out_h, out_w), dtype=images.dtype)
    # loop over positions inside the patch (few), not over the patches (many)
    for i in range(size):
        for j in range(size):
            cols[:, i, j] = images[:, :, i:i + stride * out_h:stride, j:j + stride * out_w:stride]
    return cols.reshape(c * size * size, -1)


def col2im(cols, shape, size, stride):
    """Reverse of im2col. Pixels shared by several patches are summed."""
    n, c, h, w = shape
    out_h = (h - size) // stride + 1
    out_w = (w - size) // stride + 1
    cols = cols.reshape(c, size, size, n, out_h, out_w)
    images = np.zeros((c, n, h, w), dtype=cols.dtype)
    for i in range(size):
        for j in range(size):
            images[:, :, i:i + stride * out_h:stride, j:j + stride * out_w:stride] += cols[:, i, j]
    return images.transpose(1, 0, 2, 3)


class Conv2D(Module):
    def __init__(self, c_in, c_out, size, stride=1, pad=0, rng=None):
        rng = rng or np.random.default_rng()
        self.size, self.stride, self.pad = size, stride, pad
        weight = rng.normal(0, np.sqrt(2 / (c_in * size * size)), size=(c_out, c_in, size, size))
        self.weight = Tensor(weight.astype(np.float32), requires_grad=True)
        self.bias = Tensor(np.zeros(c_out, dtype=np.float32), requires_grad=True)

    def forward(self, x):
        pad, size, stride = self.pad, self.size, self.stride
        weight, bias = self.weight, self.bias
        padded = np.pad(x.data, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
        n, _, h, w = padded.shape
        out_h, out_w = (h - size) // stride + 1, (w - size) // stride + 1
        c_out = len(weight.data)

        # one row per filter, one column per patch, so it's a single matmul
        cols = im2col(padded, size, stride)
        filters = weight.data.reshape(c_out, -1)
        out = filters @ cols + bias.data[:, None]
        out = out.reshape(c_out, n, out_h, out_w).transpose(1, 0, 2, 3)

        def backward(grad):
            grad = grad.transpose(1, 0, 2, 3).reshape(c_out, -1)
            weight._add_grad((grad @ cols.T).reshape(weight.shape))
            bias._add_grad(grad.sum(axis=1))
            if x.requires_grad:
                images = col2im(filters.T @ grad, padded.shape, size, stride)
                x._add_grad(images[:, :, pad:h - pad, pad:w - pad])

        return Tensor(out, _parents=(x, weight, bias), _backward=backward)

    def parameters(self):
        return [self.weight, self.bias]


class MaxPool2D(Module):
    def __init__(self, size, stride=None):
        self.size = size
        self.stride = stride or size

    def forward(self, x):
        size, stride = self.size, self.stride
        n, c, h, w = x.shape
        out_h, out_w = (h - size) // stride + 1, (w - size) // stride + 1

        # treat each channel as its own image so they don't get mixed
        shape = (n * c, 1, h, w)
        cols = im2col(x.data.reshape(shape), size, stride)
        best = cols.argmax(axis=0)
        patches = np.arange(len(best))
        out = cols[best, patches].reshape(n, c, out_h, out_w)

        def backward(grad):
            # only the max of each patch gets a gradient
            g = np.zeros_like(cols)
            g[best, patches] = grad.reshape(-1)
            x._add_grad(col2im(g, shape, size, stride).reshape(x.shape))

        return Tensor(out, _parents=(x,), _backward=backward)


class Flatten(Module):
    def forward(self, x):
        return x.reshape(len(x.data), -1)
