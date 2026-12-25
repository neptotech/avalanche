import ast
import pathlib

import numpy as np
import pytest
import torch

import avalanche
from avalanche import (Adam, Conv2D, Flatten, Linear, MaxPool2D, ReLU, SGD, Sequential, Tensor,
                       cross_entropy, softmax)
from avalanche.conv import col2im, im2col

rng = np.random.default_rng(0)


def check(fn, *shapes, positive=False):
    arrays = [rng.normal(size=s) for s in shapes]
    if positive:
        arrays = [np.abs(a) + 0.5 for a in arrays]
    ours = [Tensor(a, requires_grad=True) for a in arrays]
    theirs = [torch.tensor(a, requires_grad=True) for a in arrays]
    out, out_t = fn(*ours), fn(*theirs)
    np.testing.assert_allclose(out.data, out_t.detach().numpy(), atol=1e-10)
    # squared so the gradient going into fn isn't all ones
    (out ** 2).sum().backward()
    (out_t ** 2).sum().backward()
    for a, b in zip(ours, theirs):
        assert a.grad.shape == a.shape
        np.testing.assert_allclose(a.grad, b.grad.numpy(), atol=1e-10)


BROADCASTS = [((4, 3), (4, 3)), ((4, 3), (3,)), ((4, 3), (4, 1)), ((4, 1), (1, 3)),
              ((2, 4, 3), (4, 1)), ((4, 3), ()), ((1,), (4, 3))]


@pytest.mark.parametrize("shapes", BROADCASTS, ids=str)
@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
def test_broadcasting(op, shapes):
    fn = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b,
          "mul": lambda a, b: a * b, "div": lambda a, b: a / b}[op]
    check(fn, *shapes, positive=(op == "div"))


@pytest.mark.parametrize("fn", [
    lambda a: a.exp(), lambda a: a.relu(), lambda a: -a, lambda a: a ** 3,
    lambda a: a.sum(), lambda a: a.sum(0), lambda a: a.sum(1, True),
    lambda a: a.mean(), lambda a: a.mean(1), lambda a: a.reshape(2, 6), lambda a: a.T,
    lambda a: 2 - a, lambda a: 3 * a + 1,
])
def test_single_input_ops(fn):
    check(fn, (4, 3))


def test_log_and_divide_number_by_tensor():
    check(lambda a: a.log(), (4, 3), positive=True)
    check(lambda a: 1 / a, (4, 3), positive=True)


@pytest.mark.parametrize("shapes", [((4, 3), (3, 5)), ((2, 4, 3), (2, 3, 5)), ((2, 4, 3), (3, 5))], ids=str)
def test_matmul(shapes):
    check(lambda a, b: a @ b, *shapes)


def test_tensor_used_more_than_once():
    check(lambda a: a * a + a, (4, 3))
    check(lambda a, b: (a @ b).relu() * (a @ b) + b.sum(0), (4, 3), (3, 3))


def test_backward_twice_adds_to_the_gradient():
    x = Tensor([2.0], requires_grad=True)
    loss = (x * 3).sum()
    loss.backward()
    loss.backward()
    assert x.grad[0] == 6


def test_very_deep_graph():
    x = Tensor([1.0], requires_grad=True)
    y = x
    for _ in range(5000):
        y = y + 1
    y.sum().backward()
    assert x.grad[0] == 1


def test_backward_needs_a_single_number():
    with pytest.raises(ValueError):
        Tensor([1.0, 2.0], requires_grad=True).backward()


def test_softmax_and_cross_entropy_match_pytorch():
    scores, labels = rng.normal(size=(8, 10)), rng.integers(0, 10, 8)
    ours = Tensor(scores, requires_grad=True)
    theirs = torch.tensor(scores, requires_grad=True)
    loss = cross_entropy(ours, labels)
    loss_t = torch.nn.functional.cross_entropy(theirs, torch.tensor(labels))
    loss.backward()
    loss_t.backward()
    np.testing.assert_allclose(softmax(scores), torch.softmax(theirs, 1).detach().numpy())
    np.testing.assert_allclose(loss.data, loss_t.item())
    np.testing.assert_allclose(ours.grad, theirs.grad.numpy(), atol=1e-12)


def test_cross_entropy_survives_huge_scores():
    scores = Tensor([[1000.0, 0.0], [0.0, -1000.0]], requires_grad=True)
    loss = cross_entropy(scores, [1, 0])
    loss.backward()
    assert loss.data == 500
    assert np.isfinite(scores.grad).all()


def make_pair():
    ours = Sequential(Linear(6, 8, rng), ReLU(), Linear(8, 4, rng))
    theirs = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.ReLU(), torch.nn.Linear(8, 4)).double()
    for p, q in zip(ours.parameters(), theirs.parameters()):
        p.data = p.data.astype(np.float64)
        # torch stores Linear weights transposed
        q.data = torch.tensor(p.data.T.copy())
    return ours, theirs


@pytest.mark.parametrize("name", ["sgd", "momentum", "adam"])
def test_training_matches_pytorch_step_by_step(name):
    ours, theirs = make_pair()
    opt, opt_t = {
        "sgd": lambda: (SGD(ours.parameters(), 0.1), torch.optim.SGD(theirs.parameters(), 0.1)),
        "momentum": lambda: (SGD(ours.parameters(), 0.1, 0.9),
                             torch.optim.SGD(theirs.parameters(), 0.1, momentum=0.9)),
        "adam": lambda: (Adam(ours.parameters(), 0.01), torch.optim.Adam(theirs.parameters(), 0.01)),
    }[name]()
    x, y = rng.normal(size=(16, 6)), rng.integers(0, 4, 16)
    for _ in range(50):
        opt.zero_grad()
        cross_entropy(ours(Tensor(x)), y).backward()
        opt.step()
        opt_t.zero_grad()
        torch.nn.functional.cross_entropy(theirs(torch.tensor(x)), torch.tensor(y)).backward()
        opt_t.step()
    for p, q in zip(ours.parameters(), theirs.parameters()):
        np.testing.assert_allclose(p.data, q.detach().numpy().T, atol=1e-8)


def test_training_stays_in_float32():
    model = Sequential(Linear(6, 8), ReLU(), Linear(8, 4))
    opt = Adam(model.parameters())
    loss = cross_entropy(model(Tensor(np.ones((2, 6), np.float32))), [0, 1])
    loss.backward()
    opt.step()
    assert loss.data.dtype == np.float32
    assert all(p.data.dtype == p.grad.dtype == np.float32 for p in model.parameters())


def compare(ours, theirs, shape):
    theirs = theirs.double()
    for p, q in zip(ours.parameters(), theirs.parameters()):
        p.data = p.data.astype(np.float64)
        q.data = torch.tensor(p.data)
    images = rng.normal(size=shape)
    x, x_t = Tensor(images, requires_grad=True), torch.tensor(images, requires_grad=True)
    out, out_t = ours(x), theirs(x_t)
    np.testing.assert_allclose(out.data, out_t.detach().numpy(), atol=1e-10)
    (out ** 2).sum().backward()
    (out_t ** 2).sum().backward()
    np.testing.assert_allclose(x.grad, x_t.grad.numpy(), atol=1e-10)
    for p, q in zip(ours.parameters(), theirs.parameters()):
        np.testing.assert_allclose(p.grad, q.grad.numpy(), atol=1e-10)


def test_im2col_small_example():
    image = np.arange(9.0).reshape(1, 1, 3, 3)  # 0 1 2 / 3 4 5 / 6 7 8
    cols = im2col(image, size=2, stride=1)
    assert cols.T.tolist() == [[0, 1, 3, 4], [1, 2, 4, 5], [3, 4, 6, 7], [4, 5, 7, 8]]
    back = col2im(np.ones_like(cols), image.shape, size=2, stride=1)
    assert back[0, 0].tolist() == [[1, 2, 1], [2, 4, 2], [1, 2, 1]]


# the last shape doesn't divide evenly
@pytest.mark.parametrize("shape", [(2, 3, 8, 8), (4, 3, 7, 9), (1, 3, 6, 5)], ids=str)
@pytest.mark.parametrize("size, stride, pad", [(3, 1, 1), (3, 1, 0), (1, 1, 0), (5, 2, 2), (3, 2, 0), (2, 3, 1)])
def test_conv2d_matches_pytorch(size, stride, pad, shape):
    compare(Conv2D(3, 4, size, stride, pad, rng), torch.nn.Conv2d(3, 4, size, stride, pad), shape)


@pytest.mark.parametrize("shape", [(2, 3, 8, 8), (4, 3, 7, 9), (1, 3, 6, 5)], ids=str)
@pytest.mark.parametrize("size, stride", [(2, 2), (3, 3), (3, 2), (3, 1), (2, 3)])
def test_maxpool2d_matches_pytorch(size, stride, shape):
    compare(MaxPool2D(size, stride), torch.nn.MaxPool2d(size, stride), shape)


def test_small_cnn_matches_pytorch():
    ours = Sequential(Conv2D(1, 4, 3, pad=1, rng=rng), ReLU(), MaxPool2D(2),
                      Conv2D(4, 6, 3, rng=rng), ReLU(), Flatten())
    theirs = torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
                                 torch.nn.Conv2d(4, 6, 3), torch.nn.ReLU(), torch.nn.Flatten())
    compare(ours, theirs, (5, 1, 12, 12))


def test_conv_layers_stay_in_float32():
    model = Sequential(Conv2D(1, 2, 3), ReLU(), MaxPool2D(2), Flatten(), Linear(18, 4))
    loss = cross_entropy(model(Tensor(np.ones((2, 1, 8, 8), np.float32))), [0, 1])
    loss.backward()
    assert loss.data.dtype == np.float32
    assert all(p.grad.dtype == np.float32 for p in model.parameters())


def test_library_imports_only_numpy():
    for path in pathlib.Path(avalanche.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert all(a.name == "numpy" for a in node.names), path
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 1, path
