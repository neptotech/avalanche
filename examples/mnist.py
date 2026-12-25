import gzip
import pathlib
import urllib.request

import numpy as np

from avalanche import Linear, ReLU, Sequential, Tensor, cross_entropy

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"


def read(url, folder, name, header):
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        print("Downloading", name)
        path.write_bytes(urllib.request.urlopen(url + name).read())
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


def load(split):
    """split is "train" or "t10k" (the test set)."""
    images = read(URL, DATA, f"{split}-images-idx3-ubyte.gz", 16).reshape(-1, 784)
    labels = read(URL, DATA, f"{split}-labels-idx1-ubyte.gz", 8)
    return images.astype(np.float32) / 255, labels.astype(np.int64)


def build_model(sizes, rng=None):
    layers = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        layers += [Linear(n_in, n_out, rng), ReLU()]
    return Sequential(*layers[:-1])


def evaluate(model, x, y, batch=500):
    """Returns (loss, accuracy)."""
    loss = correct = 0
    for i in range(0, len(x), batch):
        labels = y[i:i + batch]
        scores = model(Tensor(x[i:i + batch]))
        loss += float(cross_entropy(scores, labels).data) * len(labels)
        correct += int((scores.data.argmax(axis=1) == labels).sum())
    return loss / len(x), correct / len(x)
