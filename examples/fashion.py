import numpy as np

from avalanche import Conv2D, Flatten, Linear, MaxPool2D, ReLU, Sequential
from mnist import DATA, read

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
NAMES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
         "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def load(split):
    # same file names as MNIST, so they need their own folder
    folder = DATA / "fashion"
    images = read(URL, folder, f"{split}-images-idx3-ubyte.gz", 16).reshape(-1, 1, 28, 28)
    labels = read(URL, folder, f"{split}-labels-idx1-ubyte.gz", 8)
    return images.astype(np.float32) / 255, labels.astype(np.int64)


def build_model(filters, hidden, rng=None):
    layers = []
    channels, side = 1, 28
    for n in filters:
        layers += [Conv2D(channels, n, size=3, pad=1, rng=rng), ReLU(), MaxPool2D(2)]
        channels, side = n, side // 2
    layers += [Flatten(), Linear(channels * side * side, hidden, rng), ReLU(), Linear(hidden, 10, rng)]
    return Sequential(*layers)
