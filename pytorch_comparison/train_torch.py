# usage: python pytorch_comparison/train_torch.py mnist
#        python pytorch_comparison/train_torch.py fashion
# uses the settings of the latest avalanche mnist/fashion run appropriately so always run normal once before running this for comparison 
import json
import pathlib
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
import fashion
import mnist
from plot_mnist import plot

if len(sys.argv) != 2 or sys.argv[1] not in ("mnist", "fashion"):
    sys.exit("usage: python pytorch_comparison/train_torch.py mnist|fashion")
task = sys.argv[1]
data = {"mnist": mnist, "fashion": fashion}[task]

# use the settings of the newest avalanche run, so both sides always match
prefix = {"mnist": "run_", "fashion": "fashion_"}[task]
runs = sorted(path.parent for path in mnist.RESULTS.glob(prefix + "*/history.json"))
if not runs:
    sys.exit(f"Run this first: python examples/train_{task}.py")
base = json.loads((runs[-1] / "history.json").read_text())
settings = base["settings"]
epochs, batch_size, lr = settings["epochs"], settings["batch size"], settings["learning rate"]


def build_mlp(sizes):
    layers = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(n_in, n_out), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


def build_cnn(filters, hidden):
    layers = []
    channels, side = 1, 28
    for n in filters:
        layers += [nn.Conv2d(channels, n, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
        channels, side = n, side // 2
    layers += [nn.Flatten(), nn.Linear(channels * side * side, hidden), nn.ReLU(), nn.Linear(hidden, 10)]
    return nn.Sequential(*layers)


def evaluate(model, x, y, batch=500):
    loss = correct = 0
    with torch.no_grad():
        for i in range(0, len(x), batch):
            labels = y[i:i + batch]
            scores = model(x[i:i + batch])
            loss += cross_entropy(scores, labels).item() * len(labels)
            correct += (scores.argmax(1) == labels).sum().item()
    return loss / len(x), correct / len(x)


# same seed and same order of rng calls as the avalanche script,
# so the split, starting weights and batches are identical
rng = np.random.default_rng(settings["seed"])
x, y = data.load("train")
order = rng.permutation(len(x))
x, y = torch.from_numpy(x[order]), torch.from_numpy(y[order])
x_val, y_val = x[:5000], y[:5000]
x, y = x[5000:], y[5000:]
x_check, y_check = (x, y) if task == "mnist" else (x[:5000], y[:5000])

if task == "mnist":
    ours = mnist.build_model(settings["layers"], rng)
    model = build_mlp(settings["layers"])
else:
    ours = fashion.build_model(settings["filters"], settings["hidden"], rng)
    model = build_cnn(settings["filters"], settings["hidden"])
with torch.no_grad():
    for p, q in zip(model.parameters(), ours.parameters()):
        w = q.data.T if q.data.ndim == 2 else q.data  # Linear weights are transposed in torch
        p.copy_(torch.from_numpy(w.copy()))

if settings["optimizer"] == "adam":
    opt = torch.optim.Adam(model.parameters(), lr=lr)
else:
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=settings["momentum"])
print(f"PyTorch {torch.__version__} on CPU, settings from {runs[-1].name}")
print(settings)

history = {"model": base.get("model", "MNIST MLP") + " (PyTorch)", "settings": settings,
           "avalanche_run": runs[-1].name,
           "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_score = None
start = time.time()

for epoch in range(1, epochs + 1):
    opt.param_groups[0]["lr"] = lr * (1 - (epoch - 1) / epochs)

    order = torch.from_numpy(rng.permutation(len(x)))
    for i in range(0, len(x), batch_size):
        batch = order[i:i + batch_size]
        loss = cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()

    train_loss, train_acc = evaluate(model, x_check, y_check)
    val_loss, val_acc = evaluate(model, x_val, y_val)
    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)
    print(f"epoch {epoch:2d}  train loss {train_loss:.4f}  val loss {val_loss:.4f}  "
          f"val accuracy {val_acc:.2%}  ({time.time() - start:.1f}s)", flush=True)

    score = (val_acc, -val_loss)
    if best_score is None or score > best_score:
        best_score = score
        best_weights = {name: w.clone() for name, w in model.state_dict().items()}
        history["best_epoch"] = epoch

history["seconds"] = time.time() - start

model.load_state_dict(best_weights)
x_test, y_test = data.load("t10k")
_, history["test_acc"] = evaluate(model, torch.from_numpy(x_test), torch.from_numpy(y_test))

folder = mnist.RESULTS / time.strftime(f"torch_{task}_%Y-%m-%d_%H-%M-%S")
folder.mkdir(parents=True)
(folder / "history.json").write_text(json.dumps(history, indent=2))
plot(folder)

print(f"\nBest epoch:     {history['best_epoch']} (val accuracy {best_score[0]:.2%})")
print(f"Test accuracy:  {history['test_acc']:.2%}")
print(f"Training time:  {history['seconds']:.1f}s ({history['seconds'] / epochs:.2f}s per epoch)")
print(f"Saved to results/{folder.name}")
