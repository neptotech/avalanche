import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from avalanche import Adam, SGD, Tensor, cross_entropy
from fashion import build_model, load
from mnist import RESULTS, evaluate
from plot_mnist import plot

OPTIMIZER = "adam"  # or "sgd"
EPOCHS = 10
BATCH = 64
FILTERS = [24,56]
HIDDEN = 156
LR = {"adam": 0.001, "sgd": 0.05}[OPTIMIZER]
MOMENTUM = 0.9  # sgd only
SEED = 0

settings = {
    "optimizer": OPTIMIZER,
    "learning rate": LR,
    "epochs": EPOCHS,
    "batch size": BATCH,
    "filters": FILTERS,
    "hidden": HIDDEN,
    "seed": SEED,
}
if OPTIMIZER == "sgd":
    settings["momentum"] = MOMENTUM

folder = RESULTS / (time.strftime("fashion_%Y-%m-%d_%H-%M-%S_") + OPTIMIZER)
rng = np.random.default_rng(SEED)

# keep 5000 training images for validation, the test set is only used at the end
x, y = load("train")
order = rng.permutation(len(x))
x_val, y_val = x[order[:5000]], y[order[:5000]]
x, y = x[order[5000:]], y[order[5000:]]
x_check, y_check = x[:5000], y[:5000]  # full training set is too slow to check every epoch

model = build_model(FILTERS, HIDDEN, rng)
if OPTIMIZER == "adam":
    opt = Adam(model.parameters(), lr=LR)
else:
    opt = SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
print("Training with", settings)

history = {"model": "Fashion-MNIST CNN", "settings": settings,
           "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_score = None
start = time.time()

for epoch in range(1, EPOCHS + 1):
    opt.lr = LR * (1 - (epoch - 1) / EPOCHS)

    order = rng.permutation(len(x))
    for i in range(0, len(x), BATCH):
        batch = order[i:i + BATCH]
        loss = cross_entropy(model(Tensor(x[batch])), y[batch])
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

    # best val accuracy wins, lower val loss breaks ties
    score = (val_acc, -val_loss)
    if best_score is None or score > best_score:
        best_score = score
        best_weights = [p.data.copy() for p in model.parameters()]
        history["best_epoch"] = epoch

history["seconds"] = time.time() - start

for p, weights in zip(model.parameters(), best_weights):
    p.data = weights
_, history["test_acc"] = evaluate(model, *load("t10k"))

folder.mkdir(parents=True)
np.savez(folder / "best_model.npz", *best_weights)
(folder / "history.json").write_text(json.dumps(history, indent=2))
plot(folder)

print(f"\nBest epoch:     {history['best_epoch']} (val accuracy {best_score[0]:.2%})")
print(f"Test accuracy:  {history['test_acc']:.2%}")
print(f"Training time:  {history['seconds']:.1f}s ({history['seconds'] / EPOCHS:.2f}s per epoch)")
print(f"Saved to results/{folder.name}")
