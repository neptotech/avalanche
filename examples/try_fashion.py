# usage: python examples/try_fashion.py [run folder name]
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from avalanche import Tensor, softmax
from fashion import NAMES, build_model, load
from mnist import RESULTS, evaluate

runs = sorted(path.parent.name for path in RESULTS.glob("fashion_*/best_model.npz"))
if not runs:
    sys.exit("No trained model yet. Run this first: python examples/train_fashion.py")
run = sys.argv[1] if len(sys.argv) > 1 else runs[-1]
if run not in runs:
    sys.exit(f"No run called {run}. You have:\n" + "\n".join(runs))

history = json.loads((RESULTS / run / "history.json").read_text())
model = build_model(history["settings"]["filters"], history["settings"]["hidden"])
saved = np.load(RESULTS / run / "best_model.npz")
for p, name in zip(model.parameters(), saved.files):
    p.data = saved[name]

x, y = load("t10k")
print(f"Using {run}, best epoch {history['best_epoch']}")
print(f"Accuracy on all {len(x):,} test images: {evaluate(model, x, y)[1]:.2%}\n")

for i in np.random.default_rng().choice(len(x), 3, replace=False):
    for row in x[i][0]:
        print("".join(" .:*#"[int(v * 4.99)] * 2 for v in row))
    probs = softmax(model(Tensor(x[i:i + 1])).data)[0]
    print(f"Model says {NAMES[probs.argmax()]} ({probs.max():.1%} sure). Correct answer: {NAMES[y[i]]}\n")
