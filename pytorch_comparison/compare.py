# prints avalanche vs pytorch for the newest runs and saves a plot of each pair
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"


def read(folder):
    return json.loads((folder / "history.json").read_text())


def plot(ours, theirs, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, label, scale in [(axes[0], "val_loss", "Validation loss", 1),
                                  (axes[1], "val_acc", "Validation accuracy (%)", 100)]:
        for h, name, color, style in [(ours, "Avalanche", "#257de0", "-"),
                                      (theirs, "PyTorch", "#f47230", "--")]:
            epochs = range(1, len(h[key]) + 1)
            ax.plot(epochs, [v * scale for v in h[key]], style, color=color, lw=2,
                    label=f"{name} ({h['seconds']:.0f}s)")
        ax.set_title(label, loc="left")
        ax.set_xlabel("Epoch")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


found = False
for task in ("mnist", "fashion"):
    runs = sorted(path.parent for path in RESULTS.glob(f"torch_{task}_*/history.json"))
    if not runs:
        print(f"No PyTorch run for {task}, run: python pytorch_comparison/train_torch.py {task}\n")
        continue
    found = True
    theirs = read(runs[-1])
    ours = read(RESULTS / theirs["avalanche_run"])
    title = ours.get("model", "MNIST MLP")

    print(title)
    print(f"{'':12}{'test acc':>10}{'time':>10}{'per epoch':>12}")
    for name, h in [("Avalanche", ours), ("PyTorch", theirs)]:
        per_epoch = h["seconds"] / h["settings"]["epochs"]
        print(f"{name:12}{h['test_acc']:>10.2%}{h['seconds']:>9.1f}s{per_epoch:>11.2f}s")
    print(f"accuracy difference: {(ours['test_acc'] - theirs['test_acc']) * 100:+.2f} points")
    print(f"Avalanche takes {ours['seconds'] / theirs['seconds']:.2f}x PyTorch's time\n")
    plot(ours, theirs, title, RESULTS / f"comparison_{task}.png")

if not found:
    sys.exit(1)
print("Plots saved as results/comparison_*.png")
