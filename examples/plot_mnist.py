# redraws curves.png for every run in results/
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"


def describe(settings):
    parts = []
    for name, value in settings.items():
        if name == "layers":
            value = "-".join(str(n) for n in value)
        parts.append(f"{name}: {value}")
    half = (len(parts) + 1) // 2
    return "  |  ".join(parts[:half]) + "\n" + "  |  ".join(parts[half:])


def plot(folder):
    h = json.loads((folder / "history.json").read_text())
    epochs = range(1, len(h["train_loss"]) + 1)
    best = h["best_epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
    for ax, key, title, scale, unit in [(axes[0], "loss", "Loss", 1, ""),
                                        (axes[1], "acc", "Accuracy (%)", 100, "%")]:
        train = [v * scale for v in h["train_" + key]]
        val = [v * scale for v in h["val_" + key]]
        digits = 4 if key == "loss" else 2
        ax.axvline(best, color="#999999", lw=1, ls="--", zorder=1)
        ax.plot(epochs, train, color="#257de0", lw=2, label="Training")
        ax.plot(epochs, val, color="#f47230", lw=2, label="Validation")
        ax.plot(best, val[best - 1], "o", color="#f47230", ms=9, mec="white", mew=2,
                label=f"Best epoch: {best} ({val[best - 1]:.{digits}f}{unit})")
        ax.set_title(title, loc="left", color="#191919")
        ax.set_xlabel("Epoch", color="#666666")
        ax.set_xlim(0.5, len(epochs) + 0.5)
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors="#666666", length=0)
        ax.spines[:].set_visible(False)
        ax.legend(frameon=False, labelcolor="#191919", fontsize=9, ncol=3,
                  loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.text(0.02, 0.97, f"{h.get('model', 'MNIST MLP')}: {h['test_acc']:.2%} test accuracy from epoch {best}, "
             f"trained in {h['seconds']:.0f}s", fontsize=14, va="top", color="#191919")
    fig.text(0.02, 0.91, describe(h["settings"]), fontsize=10, va="top", linespacing=1.5, color="#666666")
    fig.tight_layout(rect=(0, 0, 1, 0.83))
    fig.savefig(folder / "curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    folders = sorted(path.parent for path in RESULTS.glob("*/history.json"))
    if not folders:
        sys.exit("Nothing to plot yet. Run this first: python examples/train_mnist.py")
    for folder in folders:
        plot(folder)
        print("Saved", folder / "curves.png")
