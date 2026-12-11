"""Plot paired held-out comparisons. Requires matplotlib."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from compare_lm_large import MODELS, read


def plot(summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), sharey=True)
    fig.subplots_adjust(left=.105, right=.97, bottom=.19, top=.73, wspace=.10)
    ink = "#16324a"
    colors = [ink, "#d0652e", "#087d77"]
    labels = ["Dense", "32 типа", "8 типов"]
    fig.text(.045, .91, "Ошибка на валидации, бит на байт", weight="bold", fontsize=15, color=ink)
    fig.text(.045, .835, "Меньше — лучше. Каждая точка соответствует одному запуску.",
             color="#455a6e", fontsize=11)
    for ax, title, equal_time in zip(axes, ("Одинаковое число токенов", "Одинаковое время"), (False, True)):
        ax.set_title(title, loc="left", fontsize=12, color=ink, weight="semibold", pad=9)
        for i, (seed, run) in enumerate(summary["runs"].items()):
            values = [(run[m]["matched_time"] if equal_time else run[m])["val_bpb"] for m in MODELS]
            ax.plot([i - .16, i, i + .16], values, color="#bac7ce", lw=1.2, zorder=1)
            for j, value in enumerate(values):
                ax.scatter(i + (j - 1) * .16, value, s=67, color=colors[j], zorder=2,
                           marker=["o", "s", "D"][j], label=labels[j] if not i else None)
        ax.set_xticks(range(len(summary["runs"])), [f"Seed {s}" for s in summary["runs"]])
        ax.set_xlim(-.45, len(summary["runs"]) - .55)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.2f}".replace(".", ",")))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3ebef")
        ax.set_facecolor("#f6f9fa")
        ax.tick_params(length=0, colors=ink, pad=7)
        ax.spines[:].set_visible(False)
        ax.margins(y=.12)
    axes[0].legend(loc="upper left", frameon=False, labelcolor=ink, fontsize=10)
    fig.savefig(output, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    root = Path("results/lm_large")
    plot(read(root / "summary.json"), root / "validation.png")
