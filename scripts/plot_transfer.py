"""Render the manuscript figure from the published paired estimates."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
summary = json.loads((ROOT / 'experiments/tatar_lora/results/summary.json').read_text())
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.15), sharey=True, layout="constrained")
for ax, lang, title, ticks in zip(
    axes, ("tat_Cyrl", "rus_Cyrl"), ("Татарский язык", "Русский язык"),
    ([-40, -30, -20, -10, 0], [-12, -9, -6, -3, 0, 3])
):
    ax.axvline(0, color="#424b55", linewidth=1)
    if lang == "rus_Cyrl":
        ax.axvline(-100 * summary["configuration"]["ru_margin"], color="#98452b", ls="--")
    for y, name in enumerate(("all", "upper", "lower")):
        row = summary["conditions"][name]
        key = lang + "_delta_f1"
        mean = 100 * row[key]
        lo, hi = (100 * x for x in row[key + "_interval95"])
        ax.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt="o", color="#174e69", capsize=4)
    ax.set(ylim=(-0.5, 2.5), xticks=ticks, yticks=[0, 1, 2],
           yticklabels=["Все блоки", "Верхние", "Нижние"], xlabel="Изменение средней F-меры, п. п.")
    ax.set_title(title, fontsize=11)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace("-", "−").replace(".", ",")))
    ax.grid(axis="x", alpha=.18)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
fig.savefig(ROOT / "figures/ru-tatar-effect.png", dpi=350)
