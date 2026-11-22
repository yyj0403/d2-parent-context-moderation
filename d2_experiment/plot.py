"""Plot the two Gold development comparisons used in the D2 report."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    results = Path(__file__).resolve().parent / "results"
    result = json.loads((results / "qwen_development.json").read_text(encoding="utf-8"))
    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#182438",
        "xtick.color": "#32455f",
        "ytick.color": "#32455f",
    })
    figure, panels = plt.subplots(1, 2, figsize=(11.8, 4.15), layout="constrained")
    strata, budget_plot = panels
    x = np.arange(4)
    for event, color, offset, label in (
        ("repair", "#18747c", -.16, "Repairs"),
        ("regression", "#b35335", .16, "New errors"),
    ):
        rates = [100 * level[event] / level["n"] for level in result["by_confidence"]]
        limits = np.array([band[event] for band in result["bootstrap"]["confidence_measurement"]])
        strata.bar(x + offset, rates, .3, color=color, label=label)
        strata.errorbar(
            x + offset, rates, yerr=np.abs(limits.T - rates), color="#26374e",
            linewidth=1.1, capsize=3, fmt="none",
        )
    strata.set(
        title="Error transitions by first-pass confidence",
        ylabel="Events per 100 in group",
        xticks=x,
        xticklabels=("Lowest", "Lower–mid", "Upper–mid", "Highest"),
    )
    strata.set_ylim(bottom=0)
    strata.legend(frameon=False, loc="upper right")
    selected = sorted(float(value) for value in result["budgets"] if float(value) <= .5)
    for key, color, marker, label in (
        ("low", "#18747c", "o", "Lowest confidence first"),
        ("repair", "#936513", "^", "Predicted repair"),
        ("net", "#7757a8", "s", "Predicted net gain"),
    ):
        costs = [result["budgets"][str(b)]["strategies"][key]["per100"] for b in selected]
        budget_plot.plot(np.array(selected) * 100, costs, color=color, marker=marker, label=label)
    budget_plot.axvline(25, color="#acb5c3", linestyle=":", zorder=0)
    budget_plot.axhline(0, color="#acb5c3", linewidth=.9, zorder=0)
    budget_plot.set(
        title="Fixed-budget policy comparison",
        xlabel="Share rechecked with parent (%)",
        ylabel="Net corrections per 100 targets",
        xlim=(-1, 51),
    )
    budget_plot.legend(frameon=False, loc="best", fontsize=9.7)
    for panel in panels:
        panel.set_axisbelow(True)
        panel.grid(axis="y", color="#e2e7ed", linewidth=.7)
    figure.savefig(results / "qwen_gold_development.png", dpi=190, facecolor="white")


if __name__ == "__main__":
    main()
