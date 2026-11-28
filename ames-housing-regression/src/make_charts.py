"""README charts from the files in outputs/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from evaluate import OUT

SURFACE, INK, INK_2, INK_3 = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, BLUE, AMBER = "#e1e0d9", "#c3c2b7", "#2a78d6", "#b7791f"
plt.rcParams["font.family"] = "DejaVu Sans"
dollars = FuncFormatter(lambda v, _: f"${v / 1000:,.0f}K")


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(BASELINE)
    ax.tick_params(colors=INK_3, labelsize=9)
    ax.set_title(title, fontsize=13, color=INK, fontweight="bold", loc="left", pad=14)


def errors():
    r = pd.read_csv(OUT / "cv_results.csv")
    keep = {"Median price for every house (baseline)": "Median price\nfor every house",
            "Living area only (baseline)": "Living area\nonly",
            "Plus sale condition (final model)": "Final model"}
    r = r[r["model"].isin(keep)].set_index("model").loc[list(keep)]
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    colors = [AMBER, AMBER, BLUE]
    bars = ax.bar(range(3), r["mean_abs_error_usd"], color=colors, width=0.55, zorder=3)
    for b, (_, row) in zip(bars, r.iterrows()):
        ax.text(b.get_x() + b.get_width() / 2, row["mean_abs_error_usd"] + 1200,
                f"${row['mean_abs_error_usd']:,.0f}\n({row['median_abs_pct_error']:.1f}% typical miss)",
                ha="center", va="bottom", fontsize=9, color=INK_2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(keep.values(), fontsize=10, color=INK)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_formatter(dollars)
    ax.set_ylim(0, r["mean_abs_error_usd"].max() * 1.3)
    ax.set_ylabel("Average error per house", fontsize=10, color=INK_2)
    style(ax, "Cross-validated pricing error: final model vs. simple baselines")
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "error_vs_baselines.png", facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def scatter():
    p = pd.read_csv(OUT / "cv_predictions.csv")
    pred = p["Plus sale condition (final model)"]
    fig, ax = plt.subplots(figsize=(7, 6.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, zorder=0)
    lo, hi = 30000, 650000
    ax.plot([lo, hi], [lo, hi], color=INK_3, linewidth=1, linestyle="--", zorder=2)
    ax.text(hi * 0.97, hi * 0.9, "Perfect prediction", ha="right", fontsize=8.5, color=INK_2, rotation=0)
    ax.scatter(p["actual"], pred, s=9, color=BLUE, alpha=0.45, linewidths=0, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.xaxis.set_major_formatter(dollars)
    ax.yaxis.set_major_formatter(dollars)
    ax.set_xlabel("Actual sale price", fontsize=10, color=INK_2)
    ax.set_ylabel("Predicted price (house not seen in training)", fontsize=10, color=INK_2)
    style(ax, "Predicted vs. actual price, 1,456 houses")
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "predicted_vs_actual.png", facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    (OUT / "figures").mkdir(exist_ok=True)
    errors()
    scatter()
    print("Saved charts to outputs/figures/")
