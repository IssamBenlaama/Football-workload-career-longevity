from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter


BASE = Path(r"C:\Users\IB\Desktop\Workload")
OUT = BASE / "Charts"
COHORT_PATH = OUT / "complete_cohort_minutes_ages16_22.csv"
SUMMARY_PATH = OUT / "minutes_ages16_22_distribution_summary.csv"

BG = "#101827"
PANEL = "#111b2b"
WHITE = "#f5f7fb"
MUTED = "#9ba8b8"
GRID = "#263449"
GOLD = "#ffd166"
CYAN = "#45c4d2"
CORAL = "#f28a67"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "savefig.facecolor": BG,
})


def minutes_formatter(value, _):
    return f"{int(value):,}"


def style_axes(ax):
    ax.grid(color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, pad=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)


cohort = pd.read_csv(COHORT_PATH).sort_values("minutes_16_22")
summary = pd.read_csv(SUMMARY_PATH).set_index("metric")["minutes"]
values = cohort["minutes_16_22"].to_numpy()
n = len(values)
saka_minutes = int(cohort.loc[cohort["player"].eq("Bukayo Saka"), "minutes_16_22"].iloc[0])
saka_percentile = (
    cohort["minutes_16_22"].lt(saka_minutes).sum()
    + 0.5 * cohort["minutes_16_22"].eq(saka_minutes).sum()
) / n * 100
p90 = float(summary.loc["P90 heavy-load threshold"])

# Empirical cumulative distribution: each point shows the share of players
# with workload less than or equal to that value.
ecdf_y = np.arange(1, n + 1) / n * 100
fig, ax = plt.subplots(figsize=(11, 7.5))
ax.step(values, ecdf_y, where="post", color=CYAN, linewidth=2.2)
ax.scatter([saka_minutes], [saka_percentile], color=GOLD, s=90,
           edgecolor=BG, linewidth=1.2, zorder=5)
ax.axvline(p90, color=CORAL, linestyle="--", linewidth=1.8)
ax.axhline(90, color=CORAL, linestyle=":", linewidth=1.1, alpha=.8)
ax.annotate(
    f"Saka: {saka_minutes:,} min\n{ saka_percentile:.2f}th percentile",
    (saka_minutes, saka_percentile), xytext=(-175, -58),
    textcoords="offset points", color=GOLD, fontsize=9,
    arrowprops={"arrowstyle": "->", "color": GOLD, "lw": 1.1},
)
ax.annotate(
    f"P90 threshold: {p90:,.0f} min",
    (p90, 90), xytext=(12, -32), textcoords="offset points",
    color=CORAL, fontsize=8.5,
)
ax.set_xscale("log")
ax.set_ylim(0, 102)
ax.set_xlabel("Cumulative minutes from age 16 through 22", color=MUTED,
              fontsize=9, fontweight="bold", labelpad=10)
ax.set_ylabel("Players at or below this workload (%)", color=MUTED)
ax.xaxis.set_major_formatter(FuncFormatter(minutes_formatter))
ax.set_title("Empirical Cumulative Workload Curve (Ages 16–22)", loc="left",
             fontsize=17, fontweight="bold", color=WHITE, pad=20)
ax.text(0, 1.03, f"Empirical percentile curve | n={n:,} | logarithmic minutes axis",
        transform=ax.transAxes, fontsize=9, color=MUTED)
style_axes(ax)
fig.subplots_adjust(left=.10, right=.97, top=.84, bottom=.16)
fig.savefig(OUT / "minutes-ages16-22-ecdf-saka.png", dpi=190, bbox_inches="tight")
plt.close(fig)

# Top 20 leaders, with the cohort-wide P90 threshold shown for context.
top = cohort.sort_values("minutes_16_22", ascending=False).head(20).copy()
top = top.sort_values("minutes_16_22", ascending=True)
fig, ax = plt.subplots(figsize=(11, 8))
bar_colors = [GOLD if name == "Bukayo Saka" else CYAN for name in top["player"]]
ax.barh(top["player"], top["minutes_16_22"], color=bar_colors, height=.68)
ax.axvline(p90, color=CORAL, linestyle="--", linewidth=1.8,
           label=f"P90 heavy-load threshold: {p90:,.0f}")
for y, (_, row) in enumerate(top.iterrows()):
    color = GOLD if row["player"] == "Bukayo Saka" else WHITE
    weight = "bold" if row["player"] == "Bukayo Saka" else "normal"
    ax.text(row["minutes_16_22"] + 180, y, f"{row['minutes_16_22']:,.0f}",
            va="center", color=color, fontsize=8.5, fontweight=weight)
ax.set_xlim(0, saka_minutes * 1.18)
ax.set_xlabel("Cumulative minutes from age 16 through 22", color=MUTED,
              fontsize=9, fontweight="bold", labelpad=10)
ax.set_title("Top early workloads in the complete cohort", loc="left",
             fontsize=17, fontweight="bold", color=WHITE, pad=20)
ax.text(0, 1.03, f"Top 20 of {n:,} players | top-1% outlier highlighted | P90 is the top-decile cutoff",
        transform=ax.transAxes, fontsize=9, color=MUTED)
ax.legend(frameon=False, labelcolor=CORAL, fontsize=8, loc="lower right")
style_axes(ax)
fig.subplots_adjust(left=.28, right=.96, top=.84, bottom=.13)
fig.savefig(OUT / "minutes-ages16-22-top20-p90.png", dpi=190, bbox_inches="tight")
plt.close(fig)

print(OUT / "minutes-ages16-22-ecdf-saka.png")
print(OUT / "minutes-ages16-22-top20-p90.png")
