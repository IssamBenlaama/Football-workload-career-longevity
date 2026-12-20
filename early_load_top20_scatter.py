from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D


BASE = Path(r"C:\Users\IB\Desktop\Workload")
OUT = BASE / "Charts"
DATA_PATH = OUT / "early_minutes_tidy.csv"

BG = "#101827"
PANEL = "#111b2b"
WHITE = "#f5f7fb"
MUTED = "#9ba8b8"
GRID = "#263449"
GOLD = "#ffd166"
COLORS = {
    "Premier League": "#45c4d2",
    "La Liga": "#f28a67",
    "Bundesliga": "#55c6a9",
    "Serie A": "#71a7ff",
    "Ligue 1": "#d88cff",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "savefig.facecolor": BG,
})

df = pd.read_csv(DATA_PATH)
early = df[df["age"].between(16, 22)]
by_league = early.groupby(
    ["player_key", "player", "league"], as_index=False
)["minutes"].sum()
totals = by_league.groupby(
    ["player_key", "player"], as_index=False
)["minutes"].sum()
top = totals.nlargest(20, "minutes").copy()
dominant_leagues = (
    by_league.sort_values(["minutes", "league"], ascending=[False, True])
    .drop_duplicates("player_key")
    [["player_key", "league"]]
)
top = top.merge(dominant_leagues, on="player_key", validate="one_to_one")
top = top.sort_values("minutes", ascending=False).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(13, 9))
y = np.arange(len(top))
facecolors = [COLORS[league] for league in top["league"]]
edgecolors = [GOLD if player == "Bukayo Saka" else PANEL for player in top["player"]]
line_widths = [2.4 if player == "Bukayo Saka" else 0.8 for player in top["player"]]
sizes = [125 if player == "Bukayo Saka" else 82 for player in top["player"]]

ax.scatter(
    top["minutes"], y, s=sizes, c=facecolors, edgecolors=edgecolors,
    linewidths=line_widths, zorder=3,
)
for i, row in top.iterrows():
    label_color = GOLD if row["player"] == "Bukayo Saka" else WHITE
    weight = "bold" if row["player"] == "Bukayo Saka" else "normal"
    ax.text(
        row["minutes"] + 180, i, f"{row['minutes']:,.0f}",
        va="center", color=label_color, fontsize=9, fontweight=weight,
    )

ax.set_yticks(y, labels=top["player"])
ax.invert_yaxis()
ax.set_xlim(0, top["minutes"].max() + 1800)
ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value):,}"))
ax.grid(axis="x", color=GRID, linewidth=0.7)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0, pad=8)
ax.tick_params(axis="x", pad=8)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)

handles = [
    Line2D(
        [0], [0], marker="o", linestyle="none", markersize=8,
        markerfacecolor=color, markeredgecolor=color, label=league,
    )
    for league, color in COLORS.items()
    if league in set(top["league"])
]
ax.legend(
    handles=handles, frameon=False, labelcolor=WHITE, fontsize=8,
    loc="lower right", ncol=2,
)
ax.set_xlabel(
    "Cumulative minutes from age 16 through 22",
    color=MUTED, fontsize=10, fontweight="bold", labelpad=10,
)
fig.text(
    0.25, 0.97,
    "Most minutes from age 16 to before 23",
    fontsize=19, fontweight="bold", color=WHITE, ha="left", va="top",
)
fig.text(
    0.25, 0.93,
    "Five leagues | selected clubs | top 20 | dot color = league with most minutes",
    fontsize=9, color=MUTED, ha="left", va="top",
)
fig.text(
    0.25, 0.025,
    "FBref season ages 16-22 | goalkeepers and primary defenders excluded",
    fontsize=8, color=MUTED, ha="left", va="bottom",
)

fig.subplots_adjust(left=0.25, right=0.95, top=0.88, bottom=0.17)
output_path = OUT / "five-leagues-selected-clubs-most-minutes-age-16-to-22-scatter.png"
fig.savefig(output_path, dpi=190, bbox_inches="tight")
plt.close(fig)
print(output_path)
