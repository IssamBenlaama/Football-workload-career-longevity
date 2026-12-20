from pathlib import Path
import re
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D


BASE = Path(r"C:\Users\IB\Desktop\Workload")
DATA_DIR = BASE / "Premier League"
OUT = BASE / "Charts"
BIG_SIX = {
    "arsenal",
    "chelsea",
    "liverpool",
    "manchestercity",
    "manchesterutd",
    "manchesterunited",
    "tottenham",
}

BG = "#101827"
PANEL = "#111b2b"
INK = "#f5f7fb"
MUTED = "#9ba8b8"
GRID = "#263449"
TEAL = "#45c4d2"
GOLD = "#ffd166"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "savefig.facecolor": BG,
})


def normalize(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]", "", text.casefold())


rows = []
for path in sorted(DATA_DIR.glob("*.html")):
    if not re.match(r"^\d{4}-\d{4} ", path.name):
        continue
    text = path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r'<table\b[^>]*\bid="stats_playing_time"[^>]*>', text)
    if not match:
        continue
    end = text.find("</table>", match.end())
    table = BeautifulSoup(text[match.start():end + 8], "lxml").table
    if table is None:
        continue

    for tr in table.select("tbody tr"):
        cells = {
            key: tr.find(attrs={"data-stat": key})
            for key in ("player", "age", "position", "team", "minutes")
        }
        if any(cell is None for cell in cells.values()):
            continue

        position = cells["position"].get_text(" ", strip=True).split(",")[0].strip()
        team = normalize(cells["team"].get_text(" ", strip=True))
        if position in ("GK", "DF") or not any(alias in team for alias in BIG_SIX):
            continue

        try:
            age = int(cells["age"].get_text(" ", strip=True).split("-")[0])
            minute_text = cells["minutes"].get_text(" ", strip=True).replace(",", "")
            minutes = int(minute_text) if minute_text else 0
        except ValueError:
            continue

        if age <= 25 and minutes > 0:
            player = cells["player"].get_text(" ", strip=True)
            rows.append({
                "player_key": normalize(player),
                "player": player,
                "minutes": minutes,
            })

season_totals = pd.DataFrame(rows)
totals = (
    season_totals.groupby(["player_key", "player"], as_index=False)["minutes"]
    .sum()
    .nlargest(15, "minutes")
    .sort_values("minutes", ascending=False)
    .reset_index(drop=True)
)

fig, ax = plt.subplots(figsize=(13, 9))
y = np.arange(len(totals))
colors = [GOLD if player == "Raheem Sterling" else TEAL for player in totals["player"]]
sizes = [125 if player == "Raheem Sterling" else 85 for player in totals["player"]]
ax.scatter(totals["minutes"], y, c=colors, s=sizes, zorder=3)

for i, row in totals.iterrows():
    is_highlight = row["player"] == "Raheem Sterling"
    ax.text(
        row["minutes"] + 220, i, f"{row['minutes']:,.0f}",
        va="center", color=GOLD if is_highlight else INK,
        fontsize=9, fontweight="bold" if is_highlight else "normal",
    )

ax.set_yticks(y, labels=totals["player"])
ax.invert_yaxis()
ax.set_xlim(0, totals["minutes"].max() + 2200)
ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value):,}"))
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0, pad=8)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)

ax.set_xlabel(
    "Minutes played at FBref season age 25 or younger",
    color=MUTED, fontsize=10, fontweight="bold", labelpad=10,
)
fig.text(
    0.25, 0.97, "The most minutes before 26",
    fontsize=20, fontweight="bold", color=INK, ha="left", va="top",
)
fig.text(
    0.25, 0.93, "Premier League | Big Six clubs | top 15 attackers & midfielders",
    fontsize=10, color=MUTED, ha="left", va="top",
)
fig.text(
    0.25, 0.025,
    "Goalkeepers & defenders excluded | FBref season ages | seasons 1999-2000 through 2025-2026",
    fontsize=8, color=MUTED, ha="left", va="bottom",
)

fig.subplots_adjust(left=0.25, right=0.95, top=0.88, bottom=0.17)
output_path = OUT / "premier-league-big-six-top-15-scatter.png"
fig.savefig(output_path, dpi=190, bbox_inches="tight")
plt.close(fig)
print(output_path)

# Ranked scatter: rank is on x, minutes on y, with names as tick labels.
rank = np.arange(1, len(totals) + 1)
fig, ax = plt.subplots(figsize=(15, 9))
colors = [GOLD if player == "Raheem Sterling" else TEAL for player in totals["player"]]
ax.scatter(rank, totals["minutes"], c=colors, s=90, zorder=3)
for x, (_, row) in zip(rank, totals.iterrows()):
    ax.annotate(
        f"{row['minutes']:,.0f}", (x, row["minutes"]),
        xytext=(0, 9), textcoords="offset points", ha="center",
        color=GOLD if row["player"] == "Raheem Sterling" else INK,
        fontsize=8, fontweight="bold" if row["player"] == "Raheem Sterling" else "normal",
    )
ax.set_xticks(rank, labels=totals["player"], rotation=58, ha="right")
ax.set_xlim(0.5, len(totals) + 0.5)
ax.set_ylim(0, totals["minutes"].max() + 2800)
ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value):,}"))
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0, pad=8)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.set_xlabel("Player ranking (1 = most minutes)", color=MUTED, fontweight="bold", labelpad=12)
ax.set_ylabel("Minutes before age 26", color=MUTED, fontweight="bold")
fig.text(0.09, 0.97, "Big Six leaders by rank", fontsize=20, fontweight="bold",
         color=INK, ha="left", va="top")
fig.text(0.09, 0.93, "Ranked scatter | point height shows under-26 minutes",
         fontsize=10, color=MUTED, ha="left", va="top")
fig.text(0.09, 0.025, "Goalkeepers & defenders excluded | FBref season ages | seasons 1999-2000 through 2025-2026",
         fontsize=8, color=MUTED, ha="left", va="bottom")
fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.34)
output_path = OUT / "premier-league-big-six-top-15-rank-scatter.png"
fig.savefig(output_path, dpi=190, bbox_inches="tight")
plt.close(fig)
print(output_path)

# Lollipop chart: thin stems show the zero-based distance to each player's total.
fig, ax = plt.subplots(figsize=(13, 9))
y = np.arange(len(totals))
colors = [GOLD if player == "Raheem Sterling" else TEAL for player in totals["player"]]
ax.hlines(y, 0, totals["minutes"], color=colors, linewidth=2.4, alpha=0.72, zorder=2)
ax.scatter(totals["minutes"], y, c=colors, s=105, zorder=3)
for i, row in totals.iterrows():
    is_highlight = row["player"] == "Raheem Sterling"
    ax.text(
        row["minutes"] + 220, i, f"{row['minutes']:,.0f}",
        va="center", color=GOLD if is_highlight else INK,
        fontsize=9, fontweight="bold" if is_highlight else "normal",
    )
ax.set_yticks(y, labels=totals["player"])
ax.invert_yaxis()
ax.set_xlim(0, totals["minutes"].max() + 2200)
ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value):,}"))
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0, pad=8)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.set_xlabel("Minutes played at FBref season age 25 or younger",
              color=MUTED, fontsize=10, fontweight="bold", labelpad=10)
fig.text(0.25, 0.97, "Big Six leaders | lollipop view", fontsize=20,
         fontweight="bold", color=INK, ha="left", va="top")
fig.text(0.25, 0.93, "Stem length starts at zero; dots mark each player's total",
         fontsize=10, color=MUTED, ha="left", va="top")
fig.text(0.25, 0.025, "Top 15 attackers & midfielders | goalkeepers & defenders excluded | seasons 1999-2000 through 2025-2026",
         fontsize=8, color=MUTED, ha="left", va="bottom")
fig.subplots_adjust(left=0.25, right=0.95, top=0.88, bottom=0.17)
output_path = OUT / "premier-league-big-six-top-15-lollipop.png"
fig.savefig(output_path, dpi=190, bbox_inches="tight")
fig.savefig(OUT / "premier-league-big-six-top-50.png", dpi=190, bbox_inches="tight")
plt.close(fig)
print(output_path)

# Bubble chart: marker area also scales with minutes; use the labels for exact values.
minute_range = totals["minutes"].max() - totals["minutes"].min()
bubble_sizes = 70 + (totals["minutes"] - totals["minutes"].min()) / minute_range * 300
colors = [GOLD if player == "Raheem Sterling" else TEAL for player in totals["player"]]
fig, ax = plt.subplots(figsize=(13, 9))
y = np.arange(len(totals))
ax.scatter(
    totals["minutes"], y, s=bubble_sizes, c=colors, alpha=0.82,
    edgecolors=BG, linewidths=1.2, zorder=3,
)
for i, row in totals.iterrows():
    is_highlight = row["player"] == "Raheem Sterling"
    ax.text(
        row["minutes"] + 260, i, f"{row['minutes']:,.0f}",
        va="center", color=GOLD if is_highlight else INK,
        fontsize=9, fontweight="bold" if is_highlight else "normal",
    )
ax.set_yticks(y, labels=totals["player"])
ax.invert_yaxis()
ax.set_xlim(0, totals["minutes"].max() + 2300)
ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value):,}"))
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0, pad=8)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.set_xlabel("Minutes played at FBref season age 25 or younger",
              color=MUTED, fontsize=10, fontweight="bold", labelpad=10)
legend_handles = [
    Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=TEAL,
           markeredgecolor="none", markersize=8, label="Lower total"),
    Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=TEAL,
           markeredgecolor="none", markersize=17, label="Higher total"),
]
ax.legend(handles=legend_handles, frameon=False, labelcolor=MUTED,
          fontsize=8, loc="upper left", title="Bubble size", title_fontsize=8)
fig.text(0.25, 0.97, "Big Six leaders | bubble view", fontsize=20,
         fontweight="bold", color=INK, ha="left", va="top")
fig.text(0.25, 0.93, "Dot position and bubble area both encode minutes",
         fontsize=10, color=MUTED, ha="left", va="top")
fig.text(0.25, 0.025, "Top 15 attackers & midfielders | goalkeepers & defenders excluded | seasons 1999-2000 through 2025-2026",
         fontsize=8, color=MUTED, ha="left", va="bottom")
fig.subplots_adjust(left=0.25, right=0.95, top=0.88, bottom=0.17)
output_path = OUT / "premier-league-big-six-top-15-bubble.png"
fig.savefig(output_path, dpi=190, bbox_inches="tight")
plt.close(fig)
print(output_path)
