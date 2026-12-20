from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator


BASE = Path(r"C:\Users\IB\Desktop\Workload")
OUT = BASE / "Charts"
SOURCE = OUT / "early_minutes_tidy.csv"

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


def format_minutes(value, _):
    return f"{int(value):,}"


df = pd.read_csv(SOURCE)
age_window = df[df["age"].between(16, 22)]

# With continuous season files from 1999-2000 through 2025-2026, birth years
# 1983-2002 have a complete observed FBref age-16-to-22 window.
cohort = (
    age_window.groupby(["player_key", "player", "birth_year"], as_index=False)
    .agg(minutes_16_22=("minutes", "sum"))
)
cohort = cohort[
    cohort["minutes_16_22"].gt(0)
    & cohort["birth_year"].between(1983, 2002)
].copy()

cohort = cohort.sort_values("minutes_16_22", ascending=False).reset_index(drop=True)
n = len(cohort)
cohort["percentile"] = (
    cohort["minutes_16_22"].rank(method="average", pct=True) * 100
)
cohort["rank"] = np.arange(1, n + 1)
cohort.to_csv(OUT / "complete_cohort_minutes_ages16_22.csv", index=False)

percentiles = cohort["minutes_16_22"].quantile(
    [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
)
saka = cohort.loc[cohort["player"].eq("Bukayo Saka"), "minutes_16_22"]
if saka.empty:
    raise ValueError("Bukayo Saka is missing from the complete age-16-to-22 cohort")
saka_minutes = int(saka.iloc[0])
saka_percentile = (cohort["minutes_16_22"].lt(saka_minutes).sum() + 0.5 *
                   cohort["minutes_16_22"].eq(saka_minutes).sum()) / n * 100

summary = pd.DataFrame([
    {"metric": name, "minutes": value, "players": n}
    for name, value in [
        ("P10", percentiles.loc[0.10]),
        ("P25", percentiles.loc[0.25]),
        ("Median", percentiles.loc[0.50]),
        ("P75", percentiles.loc[0.75]),
        ("P90 heavy-load threshold", percentiles.loc[0.90]),
        ("P95", percentiles.loc[0.95]),
        ("P99", percentiles.loc[0.99]),
        ("Bukayo Saka", saka_minutes),
    ]
])
summary["saka_percentile"] = np.nan
summary.loc[summary["metric"].eq("Bukayo Saka"), "saka_percentile"] = saka_percentile
summary.to_csv(OUT / "minutes_ages16_22_distribution_summary.csv", index=False)

fig, ax = plt.subplots(figsize=(11, 7.5))
fig.subplots_adjust(left=0.09, right=0.98, top=0.84, bottom=0.19)
values = cohort["minutes_16_22"].to_numpy()
bins = np.geomspace(1, max(values) * 1.05, 32)
ax.hist(values, bins=bins, color=CYAN, alpha=0.88, edgecolor=PANEL, linewidth=0.7)
ax.set_xscale("log")

markers = [
    ("Median", percentiles.loc[0.50], WHITE, "--"),
    ("P90 heavy-load threshold", percentiles.loc[0.90], CORAL, "--"),
    ("Saka", saka_minutes, GOLD, "-"),
]
for label, value, color, linestyle in markers:
    ax.axvline(value, color=color, linestyle=linestyle, linewidth=2)

fig.text(0.07, 0.96, "Distribution of Early Top-Club Workloads (Ages 16–22)",
         fontsize=18, fontweight="bold", color=WHITE, ha="left", va="top")
fig.text(
    0.07, 0.91,
    f"Minutes at selected clubs, ages 16–22 | complete birth cohorts 1983–2002 | n={n:,}",
    fontsize=9, color=MUTED, ha="left", va="top",
)
ax.set_xlabel("Cumulative minutes from age 16 through 22", color=MUTED,
              fontsize=9, fontweight="bold", labelpad=10)
ax.set_ylabel("Players", color=MUTED)
ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
ax.xaxis.set_major_formatter(FuncFormatter(format_minutes))
ax.grid(axis="y", color=GRID, linewidth=0.7)
ax.grid(axis="x", color=GRID, linewidth=0.45, alpha=0.65)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0, pad=7)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.spines["left"].set_color(GRID)
ax.spines["bottom"].set_color(GRID)

callout = (
    f"Median  {percentiles.loc[0.50]:,.0f} min\n"
    f"P90 threshold  {percentiles.loc[0.90]:,.0f} min\n"
    f"Saka  {saka_minutes:,} min  ({saka_percentile:.2f}th percentile)"
)
ax.text(
    0.98, 0.96, callout,
    transform=ax.transAxes, ha="right", va="top",
    fontsize=9, color=WHITE, linespacing=1.6,
    bbox={"boxstyle": "round,pad=0.6", "facecolor": PANEL,
          "edgecolor": GRID, "alpha": 0.95},
)
ax.text(
    0, -0.16,
    "Heavy early load defined here as the cohort’s top decile (at or above P90). "
    "Includes players with at least 1 selected-club minute in the age window.",
    transform=ax.transAxes, fontsize=7.5, color=MUTED, ha="left",
)

fig.savefig(OUT / "minutes-ages16-22-distribution-saka.png",
            dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"Eligible players: {n:,}")
print(f"Median: {percentiles.loc[0.50]:,.0f}")
print(f"P90 heavy-load threshold: {percentiles.loc[0.90]:,.0f}")
print(f"Saka: {saka_minutes:,} ({saka_percentile:.2f}th percentile)")
print(OUT / "minutes-ages16-22-distribution-saka.png")
