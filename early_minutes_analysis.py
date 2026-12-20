from pathlib import Path
from collections import defaultdict
import argparse
import re
import unicodedata

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


BASE = Path(r"C:\Users\IB\Desktop\Workload")
OUT = BASE / "Charts"
OUT.mkdir(exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--data-only",
    action="store_true",
    help="Refresh the tidy season dataset without running the downstream analyses",
)
parser.add_argument(
    "--skip-valuation",
    action="store_true",
    help="Run the analyses but skip the slower market-valuation lookup",
)
args = parser.parse_args()

LEAGUES = ["Premier League", "La Liga", "Bundesliga", "Serie A", "Ligue 1"]
COLORS = {
    "Premier League": "#45c4d2",
    "La Liga": "#f28a67",
    "Bundesliga": "#55c6a9",
    "Serie A": "#71a7ff",
    "Ligue 1": "#d88cff",
}
SELECTED = {
    "Premier League": {"arsenal", "chelsea", "liverpool", "manchestercity",
                       "manchesterutd", "manchesterunited", "tottenham"},
    "La Liga": {"barcelona", "atleticomadrid", "realmadrid", "valencia",
                "realsociedad", "sevilla"},
    "Bundesliga": {"bayernmunich", "dortmund", "leverkusen", "schalke04",
                   "gladbach"},
    "Serie A": {"juventus", "inter", "milan", "napoli", "roma", "lazio"},
    "Ligue 1": {"marseille", "parissaintgermain", "parissg", "lyon"},
}

BG = "#101827"
PANEL = "#111b2b"
WHITE = "#f5f7fb"
MUTED = "#9ba8b8"
GRID = "#263449"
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
club_aliases = []
for league in LEAGUES:
    folder = BASE / league
    for path in sorted(folder.glob("*.html")):
        match = re.match(r"^(\d{4}-\d{4}) ", path.name)
        if not match:
            continue
        season = match.group(1)
        start_year = int(season[:4])
        text = path.read_text(encoding="utf-8", errors="replace")
        table_match = re.search(r'<table\b[^>]*\bid="stats_playing_time"[^>]*>', text)
        if not table_match:
            continue
        end = text.find("</table>", table_match.end())
        table = BeautifulSoup(text[table_match.start():end + 8], "lxml").table
        if table is None:
            continue
        for tr in table.select("tbody tr"):
            values = {key: tr.find(attrs={"data-stat": key}) for key in
                      ["player", "age", "birth_year", "position", "team",
                       "minutes", "games", "games_starts"]}
            if any(value is None for value in values.values()):
                continue
            player = values["player"].get_text(" ", strip=True)
            position = values["position"].get_text(" ", strip=True)
            primary = position.split(",")[0].strip()
            if primary in ("GK", "DF"):
                continue
            team = values["team"].get_text(" ", strip=True)
            team_key = normalize(team)
            if not any(alias in team_key for alias in SELECTED[league]):
                continue
            try:
                age = int(values["age"].get_text(" ", strip=True).split("-")[0])
                birth_year = int(values["birth_year"].get_text(" ", strip=True))
                minutes = int(values["minutes"].get_text(" ", strip=True).replace(",", "")) if values["minutes"].get_text(" ", strip=True) else 0
                starts = int(values["games_starts"].get_text(" ", strip=True).replace(",", "")) if values["games_starts"].get_text(" ", strip=True) else 0
                appearances = int(values["games"].get_text(" ", strip=True).replace(",", "")) if values["games"].get_text(" ", strip=True) else 0
            except ValueError:
                continue
            if minutes <= 0:
                continue
            rows.append({
                "player_key": normalize(player),
                "player": player,
                "league": league,
                "club": team,
                "season": season,
                "season_start": start_year,
                "age": age,
                "birth_year": birth_year,
                "position": primary,
                "minutes": minutes,
                "starts": starts,
                "appearances": appearances,
            })

df = pd.DataFrame(rows)
df.to_csv(OUT / "early_minutes_tidy.csv", index=False)
if args.data_only:
    print(f"Tidy rows: {len(df):,}")
    print(OUT / "early_minutes_tidy.csv")
    raise SystemExit(0)

before26 = df[df["age"] <= 25].copy()
totals = before26.groupby(["player_key", "player"], as_index=False).agg(
    minutes=("minutes", "sum"),
)
totals["percentile"] = totals["minutes"].rank(pct=True) * 100

# Median and percentile bands for under-26 totals.
quantiles = totals["minutes"].quantile([0.10, 0.25, 0.50, 0.75, 0.90])
summary = pd.DataFrame({
    "metric": ["p10", "p25", "median", "p75", "p90", "p95", "max"],
    "minutes": [
        quantiles.loc[0.10], quantiles.loc[0.25], quantiles.loc[0.50],
        quantiles.loc[0.75], quantiles.loc[0.90],
        totals["minutes"].quantile(0.95), totals["minutes"].max(),
    ],
})
summary.to_csv(OUT / "minutes_before26_percentiles.csv", index=False)

fig, ax = plt.subplots(figsize=(11, 7))
data = totals["minutes"].clip(lower=1)
ax.hist(data, bins=35, color=COLORS["Premier League"], alpha=0.88, edgecolor=PANEL)
for name, value, color in [
    ("P25", quantiles.loc[0.25], WHITE),
    ("Median", quantiles.loc[0.50], GOLD),
    ("P75", quantiles.loc[0.75], WHITE),
    ("P90", quantiles.loc[0.90], COLORS["La Liga"]),
]:
    ax.axvline(value, color=color, linestyle="--", linewidth=1.5)
    ax.text(value, ax.get_ylim()[1] * 0.92, name, color=color, fontsize=8,
            ha="center", va="bottom", fontweight="bold")
ax.set_title("Distribution of minutes before 26", loc="left",
             fontsize=17, fontweight="bold", color=WHITE, pad=18)
ax.text(0, 1.03, "Selected clubs only | attackers and midfielders | goalkeepers and primary defenders excluded",
        transform=ax.transAxes, fontsize=9, color=MUTED)
ax.set_xlabel("Minutes before age 26")
ax.set_ylabel("Players")
ax.grid(axis="y", color=GRID, linewidth=.7)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.spines["left"].set_color(GRID)
ax.spines["bottom"].set_color(GRID)
fig.savefig(OUT / "minutes-before26-distribution.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# Top player percentile table.
top_percentile = totals.sort_values("minutes", ascending=False).head(50).copy()
top_percentile.insert(0, "rank", range(1, len(top_percentile) + 1))
top_percentile.to_csv(OUT / "top50_minutes_before26_with_percentiles.csv", index=False)

# Cumulative workload curves for 16-25.
curve_rows = before26.groupby(["player_key", "player", "age"], as_index=False)["minutes"].sum()
curve_rows = curve_rows[curve_rows["age"].between(16, 25)]
pivot = curve_rows.pivot(index="player", columns="age", values="minutes").fillna(0)
cumulative = pivot.cumsum(axis=1)
cumulative = cumulative.dropna(axis=1, how="all")

curve_medians = cumulative.median(axis=0)
curve_p25 = cumulative.quantile(0.25, axis=0)
curve_p75 = cumulative.quantile(0.75, axis=0)

fig, ax = plt.subplots(figsize=(11, 7))
ages = curve_medians.index.astype(int)
ax.fill_between(ages, curve_p25.values, curve_p75.values, color=COLORS["Premier League"],
                alpha=0.18, label="P25-P75")
ax.plot(ages, curve_medians.values, color=GOLD, linewidth=3, label="Median")
for name in ["Bukayo Saka", "Kylian Mbappe", "Wayne Rooney", "Raheem Sterling"]:
    if name in cumulative.index:
        ax.plot(ages, cumulative.loc[name].reindex(ages, fill_value=0).values,
                color=COLORS["La Liga"] if name in ("Wayne Rooney", "Raheem Sterling") else WHITE,
                linewidth=1.4, alpha=.85, label=name)
ax.set_title("Cumulative minutes by age", loc="left",
             fontsize=17, fontweight="bold", color=WHITE, pad=18)
ax.text(0, 1.03, "Cohort median and P25-P75 band | selected clubs",
        transform=ax.transAxes, fontsize=9, color=MUTED)
ax.set_xlabel("Age")
ax.set_ylabel("Cumulative minutes")
ax.set_xticks(ages)
ax.grid(color=GRID, linewidth=.7)
ax.legend(frameon=False, labelcolor=WHITE, fontsize=8, ncol=2)
ax.tick_params(colors=MUTED)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.spines["left"].set_color(GRID)
ax.spines["bottom"].set_color(GRID)
fig.savefig(OUT / "cumulative-minutes-by-age.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# K-means archetypes on cumulative curves.
work = cumulative.reindex(columns=range(16, 26), fill_value=0)
valid = work[(work.sum(axis=1) >= 900)]
scaled = StandardScaler().fit_transform(valid)
if len(valid) >= 20:
    kmeans = KMeans(n_clusters=4, n_init=20, random_state=42)
    clusters = kmeans.fit_predict(scaled)
    archetypes = valid.copy()
    archetypes["cluster"] = clusters
    archetypes["total"] = archetypes.iloc[:, :10].sum(axis=1)
    archetypes["player"] = archetypes.index

    fig, ax = plt.subplots(figsize=(11, 7))
    cluster_colors = [GOLD, COLORS["Premier League"], COLORS["La Liga"], COLORS["Ligue 1"]]
    cluster_names = []
    for cluster in range(4):
        subset = archetypes[archetypes["cluster"] == cluster]
        mean_curve = subset.iloc[:, :10].mean(axis=0)
        ax.plot(range(16, 26), mean_curve.values, linewidth=2.5,
                color=cluster_colors[cluster], label=f"Cluster {cluster + 1} (n={len(subset)})")
        cluster_names.append((cluster + 1, len(subset), round(subset["total"].median())))
    ax.set_title("Early-workload archetypes", loc="left",
                 fontsize=17, fontweight="bold", color=WHITE, pad=18)
    ax.text(0, 1.03, "K-means on standardized cumulative curves | selected clubs",
            transform=ax.transAxes, fontsize=9, color=MUTED)
    ax.set_xlabel("Age")
    ax.set_ylabel("Cumulative minutes")
    ax.grid(color=GRID, linewidth=.7)
    ax.legend(frameon=False, labelcolor=WHITE, fontsize=8)
    ax.tick_params(colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    fig.savefig(OUT / "workload-archetypes-kmeans.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    archetype_table = archetypes.groupby("cluster").agg(
        player_count=("player", "count"),
        median_total_minutes=("total", "median"),
    ).reset_index()
    archetype_table["cluster"] = archetype_table["cluster"] + 1
    archetype_table.to_csv(OUT / "workload_archetypes.csv", index=False)

# Later-career relationship: under-23 versus age 26+ totals.
under23 = df[df["age"].between(16, 22)].groupby(["player_key", "player"], as_index=False)["minutes"].sum()
under23.columns = ["player_key", "player", "minutes16_22"]
after25 = df[df["age"] >= 26].groupby(["player_key", "player"], as_index=False)["minutes"].sum()
after25.columns = ["player_key", "player", "minutes26_plus"]
follow = under23.merge(after25, on=["player_key", "player"], how="inner")
follow = follow[follow["minutes16_22"] >= 900]
follow["label"] = follow.apply(
    lambda r: r["player"] if r["minutes16_22"] >= 12000 or r["minutes26_plus"] >= 15000 else "",
    axis=1,
)
follow.to_csv(OUT / "later_career_workload.csv", index=False)

fig, ax = plt.subplots(figsize=(11, 7))
ax.scatter(follow["minutes16_22"], follow["minutes26_plus"],
           s=32, color=COLORS["Premier League"], alpha=.72, edgecolor=PANEL)
for _, r in follow[follow["label"] != ""].iterrows():
    ax.annotate(r["label"], (r["minutes16_22"], r["minutes26_plus"]),
                fontsize=8, color=WHITE, xytext=(5, 5),
                textcoords="offset points")
if len(follow) >= 2:
    z = np.polyfit(follow["minutes16_22"], follow["minutes26_plus"], 1)
    xs = np.linspace(follow["minutes16_22"].min(), follow["minutes16_22"].max(), 100)
    ax.plot(xs, z[0] * xs + z[1], color=GOLD, linewidth=2,
            label=f"Trend; r={follow['minutes16_22'].corr(follow['minutes26_plus']):.2f}")
ax.set_title("Early workload and minutes after 25", loc="left",
             fontsize=17, fontweight="bold", color=WHITE, pad=18)
ax.text(0, 1.03, "Selected clubs | attackers and midfielders | descriptive, not predictive",
        transform=ax.transAxes, fontsize=9, color=MUTED)
ax.set_xlabel("Minutes ages 16-22")
ax.set_ylabel("Minutes age 26+")
ax.grid(color=GRID, linewidth=.7)
ax.legend(frameon=False, labelcolor=WHITE, fontsize=8)
ax.tick_params(colors=MUTED)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.spines["left"].set_color(GRID)
ax.spines["bottom"].set_color(GRID)
fig.savefig(OUT / "early-workload-vs-after25.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# Market value before and after 25: Transfermarkt player valuation lookup.
if args.skip_valuation:
    print("Skipping market-valuation analysis as requested.")
    raise SystemExit(0)

con = duckdb.connect(str(BASE / "transfermarkt-datasets.duckdb"), read_only=True)
market = con.execute("""
SELECT p.name, p.date_of_birth, pv.date AS valuation_date, pv.market_value_in_eur
FROM player_valuations pv
JOIN players p ON p.player_id = pv.player_id
WHERE pv.market_value_in_eur IS NOT NULL
""").fetchdf()
market["key"] = market["name"].map(normalize)
market["age_at_valuation"] = (
    (pd.to_datetime(market["valuation_date"]) - pd.to_datetime(market["date_of_birth"]))
    .dt.days / 365.25
).round().astype("Int64")

value_before = market[(market["age_at_valuation"] >= 20) & (market["age_at_valuation"] <= 22)]
value_after = market[(market["age_at_valuation"] >= 26) & (market["age_at_valuation"] <= 28)]
before = value_before.sort_values("valuation_date").groupby("key")["market_value_in_eur"].mean()
after = value_after.sort_values("valuation_date").groupby("key")["market_value_in_eur"].mean()

value_table = totals.set_index("player_key").copy()
value_table["value_at_20_22"] = value_table.index.map(before)
value_table["value_at_26_28"] = value_table.index.map(after)
value_table = value_table.reset_index()
value_table = value_table[value_table["value_at_20_22"].notna() | value_table["value_at_26_28"].notna()]
value_table.sort_values("minutes", ascending=False).to_csv(
    OUT / "player_value_before_after25.csv", index=False
)

value_change = value_table.dropna(subset=["value_at_20_22", "value_at_26_28"]).copy()
value_change["pct_change"] = (
    (value_change["value_at_26_28"] - value_change["value_at_20_22"])
    / value_change["value_at_20_22"]
)
value_change = value_change.sort_values("pct_change", ascending=False).head(20)

fig, ax = plt.subplots(figsize=(11, 7))
if not value_change.empty:
    ax.barh(value_change["player"][::-1],
            value_change["pct_change"][::-1] * 100,
            color=COLORS["Premier League"], height=.65)
    ax.xaxis.set_major_formatter(PercentFormatter())
ax.set_title("Market-value change: around 21 to around 27", loc="left",
             fontsize=17, fontweight="bold", color=WHITE, pad=18)
ax.text(0, 1.03, "Available matched players only | average valuation by age band",
        transform=ax.transAxes, fontsize=9, color=MUTED)
ax.set_xlabel("Percentage change")
ax.grid(axis="x", color=GRID, linewidth=.7)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.spines["left"].set_color(GRID)
ax.spines["bottom"].set_color(GRID)
fig.savefig(OUT / "market-value-before-after25.png", dpi=180, bbox_inches="tight")
plt.close(fig)

print(f"Tidy rows: {len(df):,}")
print(f"Under-26 players: {len(totals):,}")
print(f"Later-career matched players: {len(follow):,}")
print(f"Market-value matched players: {len(value_table):,}")
