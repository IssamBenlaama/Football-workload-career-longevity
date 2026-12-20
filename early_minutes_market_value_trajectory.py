from pathlib import Path
import re
import unicodedata

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


BASE = Path(r"C:\Users\IB\Desktop\Workload")
OUT = BASE / "Charts"
FBREF_PATH = OUT / "early_minutes_tidy.csv"
DATABASE_PATH = BASE / "transfermarkt-datasets.duckdb"
PLAYER_NAMES = [
    "Bukayo Saka",
    "Fernando Torres",
    "Raheem Sterling",
    "Jude Bellingham",
    "Mikel Oyarzabal",
    "Sergio Agüero",
    "Cesc Fàbregas",
    "Florian Wirtz",
    "Marcus Rashford",
    "Kai Havertz",
    "Pedri",
    "Kylian Mbappé",
    "Samir Nasri",
    "Jadon Sancho",
    "Antoine Griezmann",
    "Koke",
    "Julian Brandt",
    "Wayne Rooney",
    "Nuri Şahin",
    "Dele Alli",
]
PLAYER_BIRTH_YEARS = {"koke": 1992}

BG = "#101827"
PANEL = "#111b2b"
INK = "#f5f7fb"
MUTED = "#9ba8b8"
GRID = "#263449"
COMMON = "#ffd166"
IQR = "#45c4d2"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "savefig.facecolor": BG,
})


def normalize(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]", "", text.casefold())


fbref = pd.read_csv(FBREF_PATH)
early = fbref[fbref["age"].between(16, 22)]
minutes = (
    early.groupby(["player_key", "player", "birth_year"], as_index=False)["minutes"]
    .sum()
    .rename(columns={"minutes": "minutes_16_22"})
    .copy()
)
minutes["name_key"] = minutes["player"].map(normalize)
requested_keys = [normalize(name) for name in PLAYER_NAMES]
selected = minutes[minutes["name_key"].isin(requested_keys)]
for name_key, birth_year in PLAYER_BIRTH_YEARS.items():
    selected = selected[
        ~selected["name_key"].eq(name_key)
        | selected["birth_year"].eq(birth_year)
    ]
counts = selected["name_key"].value_counts()
missing = [name for name, key in zip(PLAYER_NAMES, requested_keys) if counts.get(key, 0) == 0]
ambiguous = [key for key, count in counts.items() if count != 1]
if missing or ambiguous:
    raise ValueError(f"FBref list mismatch; missing={missing}, ambiguous keys={ambiguous}")
top = (
    selected.set_index("name_key")
    .loc[requested_keys]
    .reset_index()
)
top["name_key"] = top["player"].map(normalize)

con = duckdb.connect(str(DATABASE_PATH), read_only=True)
tm_players = con.execute("""
    SELECT player_id, name, date_of_birth, last_season
    FROM players
    WHERE name IS NOT NULL AND date_of_birth IS NOT NULL
""").fetchdf()
tm_players["name_key"] = tm_players["name"].map(normalize)
tm_players["birth_year"] = pd.to_datetime(tm_players["date_of_birth"]).dt.year
tm_candidates = tm_players.merge(
    top[["name_key", "birth_year"]].drop_duplicates(),
    on=["name_key", "birth_year"],
    how="inner",
)
if tm_candidates.duplicated(["name_key", "birth_year"]).any():
    ambiguous = tm_candidates.loc[
        tm_candidates.duplicated(["name_key", "birth_year"], keep=False),
        ["name", "birth_year"],
    ].drop_duplicates()
    raise ValueError(f"Ambiguous Transfermarkt identities for top players: {ambiguous.to_dict('records')}")

matches = top.merge(
    tm_candidates,
    on=["name_key", "birth_year"],
    how="left",
    validate="one_to_one",
)
if matches["player_id"].isna().any():
    unmatched = matches.loc[matches["player_id"].isna(), "player"].tolist()
    raise ValueError(f"Could not uniquely match top players to Transfermarkt: {unmatched}")

player_ids = matches["player_id"].astype(int).tolist()
values = con.execute("""
    SELECT p.player_id, p.name, p.date_of_birth, p.last_season,
           pv.date, pv.market_value_in_eur
    FROM player_valuations pv
    JOIN players p USING (player_id)
    WHERE p.player_id IN (SELECT UNNEST(?))
      AND pv.market_value_in_eur IS NOT NULL
    ORDER BY p.player_id, pv.date
""", [player_ids]).fetchdf()
con.close()
if values.empty:
    raise ValueError("No market-value observations found for the matched top players")

values["date"] = pd.to_datetime(values["date"])
values["age"] = (
    (values["date"] - pd.to_datetime(values["date_of_birth"])).dt.days / 365.25
)
values["age_year"] = np.floor(values["age"]).astype(int)

latest = (
    values.sort_values("date")
    .groupby("player_id", as_index=False)
    .tail(1)
    .set_index("player_id")
)
first = (
    values.sort_values("date")
    .groupby("player_id", as_index=False)
    .head(1)
    .set_index("player_id")
)
peak_idx = values.groupby("player_id")["market_value_in_eur"].idxmax()
peaks = values.loc[peak_idx].set_index("player_id")
players = matches.set_index("player_id")

summary_rows = []
older_ids = []
younger_ids = []
for player_id in player_ids:
    history = values[values["player_id"].eq(player_id)].sort_values("date")
    current = latest.loc[player_id]
    peak = peaks.loc[player_id]
    player_info = players.loc[player_id]
    last_season = pd.to_numeric(player_info["last_season"], errors="coerce")
    older_or_retired = current["age"] >= 30 or (
        pd.notna(last_season) and last_season < 2025
    )
    (older_ids if older_or_retired else younger_ids).append(player_id)
    first_value = float(first.loc[player_id, "market_value_in_eur"])
    peak_value = float(peak["market_value_in_eur"])
    current_value = float(current["market_value_in_eur"])
    summary_rows.append({
        "player": player_info["player"],
        "birth_year": int(player_info["birth_year"]),
        "minutes_16_22": int(player_info["minutes_16_22"]),
        "transfermarkt_name": current["name"],
        "transfermarkt_player_id": int(player_id),
        "trajectory_group": "individual (30+ or no 2025 season)"
        if older_or_retired else "younger-player common trajectory",
        "first_valuation_date": first.loc[player_id, "date"].date().isoformat(),
        "first_valuation_age": float(first.loc[player_id, "age"]),
        "last_valuation_date": current["date"].date().isoformat(),
        "last_valuation_age": float(current["age"]),
        "last_market_value_eur": int(current_value),
        "change_since_first_percent": (current_value / first_value - 1) * 100
        if first_value else np.nan,
        "change_from_peak_percent": (current_value / peak_value - 1) * 100
        if peak_value else np.nan,
        "peak_valuation_date": peak["date"].date().isoformat(),
        "peak_valuation_age": float(peak["age"]),
        "peak_market_value_eur": int(peak_value),
        "valuation_observations": len(history),
    })

summary = pd.DataFrame(summary_rows).sort_values("minutes_16_22", ascending=False)
summary.to_csv(OUT / "top20-early-minutes-market-value-summary.csv", index=False)
summary_by_id = pd.DataFrame(summary_rows).set_index("transfermarkt_player_id")
values.merge(
    matches[["player_id", "player", "minutes_16_22"]],
    on="player_id",
    how="left",
    validate="many_to_one",
).to_csv(OUT / "top20-early-minutes-transfermarkt-valuations.csv", index=False)

# Give each younger player one observation per age-year before calculating the
# group curve, so players with more frequent valuation updates do not dominate.
if younger_ids:
    younger = values[values["player_id"].isin(younger_ids)]
    per_player_age = younger.groupby(
        ["player_id", "age_year"], as_index=False
    )["market_value_in_eur"].median()
    common = per_player_age.groupby("age_year")["market_value_in_eur"].agg(
        median="median",
        lower=lambda s: s.quantile(0.25),
        upper=lambda s: s.quantile(0.75),
        players="count",
    ).reset_index()
else:
    common = pd.DataFrame(columns=["age_year", "median", "lower", "upper", "players"])
common.to_csv(OUT / "top20-under30-common-market-value-trajectory.csv", index=False)

fig, ax = plt.subplots(figsize=(14, 9))
palette = plt.get_cmap("tab20")
legend_handles = []
for index, player_id in enumerate(older_ids):
    history = values[values["player_id"].eq(player_id)].sort_values("date")
    player_name = players.loc[player_id, "player"]
    change_since_first = summary_by_id.loc[player_id, "change_since_first_percent"]
    color = palette(index % 20)
    ax.scatter(
        history["age"], history["market_value_in_eur"] / 1_000_000,
        color=color, s=36, alpha=0.82, edgecolors=BG,
        linewidths=0.45, zorder=3,
    )
    legend_handles.append(Line2D(
        [0], [0], marker="o", linestyle="none", color=color,
        markersize=7,
        label=f"{player_name} ({change_since_first:+.0f}% since first)",
    ))

if not common.empty:
    common_plot = common[common["players"].ge(3)]
    median_values = common_plot["median"].to_numpy() / 1_000_000
    ax.errorbar(
        common_plot["age_year"].to_numpy() + 0.5,
        median_values,
        yerr=np.vstack([
            (common_plot["median"] - common_plot["lower"]).to_numpy() / 1_000_000,
            (common_plot["upper"] - common_plot["median"]).to_numpy() / 1_000_000,
        ]),
        fmt="D", linestyle="none", color=COMMON, ecolor=COMMON,
        markersize=7, capsize=3, elinewidth=1.3, zorder=5,
    )
    legend_handles.extend([
        Line2D([0], [0], marker="D", linestyle="none", color=COMMON,
               markersize=7, label="Under-30 median by age"),
        Line2D([0], [0], marker="o", linestyle="none", color=IQR,
               markersize=8, label="Under-30 IQR (25th–75th percentile)"),
    ])

ax.set_xlim(16, max(42, float(values["age"].max()) + 1))
ax.set_ylim(bottom=0)
ax.set_xticks(np.arange(16, 43, 2))
ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"€{value:,.0f}m"))
ax.grid(color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0, pad=8)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.spines["left"].set_color(GRID)
ax.spines["bottom"].set_color(GRID)
ax.set_xlabel("Age at Transfermarkt valuation date", color=MUTED, fontweight="bold", labelpad=10)
ax.set_ylabel("Estimated market value (EUR)", color=MUTED, fontweight="bold")
fig.text(
    0.09, 0.97, "How early minutes relate to later market value",
    fontsize=20, fontweight="bold", color=INK, ha="left", va="top",
)
fig.text(
    0.09, 0.93,
    "The 20 players in your minutes list | 30+ or no 2025 season shown individually; under-30 players use common median dots",
    fontsize=9, color=MUTED, ha="left", va="top",
)
fig.text(
    0.09, 0.025,
    "Legend change is first-to-last recorded value. Points are Transfermarkt snapshots, ending at the last available value, not verified career end. "
    "Under-30 error bars show the 25th–75th percentile; age bins require at least 3 players.",
    fontsize=8, color=MUTED, ha="left", va="bottom",
)
fig.legend(
    handles=legend_handles, loc="lower center", bbox_to_anchor=(0.53, 0.055),
    ncol=4, frameon=False, labelcolor=MUTED, fontsize=8,
)
fig.subplots_adjust(left=0.09, right=0.98, top=0.87, bottom=0.28)
output_path = OUT / "top20-early-minutes-market-value-scatter.png"
fig.savefig(output_path, dpi=190, bbox_inches="tight")
fig.savefig(OUT / "top20-early-minutes-market-value-trajectories.png", dpi=190, bbox_inches="tight")
plt.close(fig)

print(f"Matched players: {matches['player_id'].nunique()}/{len(top)}")
print(f"Individual older/retired trajectories: {len(older_ids)}")
print(f"Younger players in common trajectory: {len(younger_ids)}")
print(output_path)
