from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import duckdb


BASE = Path(r"C:\Users\IB\Desktop\Workload")
OUT = BASE / "Charts"
OUT.mkdir(exist_ok=True)

BG = "#101827"
PANEL = "#111b2b"
WHITE = "#f5f7fb"
MUTED = "#9ba8b8"
GRID = "#263449"
GOLD = "#ffd166"
COLORS = ["#ffd166", "#45c4d2", "#f28a67", "#d88cff"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "savefig.facecolor": BG,
})

df = pd.read_csv(OUT / "early_minutes_tidy.csv")

# Cumulative workload curves and K-means archetypes.
before26 = df[df["age"] <= 25].copy()
curve = (before26.groupby(["player", "age"], as_index=False)["minutes"].sum()
         .pivot(index="player", columns="age", values="minutes")
         .fillna(0))
curve = curve.reindex(columns=range(16, 26), fill_value=0)
curve = curve.cumsum(axis=1)
valid = curve[curve.sum(axis=1) >= 900].copy()

if len(valid) >= 20:
    scaled = StandardScaler().fit_transform(valid)
    model = KMeans(n_clusters=4, n_init=20, random_state=42)
    valid["cluster"] = model.fit_predict(scaled) + 1
    valid["total"] = valid.iloc[:, :10].sum(axis=1)

    fig, ax = plt.subplots(figsize=(11, 7))
    summaries = []
    for cluster in range(1, 5):
        subset = valid[valid["cluster"] == cluster]
        mean_curve = subset.iloc[:, :10].mean(axis=0)
        ax.plot(range(16, 26), mean_curve.values, linewidth=2.5,
                color=COLORS[cluster - 1],
                label=f"Cluster {cluster} (n={len(subset)})")
        summaries.append({
            "cluster": cluster,
            "player_count": len(subset),
            "median_total_minutes": subset["total"].median(),
            "median_at_age16": mean_curve.iloc[0],
            "median_at_age21": mean_curve.iloc[5],
            "median_at_age25": mean_curve.iloc[9],
        })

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

    pd.DataFrame(summaries).to_csv(OUT / "workload_archetypes.csv", index=False)
    valid[["cluster", "total"]].reset_index().to_csv(
        OUT / "workload_archetype_players.csv", index=False
    )

# Later-career relationship: under-23 versus 26-plus.
under23 = (df[df["age"].between(16, 22)]
           .groupby(["player", "player_key"], as_index=False)["minutes"].sum()
           .rename(columns={"minutes": "minutes16_22"}))
after25 = (df[df["age"] >= 26]
           .groupby(["player", "player_key"], as_index=False)["minutes"].sum()
           .rename(columns={"minutes": "minutes26_plus"}))
follow = under23.merge(after25, on=["player", "player_key"], how="inner")
follow = follow[follow["minutes16_22"] >= 900]
follow.to_csv(OUT / "later_career_workload.csv", index=False)

fig, ax = plt.subplots(figsize=(11, 7))
ax.scatter(follow["minutes16_22"], follow["minutes26_plus"],
           s=32, color=COLORS[0], alpha=.72, edgecolor=PANEL)
for _, row in follow.iterrows():
    if row["minutes16_22"] >= 12000 or row["minutes26_plus"] >= 15000:
        ax.annotate(row["player"], (row["minutes16_22"], row["minutes26_plus"]),
                    fontsize=8, color=WHITE, xytext=(5, 5),
                    textcoords="offset points")
if len(follow) >= 2:
    corr = follow["minutes16_22"].corr(follow["minutes26_plus"])
    z = np.polyfit(follow["minutes16_22"], follow["minutes26_plus"], 1)
    xs = np.linspace(follow["minutes16_22"].min(), follow["minutes16_22"].max(), 100)
    ax.plot(xs, z[0] * xs + z[1], color=COLORS[1], linewidth=2,
            label=f"Trend; r={corr:.2f}")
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

# Targeted valuation query for names in the under-26 FBref set.
totals = (before26.groupby(["player", "player_key"], as_index=False)["minutes"].sum()
          .rename(columns={"minutes": "minutes_before26"}))
con = duckdb.connect(str(BASE / "transfermarkt-datasets.duckdb"), read_only=True)
names = totals["player"].dropna().tolist()
# DuckDB parameters for the exact name list keep this query bounded.
placeholders = ",".join(["?"] * len(names))
market = con.execute(f"""
SELECT p.name, p.date_of_birth, pv.date AS valuation_date,
       pv.market_value_in_eur
FROM player_valuations pv
JOIN players p ON p.player_id = pv.player_id
WHERE pv.market_value_in_eur IS NOT NULL
  AND p.name IN ({placeholders})
""", names).fetchdf()

if not market.empty:
    market["player_key"] = market["name"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    name_key_lookup = totals.set_index("player")["player_key"].to_dict()
    market["fbref_key"] = market["name"].map(name_key_lookup)
    market["age"] = (
        (pd.to_datetime(market["valuation_date"]) - pd.to_datetime(market["date_of_birth"]))
        .dt.days / 365.25
    )
    before = (market[market["age"].between(20, 22)]
              .groupby("fbref_key", as_index=False)["market_value_in_eur"].mean()
              .rename(columns={"market_value_in_eur": "value_age20_22"}))
    after = (market[market["age"].between(26, 28)]
             .groupby("fbref_key", as_index=False)["market_value_in_eur"].mean()
             .rename(columns={"market_value_in_eur": "value_age26_28"}))
    value = totals.merge(before, left_on="player_key", right_on="fbref_key", how="left")
    value = value.merge(after, left_on="player_key", right_on="fbref_key", how="left")
    value = value[value["value_age20_22"].notna() | value["value_age26_28"].notna()]
    value.to_csv(OUT / "player_value_before_after25.csv", index=False)

    change = value.dropna(subset=["value_age20_22", "value_age26_28"]).copy()
    change["pct_change"] = (
        change["value_age26_28"] - change["value_age20_22"]
    ) / change["value_age20_22"]
    change = change.sort_values("pct_change", ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(change["player"][::-1], change["pct_change"][::-1] * 100,
            color=COLORS[0], height=.65)
    ax.set_title("Market-value change: around 21 to around 27", loc="left",
                 fontsize=17, fontweight="bold", color=WHITE, pad=18)
    ax.text(0, 1.03, "Matched players only | average valuation in each age band",
            transform=ax.transAxes, fontsize=9, color=MUTED)
    ax.set_xlabel("Percentage change")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=100))
    ax.grid(axis="x", color=GRID, linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)
    ax.axvline(0, color=WHITE, linewidth=.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    fig.savefig(OUT / "market-value-before-after25.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

print("Clustering players:", len(valid))
print("Later-career matched players:", len(follow))
print("Market-value matched players:", len(value) if not market.empty else 0)
