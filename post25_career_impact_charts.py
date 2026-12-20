"""Generate post-25 career impact charts for attackers and midfielders (excluding GK and DF).

Uses:
1. Charts/all_fbref_top5_tidy.csv (parsed from 1999-2000 to 2025-2026 Top-5 league FBref HTMLs)
2. transfermarkt-datasets.duckdb (market valuations, injury substitutions, last_season, club history)

Outputs 5 multi-panel charts and supporting summary CSVs into Charts/.
"""

from pathlib import Path
import re
import unicodedata

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
OUT = BASE / "Charts"
OUT.mkdir(exist_ok=True)
FBREF_TOP_CLUBS = OUT / "early_minutes_tidy.csv"
FBREF_ALL = OUT / "all_fbref_top5_tidy.csv"
DB_PATH = BASE / "transfermarkt-datasets.duckdb"

# Visual theme matching the dark-navy editorial suite
BG = "#101827"
PANEL = "#111b2b"
WHITE = "#f5f7fb"
MUTED = "#9ba8b8"
GRID = "#263449"
GOLD = "#ffd166"
CYAN = "#45c4d2"
CORAL = "#f28a67"
MINT = "#55c6a9"
BLUE = "#71a7ff"
VIOLET = "#d88cff"
RED = "#ef6461"

TIER_LABELS = ["<6k min", "6k–11k min", "11k–15k min", "15k+ min"]
TIER_COLORS = {
    "<6k min": BLUE,
    "6k–11k min": MINT,
    "11k–15k min": GOLD,
    "15k+ min": CORAL,
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "savefig.facecolor": BG,
})


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def style_ax(ax):
    ax.grid(color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, pad=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)


def load_data():
    """Load Selected Top-Club U26 attackers & midfielders and track full Top-5 post-25 outcomes."""
    top_df = pd.read_csv(FBREF_TOP_CLUBS)
    top_att_mid = top_df[top_df["position"].isin(["MF", "FW"])].copy()

    # Use full Top-5 table only for post-25 follow-up (e.g. players dropping from Big Six to smaller Top-5 clubs)
    all_df = pd.read_csv(FBREF_ALL)
    att_mid = all_df[all_df["position"].isin(["MF", "FW"])].copy()

    con = duckdb.connect(str(DB_PATH), read_only=True)
    tm_players = con.execute("""
        SELECT player_id, name, date_of_birth, last_season,
               highest_market_value_in_eur, position AS tm_pos,
               current_club_name, current_club_domestic_competition_id
        FROM players
        WHERE name IS NOT NULL AND date_of_birth IS NOT NULL
    """).fetchdf()
    tm_players["player_key"] = tm_players["name"].map(normalize)
    tm_players["birth_year"] = pd.to_datetime(tm_players["date_of_birth"]).dt.year
    tm_players = tm_players[~tm_players.duplicated(["player_key", "birth_year"], keep=False)]
    # Exclude anyone Transfermarkt classifies as Defender or Goalkeeper
    tm_players = tm_players[~tm_players["tm_pos"].isin(["Defender", "Goalkeeper"])].copy()

    # Player-level U26 workload measured strictly at Selected Top Clubs (excluding small clubs)
    u26 = (
        top_att_mid[top_att_mid["age"] <= 25]
        .groupby(["player_key", "birth_year"], as_index=False)
        .agg(
            player=("player", "first"),
            position=("position", lambda s: s.mode().iloc[0]),
            u26_minutes=("minutes", "sum"),
            u22_minutes=("minutes", lambda s: s[top_att_mid.loc[s.index, "age"] <= 22].sum()),
            u26_seasons=("season_start", "nunique"),
            debut_age=("age", "min"),
        )
    )
    post25 = (
        att_mid[att_mid["age"] >= 26]
        .groupby(["player_key", "birth_year"], as_index=False)
        .agg(
            post25_minutes=("minutes", "sum"),
            post25_seasons=("season_start", "nunique"),
            last_top5_age=("age", "max"),
            last_top5_season=("season_start", "max"),
            min_26_29=("minutes", lambda s: s[att_mid.loc[s.index, "age"].between(26, 29)].sum()),
            min_30plus=("minutes", lambda s: s[att_mid.loc[s.index, "age"] >= 30].sum()),
        )
    )
    min_23_25 = (
        top_att_mid[top_att_mid["age"].between(23, 25)]
        .groupby(["player_key", "birth_year"], as_index=False)["minutes"]
        .sum()
        .rename(columns={"minutes": "min_23_25"})
    )
    min_21_25 = (
        top_att_mid[top_att_mid["age"].between(21, 25)]
        .groupby(["player_key", "birth_year"], as_index=False)["minutes"]
        .sum()
        .rename(columns={"minutes": "min_21_25"})
    )

    players = (
        u26.merge(post25, on=["player_key", "birth_year"], how="left")
        .merge(min_23_25, on=["player_key", "birth_year"], how="left")
        .merge(min_21_25, on=["player_key", "birth_year"], how="left")
        .merge(tm_players, on=["player_key", "birth_year"], how="inner")
    )
    for col in ("post25_minutes", "post25_seasons", "min_26_29", "min_30plus", "min_23_25", "min_21_25"):
        players[col] = players[col].fillna(0)
    players["last_season_num"] = pd.to_numeric(players["last_season"], errors="coerce")
    players["tm_last_age"] = players["last_season_num"] - players["birth_year"]

    # Complete-career cohort: born 1983-1995 (full 16-25 window + at least age 30 by 2025/26)
    c95 = players[players["birth_year"].between(1983, 1995) & (players["u26_minutes"] >= 1800)].copy()
    qual = c95[c95["highest_market_value_in_eur"] >= 10_000_000].copy()
    qual["tier"] = pd.cut(
        qual["u26_minutes"],
        bins=[0, 6000, 11000, 15000, 100000],
        labels=TIER_LABELS,
    )
    qual["ratio_26_29_vs_23_25"] = np.where(
        qual["min_23_25"] >= 1500,
        qual["min_26_29"] / (qual["min_23_25"] * (4.0 / 3.0)),
        np.nan,
    )

    all_ids = players["player_id"].astype(int).tolist()
    pv = con.execute("""
        SELECT pv.player_id, pv.date, pv.market_value_in_eur, pv.current_club_name
        FROM player_valuations pv
        WHERE pv.player_id IN (SELECT UNNEST(?))
          AND pv.market_value_in_eur IS NOT NULL
          AND pv.market_value_in_eur > 0
        ORDER BY pv.player_id, pv.date
    """, [all_ids]).fetchdf()
    pv = pv.merge(players[["player_id", "date_of_birth"]], on="player_id", how="left")
    pv["date"] = pd.to_datetime(pv["date"])
    pv["age"] = (pv["date"] - pd.to_datetime(pv["date_of_birth"])).dt.days / 365.25
    pv["age_yr"] = np.floor(pv["age"]).astype(int)

    inj = con.execute("""
        SELECT ge.player_id,
               CAST(FLOOR((ge.date - CAST(p.date_of_birth AS DATE)) / 365.25) AS INTEGER) AS age_yr,
               COUNT(*) AS inj_cnt
        FROM game_events ge
        JOIN players p ON p.player_id = ge.player_id
        WHERE ge.player_id IN (SELECT UNNEST(?))
          AND ge.type = 'Substitutions'
          AND LOWER(ge.description) LIKE '%injur%'
        GROUP BY 1, 2
    """, [qual["player_id"].astype(int).tolist()]).fetchdf()

    apps = con.execute("""
        SELECT a.player_id,
               CAST(FLOOR((a.date - CAST(p.date_of_birth AS DATE)) / 365.25) AS INTEGER) AS age_yr,
               SUM(a.minutes_played) AS mins
        FROM appearances a
        JOIN players p ON p.player_id = a.player_id
        WHERE a.player_id IN (SELECT UNNEST(?))
        GROUP BY 1, 2
    """, [qual["player_id"].astype(int).tolist()]).fetchdf()

    con.close()
    return att_mid, players, qual, pv, inj, apps


# ---------------------------------------------------------------------------
# CHART 1: Market Value Dropping Through the Years
# ---------------------------------------------------------------------------
def make_market_value_chart(players: pd.DataFrame, qual: pd.DataFrame, pv: pd.DataFrame):
    # Cohort baseline: players worth >= 10M by age 25
    mv_u25 = (
        pv[pv["age_yr"] <= 25]
        .groupby("player_id", as_index=False)["market_value_in_eur"]
        .max()
        .rename(columns={"market_value_in_eur": "mv_peak_u25"})
    )
    q_u25 = qual.merge(mv_u25, on="player_id", how="inner")
    q_u25 = q_u25[q_u25["mv_peak_u25"] >= 10_000_000].copy()

    pv_age = pv.groupby(["player_id", "age_yr"], as_index=False)["market_value_in_eur"].max()
    pv_q = pv_age.merge(q_u25[["player_id", "mv_peak_u25"]], on="player_id", how="inner")
    pv_q["pct_u25_peak"] = pv_q["market_value_in_eur"] / pv_q["mv_peak_u25"] * 100.0
    cohort_band = (
        pv_q[pv_q["age_yr"].between(20, 32)]
        .groupby("age_yr")["pct_u25_peak"]
        .agg(
            median="median",
            p25=lambda s: s.quantile(0.25),
            p75=lambda s: s.quantile(0.75),
        )
        .reset_index()
    )

    # Highlighted high-load (11k-25k U26 min) MF/FW crash trajectories
    focus_names = [
        ("Eden Hazard", 1991, CORAL),
        ("Raheem Sterling", 1994, GOLD),
        ("Saúl Ñíguez", 1994, VIOLET),
        ("Philippe Coutinho", 1992, CYAN),
        ("Dele Alli", 1996, RED),
        ("Jack Wilshere", 1992, MINT),
        ("Wayne Rooney", 1985, "#ffffff"),
    ]
    focus_rows = []
    for name, by, color in focus_names:
        key = normalize(name)
        match = players[(players["player_key"] == key) & (players["birth_year"] == by)]
        if match.empty:
            continue
        pid = int(match["player_id"].iloc[0])
        u26_min = int(match["u26_minutes"].iloc[0])
        sub = pv_age[(pv_age["player_id"] == pid) & (pv_age["age_yr"].between(20, 32))].sort_values("age_yr")
        peak_val = pv_age[(pv_age["player_id"] == pid) & (pv_age["age_yr"] <= 27)]["market_value_in_eur"].max()
        sub = sub.copy()
        sub["pct_peak"] = sub["market_value_in_eur"] / peak_val * 100.0
        focus_rows.append((name, u26_min, peak_val, color, sub))

    # Steepest crashes by age 29-30 among heavy U26 (11k+ min, >=20M peak by 25)
    all_u25 = players.merge(mv_u25, on="player_id", how="inner")
    heavy_20m = all_u25[
        (all_u25["birth_year"].between(1983, 1996))
        & (all_u25["u26_minutes"] >= 11000)
        & (all_u25["mv_peak_u25"] >= 20_000_000)
    ].copy()
    pv_29_30 = (
        pv_age[pv_age["age_yr"].isin([29, 30])]
        .sort_values("age_yr")
        .groupby("player_id", as_index=False)
        .last()
        .rename(columns={"market_value_in_eur": "mv_29_30", "age_yr": "eval_age"})
    )
    crashes = heavy_20m.merge(pv_29_30, on="player_id", how="inner")
    crashes["drop_pct"] = (1.0 - crashes["mv_29_30"] / crashes["mv_peak_u25"]) * 100.0
    crashes = crashes[crashes["drop_pct"] >= 60].sort_values("drop_pct", ascending=False).head(12).copy()
    crashes = crashes.sort_values("drop_pct", ascending=True).reset_index(drop=True)
    crashes.to_csv(OUT / "post25_market_value_crashes.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left panel: age trajectories
    ax1.fill_between(
        cohort_band["age_yr"], cohort_band["p25"], cohort_band["p75"],
        color=BLUE, alpha=0.16, label="€10M+ cohort IQR (25th–75th pct)"
    )
    ax1.plot(
        cohort_band["age_yr"], cohort_band["median"],
        color=BLUE, linestyle="--", linewidth=2.2, label="€10M+ cohort median"
    )
    ax1.axvline(25.5, color=MUTED, linestyle=":", linewidth=1.2, alpha=0.8)
    ax1.text(25.65, 108, "Age 26\nthreshold", color=MUTED, fontsize=8, va="top")

    # Direct annotations placed along distinct ages/offsets so endpoints never collide
    label_specs = {
        "Wayne Rooney": (32, 0.25, 4.0, "left"),
        "Eden Hazard": (29, 0.25, 2.0, "left"),
        "Raheem Sterling": (28, 0.25, 2.5, "left"),
        "Philippe Coutinho": (27, 0.25, 3.0, "left"),
        "Saúl Ñíguez": (26.7, -0.35, -3.5, "right"),
        "Jack Wilshere": (27.7, -0.35, -3.0, "right"),
        "Dele Alli": (25.0, -0.35, -2.5, "right"),
    }
    for name, u26_min, peak_val, color, sub in focus_rows:
        ax1.plot(sub["age_yr"], sub["pct_peak"], color=color, linewidth=2.3, marker="o", markersize=4, alpha=0.92)
        target_age, dx, dy, ha = label_specs.get(name, (float(sub["age_yr"].iloc[-1]), 0.2, 0.0, "left"))
        row_pt = sub.iloc[(sub["age_yr"] - target_age).abs().argmin()]
        ax1.annotate(
            f"{name} ({u26_min/1000:.1f}k)",
            xy=(float(row_pt["age_yr"]), float(row_pt["pct_peak"])),
            xytext=(float(row_pt["age_yr"]) + dx, float(row_pt["pct_peak"]) + dy),
            color=color, fontsize=8, fontweight="bold", ha=ha, va="center",
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8, "alpha": 0.7},
        )

    ax1.set_xlim(20, 35.4)
    ax1.set_ylim(0, 115)
    ax1.set_xticks(range(20, 33, 2))
    ax1.yaxis.set_major_formatter(PercentFormatter())
    ax1.set_xlabel("Age", color=MUTED, fontweight="bold")
    ax1.set_ylabel("Market value (% of peak through age 27)", color=MUTED, fontweight="bold")
    ax1.set_title("A. Market Value Erosion by Age vs. Cohort Baseline", loc="left",
                  color=WHITE, fontsize=12.5, fontweight="bold", pad=12)
    ax1.legend(frameon=False, labelcolor=WHITE, fontsize=8, loc="lower left")
    style_ax(ax1)

    # Right panel: dumbbell peak -> age 29-30
    y = np.arange(len(crashes))
    peak_m = crashes["mv_peak_u25"] / 1_000_000
    late_m = crashes["mv_29_30"] / 1_000_000
    ax2.hlines(y, late_m, peak_m, color=CORAL, linewidth=2.5, alpha=0.75, zorder=2)
    ax2.scatter(peak_m, y, color=GOLD, s=75, zorder=3, label="Peak value (≤ age 25)")
    ax2.scatter(late_m, y, color=RED, s=75, zorder=3, label="Value at age 29–30")

    for idx, row in crashes.iterrows():
        ax2.text(
            row["mv_peak_u25"] / 1_000_000 + 2.5, idx,
            f"-{row['drop_pct']:.0f}%  ({row['u26_minutes']/1000:.1f}k min)",
            va="center", color=WHITE, fontsize=8,
        )

    ax2.set_yticks(y, labels=crashes["player"])
    ax2.set_xlim(0, peak_m.max() * 1.42)
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"€{int(v)}m"))
    ax2.set_xlabel("Transfermarkt valuation (EUR)", color=MUTED, fontweight="bold")
    ax2.set_title("B. Steepest Drops by Age 29–30 (11k+ U26 min, €20M+ Peak)", loc="left",
                  color=WHITE, fontsize=12.5, fontweight="bold", pad=12)
    ax2.legend(frameon=False, labelcolor=WHITE, fontsize=8, loc="lower right")
    style_ax(ax2)

    fig.suptitle("When Early Workload Breaks: Market Value Drops After Age 25",
                 x=0.05, y=0.98, ha="left", fontsize=17, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             "Selected Top-5 league top clubs | attackers & midfielders (GK/DF excluded) | FBref 1999–2026 & Transfermarkt",
             fontsize=9.5, color=MUTED, ha="left")
    fig.text(0.05, 0.015,
             "Note: Labels in Panel A show cumulative Top-5 league minutes before age 26. Panel B includes players born 1983–1996 reaching ≥€20M by age 25.",
             fontsize=8, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.10, wspace=0.34)
    out_path = OUT / "post25-market-value-drop.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# CHART 2: Playing Intensity & Minute Erosion After 25
# ---------------------------------------------------------------------------
def make_intensity_chart(att_mid: pd.DataFrame, qual: pd.DataFrame):
    att_q = att_mid.merge(qual[["player_key", "birth_year", "tier"]], on=["player_key", "birth_year"])
    pct_curve = (
        att_q[att_q["age"].between(20, 32)]
        .groupby(["tier", "age"], observed=False)["minutes_pct"]
        .median()
        .reset_index()
    )
    pct_curve.to_csv(OUT / "post25_intensity_minutes_pct_by_age.csv", index=False)

    # Panel B: retention ratio (26-29 vs 23-25) & median annual minutes by position + tier
    pos_summary = (
        qual.groupby(["tier", "position"], observed=False)
        .agg(
            n=("player_id", "count"),
            med_ratio=("ratio_26_29_vs_23_25", "median"),
            med_23_25=("min_23_25", lambda s: (s / 3.0).median()),
            med_26_29=("min_26_29", lambda s: (s / 4.0).median()),
        )
        .reset_index()
    )
    pos_summary.to_csv(OUT / "post25_intensity_retention_by_position.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    for tier in TIER_LABELS:
        sub = pct_curve[pct_curve["tier"] == tier]
        ax1.plot(sub["age"], sub["minutes_pct"], color=TIER_COLORS[tier],
                 linewidth=2.6, marker="o", markersize=5, label=f"{tier} (U26)")

    # Annotate the age 25 -> 26 cliff for 15k+
    s15 = pct_curve[pct_curve["tier"] == "15k+ min"].set_index("age")["minutes_pct"]
    ax1.axvline(25.5, color=MUTED, linestyle=":", linewidth=1.3)
    ax1.annotate(
        f"15k+ drops {s15.loc[25]:.1f}% → {s15.loc[26]:.1f}%\nright at age 26 (-{s15.loc[25]-s15.loc[26]:.1f} pp)",
        xy=(26, s15.loc[26]), xytext=(26.7, s15.loc[26] + 10),
        color=CORAL, fontsize=8.5, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.2},
    )
    ax1.set_xlim(19.7, 32.3)
    ax1.set_ylim(10, 86)
    ax1.set_xticks(range(20, 33))
    ax1.yaxis.set_major_formatter(PercentFormatter())
    ax1.set_xlabel("Age", color=MUTED, fontweight="bold")
    ax1.set_ylabel("Median share of team league minutes (%)", color=MUTED, fontweight="bold")
    ax1.set_title("A. Playing-Time Intensity Share by Age (Active in Top-5)", loc="left",
                  color=WHITE, fontsize=12.5, fontweight="bold", pad=12)
    ax1.legend(frameon=False, labelcolor=WHITE, fontsize=8.5, loc="lower left", ncol=2)
    style_ax(ax1)

    # Panel B: Retention ratio (26-29 annual avg vs 23-25 annual avg) by tier & position
    x = np.arange(len(TIER_LABELS))
    width = 0.34
    mf_vals = [float(pos_summary.loc[(pos_summary["tier"] == t) & (pos_summary["position"] == "MF"), "med_ratio"].iloc[0]) * 100 for t in TIER_LABELS]
    fw_vals = [float(pos_summary.loc[(pos_summary["tier"] == t) & (pos_summary["position"] == "FW"), "med_ratio"].iloc[0]) * 100 for t in TIER_LABELS]

    bars1 = ax2.bar(x - width / 2, mf_vals, width, color=CYAN, label="Midfielders (MF)", zorder=3)
    bars2 = ax2.bar(x + width / 2, fw_vals, width, color=GOLD, label="Attackers (FW)", zorder=3)
    ax2.axhline(100, color=WHITE, linestyle="--", linewidth=1.2, alpha=0.75, label="100% = same minutes/yr as ages 23–25")

    for bars, col in ((bars1, CYAN), (bars2, GOLD)):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.0f}%",
                     ha="center", va="bottom", color=col, fontsize=8.5, fontweight="bold")

    ax2.set_xticks(x, labels=TIER_LABELS)
    ax2.set_ylim(0, 128)
    ax2.yaxis.set_major_formatter(PercentFormatter())
    ax2.set_xlabel("Under-26 Top-5 league workload tier", color=MUTED, fontweight="bold")
    ax2.set_ylabel("Median annual minutes at 26–29 vs. 23–25 (%)", color=MUTED, fontweight="bold")
    ax2.set_title("B. Post-25 Workload Retention (Ages 26–29 vs. 23–25)", loc="left",
                  color=WHITE, fontsize=12.5, fontweight="bold", pad=12)
    ax2.legend(frameon=False, labelcolor=WHITE, fontsize=8, loc="upper right")
    style_ax(ax2)

    fig.suptitle("Early Burnout of Intensity: High-Load Attackers & Midfielders Peak Before 26",
                 x=0.05, y=0.98, ha="left", fontsize=17, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             f"Selected Top Clubs | complete cohorts born 1983–1995 reaching ≥€10M peak value (n={len(qual)}) | GK/DF excluded",
             fontsize=9.5, color=MUTED, ha="left")
    fig.text(0.05, 0.015,
             "Note: Panel B compares each player's annual Top-5 minutes at ages 26–29 against their own ages 23–25 baseline (for players with ≥1,500 min at 23–25).",
             fontsize=8, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.86, bottom=0.12, wspace=0.22)
    out_path = OUT / "post25-playing-intensity-erosion.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# CHART 3: Injury Exits & Sudden Availability Collapses
# ---------------------------------------------------------------------------
def make_injury_chart(att_mid: pd.DataFrame, players: pd.DataFrame, qual: pd.DataFrame, inj: pd.DataFrame, apps: pd.DataFrame):
    # Pooled injury-sub rate by age across U26 workload tiers
    app_inj = apps.merge(inj, on=["player_id", "age_yr"], how="left").fillna({"inj_cnt": 0})
    app_inj = app_inj.merge(qual[["player_id", "tier"]], on="player_id", how="inner")
    pooled = (
        app_inj[app_inj["age_yr"].between(20, 32)]
        .groupby(["tier", "age_yr"], observed=False)
        .agg(mins=("mins", "sum"), inj=("inj_cnt", "sum"))
        .reset_index()
    )
    pooled["rate_10k"] = pooled["inj"] / pooled["mins"] * 10000.0
    pooled.to_csv(OUT / "post25_injury_sub_rates_by_age.csv", index=False)

    # Cumulative injury exits at age 26+ per tier
    inj_26 = (
        inj[inj["age_yr"] >= 26]
        .groupby("player_id", as_index=False)["inj_cnt"]
        .sum()
        .rename(columns={"inj_cnt": "inj_26plus"})
    )
    q_inj = qual.merge(inj_26, on="player_id", how="left").fillna({"inj_26plus": 0})
    tier_inj = (
        q_inj.groupby("tier", observed=False)
        .agg(
            n=("player_id", "count"),
            mean_inj=("inj_26plus", "mean"),
            pct_5plus=("inj_26plus", lambda s: (s >= 5).mean() * 100.0),
        )
        .reset_index()
    )

    # Panel B: Dramatic post-25 minute collapses among high-load MF/FW players (10k+ U26 min)
    collapse_names = [
        ("Dele Alli", 1996),
        ("Jack Wilshere", 1992),
        ("Bojan Krkić", 1990),
        ("André Schürrle", 1990),
        ("Saúl Ñíguez", 1994),
        ("Raheem Sterling", 1994),
        ("Eden Hazard", 1991),
        ("Nuri Şahin", 1988),
        ("Aaron Lennon", 1987),
        ("Philippe Coutinho", 1992),
    ]
    c_rows = []
    for name, by in collapse_names:
        m = players[(players["player_key"] == normalize(name)) & (players["birth_year"] == by)]
        if m.empty:
            continue
        r = m.iloc[0]
        avg_21_25 = r["min_21_25"] / 5.0
        # For 1996-born (Dele Alli), 2025 is age 29, so 26-29 covers 4 years (2022-2025)
        avg_26_29 = r["min_26_29"] / 4.0
        drop = (1.0 - avg_26_29 / avg_21_25) * 100.0 if avg_21_25 > 0 else np.nan
        c_rows.append({
            "player": name,
            "u26_minutes": int(r["u26_minutes"]),
            "avg_21_25": avg_21_25,
            "avg_26_29": avg_26_29,
            "drop_pct": drop,
        })
    cdf = pd.DataFrame(c_rows).sort_values("drop_pct", ascending=True).reset_index(drop=True)
    cdf.to_csv(OUT / "post25_availability_collapse_cases.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [1.05, 1.05]})

    # Left panel: Injury exit rate by age (overall & high-load 11k+) + inset bar of 5+ injury exits
    overall_age = (
        pooled.groupby("age_yr", as_index=False)
        .agg(mins=("mins", "sum"), inj=("inj", "sum"))
    )
    overall_age["rate"] = overall_age["inj"] / overall_age["mins"] * 10000.0
    heavy_age = (
        pooled[pooled["tier"].isin(["11k–15k min", "15k+ min"])]
        .groupby("age_yr", as_index=False)
        .agg(mins=("mins", "sum"), inj=("inj", "sum"))
    )
    heavy_age["rate"] = heavy_age["inj"] / heavy_age["mins"] * 10000.0

    ax1.plot(overall_age["age_yr"], overall_age["rate"], color=CYAN, linewidth=2.3,
             marker="o", markersize=5, label="All €10M+ MF/FW cohort")
    ax1.plot(heavy_age["age_yr"], heavy_age["rate"], color=CORAL, linewidth=2.6,
             marker="s", markersize=5, label="Heavy U26 load (11k+ min)")
    ax1.axvline(25.5, color=MUTED, linestyle=":", linewidth=1.2)
    ax1.text(26.1, 5.15, "Rate roughly doubles\nfrom early 20s to 30+", color=WHITE, fontsize=8.5, fontweight="bold")

    ax1.set_xlim(19.7, 32.3)
    ax1.set_ylim(0, 5.9)
    ax1.set_xticks(range(20, 33))
    ax1.set_xlabel("Age", color=MUTED, fontweight="bold")
    ax1.set_ylabel("In-match injury substitutions per 10,000 min", color=MUTED, fontweight="bold")
    ax1.set_title("A. Injury-Forced Substitutions Climb Steeply After 25", loc="left",
                  color=WHITE, fontsize=12.5, fontweight="bold", pad=12)
    ax1.legend(frameon=False, labelcolor=WHITE, fontsize=8.5, loc="lower right")
    style_ax(ax1)

    # Inset in Panel A showing % with 5+ injury exits at 26+ by U26 tier (placed cleanly above age-23 peak)
    inset = ax1.inset_axes([0.04, 0.63, 0.38, 0.32])
    inset.set_facecolor("#162235")
    ix = np.arange(len(tier_inj))
    ibars = inset.bar(ix, tier_inj["pct_5plus"], color=[TIER_COLORS[t] for t in tier_inj["tier"]], width=0.62)
    for b, mean_val in zip(ibars, tier_inj["mean_inj"]):
        h = b.get_height()
        inset.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%",
                   ha="center", va="bottom", color=WHITE, fontsize=7.5, fontweight="bold")
    inset.set_xticks(ix, labels=["<6k", "6-11k", "11-15k", "15k+"], fontsize=7, color=MUTED)
    inset.set_yticks([])
    inset.set_ylim(0, 68)
    inset.set_title("% with 5+ injury exits at 26+", color=GOLD, fontsize=8, fontweight="bold", pad=4)
    for side in ("top", "right", "left"):
        inset.spines[side].set_visible(False)
    inset.spines["bottom"].set_color(GRID)

    # Panel B: Availability collapse dumbbell (avg min/season 21-25 -> 26-29)
    y = np.arange(len(cdf))
    ax2.hlines(y, cdf["avg_26_29"], cdf["avg_21_25"], color=CORAL, linewidth=2.6, alpha=0.8, zorder=2)
    ax2.scatter(cdf["avg_21_25"], y, color=CYAN, s=75, zorder=3, label="Avg min/season (ages 21–25)")
    ax2.scatter(cdf["avg_26_29"], y, color=RED, s=75, zorder=3, label="Avg min/season (ages 26–29)")
    for idx, row in cdf.iterrows():
        ax2.text(
            row["avg_21_25"] + 60, idx,
            f"-{row['drop_pct']:.0f}%  ({row['u26_minutes']/1000:.1f}k U26)",
            va="center", color=WHITE, fontsize=8,
        )
    ax2.set_yticks(y, labels=cdf["player"])
    ax2.set_xlim(-100, cdf["avg_21_25"].max() * 1.38)
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax2.set_xlabel("Top-5 league minutes per season", color=MUTED, fontweight="bold")
    ax2.set_title("B. Severe Availability Collapses After Heavy Early Load", loc="left",
                  color=WHITE, fontsize=12.5, fontweight="bold", pad=12)
    ax2.legend(frameon=False, labelcolor=WHITE, fontsize=8, loc="upper right")
    style_ax(ax2)

    fig.suptitle("Physical Toll After 25: Injury Exits & Sudden Playing-Time Collapses",
                 x=0.05, y=0.98, ha="left", fontsize=17, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             "Selected Top Clubs | attackers & midfielders (GK/DF excluded) | Transfermarkt injury subs (2012+) & FBref minutes",
             fontsize=9.5, color=MUTED, ha="left")
    fig.text(0.05, 0.015,
             "Note: Transfermarkt dataset records in-match injury-forced substitutions in game_events (not off-pitch medical logs); Panel B shows annual Top-5 league minutes.",
             fontsize=8, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.10, wspace=0.30)
    out_path = OUT / "post25-injuries-and-availability-collapse.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# CHART 4: Club Downfall & Top-5 League Exit
# ---------------------------------------------------------------------------
def make_club_downfall_chart(att_mid: pd.DataFrame, players: pd.DataFrame, qual: pd.DataFrame, pv: pd.DataFrame):
    # Classify historical club names from Transfermarkt player_valuations + FBref Top-5 activity
    ELITE_CLUBS = {
        "real madrid", "fc barcelona", "atletico de madrid", "bayern munich",
        "borussia dortmund", "bayer 04 leverkusen", "manchester city", "manchester united",
        "liverpool fc", "chelsea fc", "arsenal fc", "tottenham hotspur",
        "paris saint-germain", "juventus fc", "inter milan", "ac milan", "as roma",
        "ssc napoli", "olympique lyon", "as monaco", "atletico madrid",
    }
    OTHER_TOP5_CLUBS = {
        "losc lille", "vfl wolfsburg", "1.fsv mainz 05", "fulham fc", "everton fc",
        "west ham united", "aston villa", "us lecce", "sevilla fc", "real betis balompie",
        "eintracht frankfurt", "sv werder bremen", "stoke city", "afc bournemouth",
        "crystal palace", "como 1907", "rc strasbourg alsace", "valencia cf",
        "athletic bilbao", "real sociedad",
    }

    def club_tier(club_name: str) -> int:
        # 3 = Elite/UCL Top-5, 2 = Other Top-5, 1 = Non-Top-5 League, 0 = Without Club / Retired
        if pd.isna(club_name):
            return 0
        c = unicodedata.normalize("NFKD", str(club_name)).encode("ascii", "ignore").decode("ascii").casefold().strip()
        if "without club" in c or "retired" in c:
            return 0
        if c in ELITE_CLUBS:
            return 3
        if c in OTHER_TOP5_CLUBS:
            return 2
        return 1

    cases = [
        ("Eden Hazard", 1991),
        ("Raheem Sterling", 1994),
        ("Saúl Ñíguez", 1994),
        ("Philippe Coutinho", 1992),
        ("Wayne Rooney", 1985),
        ("Fernando Torres", 1984),
        ("Mesut Özil", 1988),
        ("André Schürrle", 1990),
        ("Anthony Martial", 1995),
        ("Dele Alli", 1996),
        ("Mario Götze", 1992),
        ("Jack Wilshere", 1992),
    ]
    ages = list(range(21, 33))
    mat = np.zeros((len(cases), len(ages)), dtype=float)
    row_labels = []
    club_records = []

    pv_last = pv.sort_values("date").groupby(["player_id", "age_yr"], as_index=False).last()
    fb_clubs = (
        att_mid.sort_values("minutes", ascending=False)
        .drop_duplicates(["player_key", "birth_year", "age"])
        .set_index(["player_key", "birth_year", "age"])["club"]
        .to_dict()
    )
    for i, (name, by) in enumerate(cases):
        m = players[(players["player_key"] == normalize(name)) & (players["birth_year"] == by)]
        r = m.iloc[0]
        pid = int(r["player_id"])
        pkey = r["player_key"]
        last_age = int(r["tm_last_age"]) if pd.notna(r["tm_last_age"]) else 99
        max_obs_age = min(32, 2025 - by)
        row_labels.append(f"{name} ({r['u26_minutes']/1000:.1f}k)")

        sub = pv_last[pv_last["player_id"] == pid].set_index("age_yr")
        for j, age in enumerate(ages):
            if age > max_obs_age:
                mat[i, j] = np.nan
                continue
            if age > last_age:
                tier_val = 0
                cname = "Retired / Inactive"
            elif age in sub.index:
                cname = sub.loc[age, "current_club_name"]
                tier_val = club_tier(cname)
            elif (pkey, by, age) in fb_clubs:
                cname = fb_clubs[(pkey, by, age)]
                tier_val = club_tier(cname)
            elif age == last_age and pd.notna(r["current_club_name"]):
                cname = r["current_club_name"]
                tier_val = club_tier(cname)
            else:
                tier_val = 0
                cname = "No record"
            mat[i, j] = tier_val
            club_records.append({"player": name, "age": age, "club": cname, "tier": tier_val})

    pd.DataFrame(club_records).to_csv(OUT / "post25_club_downfall_matrix.csv", index=False)

    # Panel B: Mean Top-5 minutes (incl. 0 if exited Top-5) & Active % across age 23-33
    grid = (
        pd.MultiIndex.from_frame(
            qual[["player_key", "birth_year", "tier"]]
            .loc[qual.index.repeat(11)]
            .assign(age=np.tile(range(23, 34), len(qual)))
        )
        .to_frame(index=False)
    )
    grid = grid[grid["age"] <= (2025 - grid["birth_year"])]
    fb_age = att_mid.groupby(["player_key", "birth_year", "age"], as_index=False)["minutes"].sum()
    grid = grid.merge(fb_age, on=["player_key", "birth_year", "age"], how="left")
    grid["minutes"] = grid["minutes"].fillna(0)
    mean_min = grid.groupby(["tier", "age"], observed=False)["minutes"].mean().reset_index()
    mean_min.to_csv(OUT / "post25_mean_top5_minutes_by_age.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Heatmap
    cmap = ListedColormap([RED, CORAL, CYAN, GOLD])
    cmap.set_bad(color="#1a2436")
    masked = np.ma.masked_invalid(mat)
    ax1.imshow(masked, cmap=cmap, vmin=0, vmax=3, aspect="auto")

    ax1.set_xticks(np.arange(len(ages)), labels=[str(a) for a in ages])
    ax1.set_yticks(np.arange(len(row_labels)), labels=row_labels)
    ax1.axvline(4.5, color=BG, linewidth=2.8)  # boundary between age 25 and 26
    ax1.set_xticks(np.arange(-0.5, len(ages), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(cases), 1), minor=True)
    ax1.grid(which="minor", color=BG, linewidth=2)
    ax1.tick_params(which="minor", length=0)
    ax1.tick_params(colors=WHITE, length=0, pad=7)
    for side in ("top", "right", "left", "bottom"):
        ax1.spines[side].set_visible(False)
    ax1.set_xlabel("Age (vertical line = turning 26)", color=MUTED, fontweight="bold")
    ax1.set_title("A. Club Tier Descent Among High-Load Stars (U26 Min in Labels)", loc="left",
                  color=WHITE, fontsize=12.5, fontweight="bold", pad=12)

    legend_patches = [
        Patch(facecolor=GOLD, label="Elite / UCL Contender Club"),
        Patch(facecolor=CYAN, label="Mid / Lower Top-5 Club"),
        Patch(facecolor=CORAL, label="Non-Top-5 League (TR/BRA/MLS/NL/GR/etc.)"),
        Patch(facecolor=RED, label="Without Club / Retired"),
        Patch(facecolor="#1a2436", label="Age Not Yet Reached (in 2025/26)"),
    ]
    ax1.legend(handles=legend_patches, frameon=False, labelcolor=WHITE, fontsize=7.8,
               loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2)

    # Panel B: Mean Top-5 Minutes (including 0 when exited Top-5)
    for tier in TIER_LABELS:
        sub = mean_min[mean_min["tier"] == tier]
        ax2.plot(sub["age"], sub["minutes"], color=TIER_COLORS[tier],
                 linewidth=2.6, marker="o", markersize=5, label=f"{tier} (U26)")
    ax2.axvline(25.5, color=MUTED, linestyle=":", linewidth=1.2)

    s15 = mean_min[mean_min["tier"] == "15k+ min"].set_index("age")["minutes"]
    ax2.annotate(
        f"15k+ falls from {s15.loc[24]:,.0f} min (age 24)\nto {s15.loc[32]:,.0f} min (age 32): -{(1-s15.loc[32]/s15.loc[24])*100:.0f}%",
        xy=(32, s15.loc[32]), xytext=(27.2, 2320),
        color=CORAL, fontsize=8.5, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.2},
    )

    ax2.set_xlim(22.7, 33.3)
    ax2.set_ylim(0, 2800)
    ax2.set_xticks(range(23, 34))
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax2.set_xlabel("Age", color=MUTED, fontweight="bold")
    ax2.set_ylabel("Mean Top-5 league minutes (0 if exited)", color=MUTED, fontweight="bold")
    ax2.set_title("B. Cohort Top-5 Playing-Time Erosion (Includes League Exits)", loc="left",
                  color=WHITE, fontsize=12.5, fontweight="bold", pad=12)
    ax2.legend(frameon=False, labelcolor=WHITE, fontsize=8.5, loc="lower left")
    style_ax(ax2)

    fig.suptitle("Downfall in Clubs & Top-5 Survival After Heavy Early Minutes",
                 x=0.05, y=0.98, ha="left", fontsize=17, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             "Top-5 attackers & midfielders (GK/DF excluded) | historical Transfermarkt club records & FBref 1999–2026 seasons",
             fontsize=9.5, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.17, wspace=0.20)
    out_path = OUT / "post25-club-downfall-trajectories.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# CHART 5: Ironmen vs. Early Retirements
# ---------------------------------------------------------------------------
def make_retirement_chart(players: pd.DataFrame, pv: pd.DataFrame):
    # Top 35 heaviest U26 MF/FW players born 1983-1996
    top35 = players[players["birth_year"].between(1983, 1996)].nlargest(35, "u26_minutes").copy()

    def fate(row):
        last_t5 = row["last_top5_age"] if pd.notna(row["last_top5_age"]) else 25
        tm_age = row["tm_last_age"] if pd.notna(row["tm_last_age"]) else last_t5
        if (last_t5 <= 29) or (tm_age <= 31 and row["birth_year"] <= 1993):
            return "Early Exit / Retired ≤31"
        if row["post25_minutes"] < 12000:
            return "Sharp Post-25 Drop"
        return "Sustained Ironman"

    top35["fate"] = top35.apply(fate, axis=1)
    top35.to_csv(OUT / "post25_top35_u26_ironmen_vs_burnouts.csv", index=False)

    # Panel B: Career runway (Debut age -> Peak MV age -> Last Top-5 / TM Last Age)
    span_names = [
        ("Bojan Krkić", 1990),
        ("André Schürrle", 1990),
        ("Dele Alli", 1996),
        ("Jack Wilshere", 1992),
        ("Aaron Lennon", 1987),
        ("Eden Hazard", 1991),
        ("Raheem Sterling", 1994),
        ("Saúl Ñíguez", 1994),
        ("Samir Nasri", 1987),
        ("Wayne Rooney", 1985),
        ("Gareth Bale", 1989),
        ("Karim Benzema", 1987),
        ("Lionel Messi", 1987),
        ("Cristiano Ronaldo", 1985),
    ]
    peak_ages = (
        pv.loc[pv.groupby("player_id")["market_value_in_eur"].idxmax(), ["player_id", "age"]]
        .rename(columns={"age": "peak_mv_age"})
    )
    span_df = players.merge(peak_ages, on="player_id", how="left")
    rows = []
    for name, by in span_names:
        m = span_df[(span_df["player_key"] == normalize(name)) & (span_df["birth_year"] == by)]
        if m.empty:
            continue
        r = m.iloc[0]
        last_t5 = float(r["last_top5_age"]) if pd.notna(r["last_top5_age"]) else 25.0
        tm_last = float(r["tm_last_age"]) if pd.notna(r["tm_last_age"]) else last_t5
        rows.append({
            "player": name,
            "u26_minutes": int(r["u26_minutes"]),
            "debut_age": float(r["debut_age"]),
            "peak_mv_age": float(r["peak_mv_age"]) if pd.notna(r["peak_mv_age"]) else np.nan,
            "last_top5_age": last_t5,
            "tm_last_age": tm_last,
            "still_active_2025": pd.notna(r["last_season_num"]) and int(r["last_season_num"]) >= 2025,
            "is_ironman": name in ("Karim Benzema", "Lionel Messi", "Cristiano Ronaldo"),
        })
    sdf = pd.DataFrame(rows)
    sdf.to_csv(OUT / "post25_career_runway_comparison.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8.2), gridspec_kw={"width_ratios": [1.1, 1.0]})

    fate_colors = {
        "Early Exit / Retired ≤31": RED,
        "Sharp Post-25 Drop": GOLD,
        "Sustained Ironman": CYAN,
    }
    for f_label, color in fate_colors.items():
        sub = top35[top35["fate"] == f_label]
        ax1.scatter(sub["u26_minutes"], sub["post25_minutes"], s=85, color=color,
                    edgecolors=BG, linewidths=0.8, alpha=0.92, label=f"{f_label} (n={len(sub)})", zorder=3)

    # Diagonal reference line: Post-25 = U26
    x_min = max(14000, float(top35["u26_minutes"].min()) - 600)
    x_max = float(top35["u26_minutes"].max()) + 1300
    lims = [x_min, x_max]
    ax1.plot(lims, lims, color=MUTED, linestyle="--", linewidth=1.2, alpha=0.7)
    ax1.text(x_max - 400, x_max - 1000, "Post-25 = U26", color=MUTED, fontsize=8, rotation=24, ha="right")

    annotate_list = {
        "Cristiano Ronaldo": (6, 4),
        "Lionel Messi": (6, 4),
        "Antoine Griezmann": (6, -10),
        "Koke": (6, 4),
        "Karim Benzema": (6, 4),
        "Wayne Rooney": (-36, 9),
        "Aaron Lennon": (6, -6),
        "Raheem Sterling": (6, -4),
        "Saúl Ñíguez": (-42, -11),
        "Samir Nasri": (-36, 8),
        "André Schürrle": (6, -4),
        "Cesc Fàbregas": (6, 4),
        "Fernando Torres": (6, -12),
        "Paul Pogba": (6, 4),
        "Thomas Müller": (6, 4),
        "Sergio Agüero": (6, -8),
        "Bojan Krkić": (6, 4),
    }
    for _, row in top35.iterrows():
        if row["player"] in annotate_list:
            dx, dy = annotate_list[row["player"]]
            ax1.annotate(
                row["player"], (row["u26_minutes"], row["post25_minutes"]),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=7.8, color=WHITE, fontweight="bold" if row["fate"] == "Early Exit / Retired ≤31" else "normal",
            )

    ax1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(-1000, 34000)
    ax1.set_xlabel("Top-club minutes before age 26", color=MUTED, fontweight="bold")
    ax1.set_ylabel("Top-5 league minutes at age 26+", color=MUTED, fontweight="bold")
    ax1.set_title("A. Top 35 Heaviest U26 Top-Club MF/FW: Two Divergent Fates", loc="left",
                  color=WHITE, fontsize=12.5, fontweight="bold", pad=12)
    ax1.legend(frameon=False, labelcolor=WHITE, fontsize=8.5, loc="upper left")
    style_ax(ax1)

    # Panel B: Career runway (Debut -> Peak MV -> Last Top-5 -> Last Pro Season)
    y = np.arange(len(sdf))
    for idx, row in sdf.iterrows():
        bar_col = CYAN if row["is_ironman"] else CORAL
        ax2.hlines(idx, row["debut_age"], row["tm_last_age"], color=bar_col, linewidth=2.8, alpha=0.82, zorder=2)
        ax2.scatter(row["debut_age"], idx, color=WHITE, s=45, zorder=3)
        if pd.notna(row["peak_mv_age"]):
            ax2.scatter(row["peak_mv_age"], idx, color=GOLD, marker="D", s=48, zorder=4)
        ax2.scatter(row["last_top5_age"], idx, color=VIOLET, s=55, zorder=4)
        ax2.scatter(row["tm_last_age"], idx, color=RED if not row["is_ironman"] else CYAN, marker="X", s=65, zorder=5)
        end_tag = f"Age {int(row['tm_last_age'])}*" if row["still_active_2025"] else f"End {int(row['tm_last_age'])}"
        ax2.text(
            row["tm_last_age"] + 0.4, idx,
            f"{end_tag}  ({row['u26_minutes']/1000:.1f}k U26)",
            va="center", color=WHITE, fontsize=7.8,
        )

    ax2.axhline(len(sdf) - 3.5, color=GRID, linestyle="--", linewidth=1.2)
    ax2.set_yticks(y, labels=sdf["player"])
    ax2.set_xlim(15.5, 45.5)
    ax2.set_xticks(range(16, 43, 2))
    ax2.set_xlabel("Age", color=MUTED, fontweight="bold")
    ax2.set_title("B. Compressed Career Runways: Early Burnouts vs. Ironmen", loc="left",
                  color=WHITE, fontsize=12.5, fontweight="bold", pad=12)
    handles_b = [
        Line2D([0], [0], marker="o", linestyle="none", color=WHITE, markersize=6, label="Top-5 debut age"),
        Line2D([0], [0], marker="D", linestyle="none", color=GOLD, markersize=6, label="Peak market-value age"),
        Line2D([0], [0], marker="o", linestyle="none", color=VIOLET, markersize=6, label="Last Top-5 league age"),
        Line2D([0], [0], marker="X", linestyle="none", color=RED, markersize=7, label="Last pro season age (TM)"),
    ]
    ax2.legend(handles=handles_b, frameon=False, labelcolor=WHITE, fontsize=7.8, loc="lower right")
    style_ax(ax2)

    fig.suptitle("Early Retirements & Shortened Primes After Extreme Under-26 Workload",
                 x=0.05, y=0.98, ha="left", fontsize=17, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             "Top-5 attackers & midfielders (GK/DF excluded) | born 1983–1996 | FBref 1999–2026 & Transfermarkt career records",
             fontsize=9.5, color=MUTED, ha="left")
    fig.text(0.05, 0.015,
             "Note: 'End XX' = last recorded Transfermarkt season; 'Age XX*' = still active in 2025/26 (outside Top-5 leagues for Sterling/Saúl).",
             fontsize=8, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.10, wspace=0.28)
    out_path = OUT / "post25-ironmen-vs-early-retirements.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    att_mid, players, qual, pv, inj, apps = load_data()
    print(f"Loaded {len(att_mid):,} MF+FW season rows | {len(players):,} matched players | {len(qual):,} complete-cohort €10M+ players")
    make_market_value_chart(players, qual, pv)
    make_intensity_chart(att_mid, qual)
    make_injury_chart(att_mid, players, qual, inj, apps)
    make_club_downfall_chart(att_mid, players, qual, pv)
    make_retirement_chart(players, pv)


if __name__ == "__main__":
    main()
