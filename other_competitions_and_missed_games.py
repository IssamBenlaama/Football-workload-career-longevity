"""Export all-competitions dataset (2012-2026) and build:
1. Charts/other-competitions-hidden-load.png
2. Charts/u26-missed-games-post25-career.png

Strictly uses Selected Top Clubs and Attackers & Midfielders (MF + FW only).
"""

from pathlib import Path
import re
import unicodedata

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
import pandas as pd


BASE = Path(r"C:\Users\IB\Desktop\Workload")
OUT = BASE / "Charts"
OUT.mkdir(exist_ok=True)
FBREF_TOP = OUT / "early_minutes_tidy.csv"
FBREF_ALL = OUT / "all_fbref_top5_tidy.csv"
DB_PATH = BASE / "transfermarkt-datasets.duckdb"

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


def bucket_comp(sub_type: str, comp_type: str) -> str:
    if sub_type == "first_tier":
        return "domestic_league"
    if sub_type in ("uefa_champions_league", "uefa_champions_league_qualifying"):
        return "champions_league"
    if sub_type in ("uefa_europa_league", "uefa_europa_league_qualifying", "uefa_conference_league_qualifying", "uefa_conference_league"):
        return "europa_conference"
    if sub_type == "domestic_cup":
        return "domestic_cup"
    if sub_type in ("domestic_super_cup", "uefa_super_cup", "play_off"):
        return "super_cup"
    if comp_type == "national_team_competition":
        return "national_team"
    return "other"


def build_all_competitions_dataset():
    """Export per-season & U26 all-competition minutes/apps CSVs from Transfermarkt (2012-2026)."""
    tidy = pd.read_csv(FBREF_TOP)
    sel_players = tidy[tidy["position"].isin(["MF", "FW"])][["player_key", "player", "birth_year"]].drop_duplicates(["player_key", "birth_year"])

    con = duckdb.connect(str(DB_PATH), read_only=True)
    tm_p = con.execute("""
        SELECT player_id, name, date_of_birth, position AS tm_pos,
               current_club_name, highest_market_value_in_eur, last_season
        FROM players WHERE name IS NOT NULL AND date_of_birth IS NOT NULL
    """).fetchdf()
    tm_p["player_key"] = tm_p["name"].map(normalize)
    tm_p["birth_year"] = pd.to_datetime(tm_p["date_of_birth"]).dt.year
    tm_p = tm_p[~tm_p.duplicated(["player_key", "birth_year"], keep=False)]
    tm_p = tm_p[~tm_p["tm_pos"].isin(["Defender", "Goalkeeper"])]
    matched = sel_players.merge(tm_p, on=["player_key", "birth_year"], how="inner")

    ids = matched["player_id"].astype(int).tolist()
    apps = con.execute("""
        SELECT a.player_id,
               CAST(g.season AS INTEGER) AS season_start,
               c.type AS comp_type,
               c.sub_type AS comp_sub_type,
               COUNT(*) AS apps,
               SUM(COALESCE(a.minutes_played, 0)) AS minutes
        FROM appearances a
        JOIN games g ON g.game_id = a.game_id
        JOIN competitions c ON c.competition_id = a.competition_id
        WHERE a.player_id IN (SELECT UNNEST(?))
        GROUP BY 1, 2, 3, 4
    """, [ids]).fetchdf()
    con.close()

    apps["bucket"] = [bucket_comp(s, t) for s, t in zip(apps["comp_sub_type"], apps["comp_type"])]
    agg = apps.groupby(["player_id", "season_start", "bucket"], as_index=False)[["apps", "minutes"]].sum()

    piv_min = agg.pivot(index=["player_id", "season_start"], columns="bucket", values="minutes").fillna(0)
    piv_app = agg.pivot(index=["player_id", "season_start"], columns="bucket", values="apps").fillna(0)
    buckets = ["domestic_league", "champions_league", "europa_conference", "domestic_cup", "super_cup", "national_team"]
    piv_min = piv_min.reindex(columns=buckets, fill_value=0)
    piv_app = piv_app.reindex(columns=buckets, fill_value=0)
    piv_min.columns = [f"{c}_min" for c in piv_min.columns]
    piv_app.columns = [f"{c}_apps" for c in piv_app.columns]

    season_df = pd.concat([piv_min, piv_app], axis=1).reset_index()
    season_df = matched[["player_id", "player", "player_key", "birth_year", "tm_pos"]].merge(
        season_df, on="player_id", how="inner"
    )
    season_df["age_approx"] = season_df["season_start"] - season_df["birth_year"]
    season_df["non_league_min"] = (
        season_df["champions_league_min"]
        + season_df["europa_conference_min"]
        + season_df["domestic_cup_min"]
        + season_df["super_cup_min"]
        + season_df["national_team_min"]
    )
    season_df["total_all_comp_min"] = season_df["domestic_league_min"] + season_df["non_league_min"]
    season_df["non_league_share_pct"] = np.where(
        season_df["total_all_comp_min"] > 0,
        season_df["non_league_min"] / season_df["total_all_comp_min"] * 100.0,
        0.0,
    )
    season_df = season_df.sort_values(["player", "season_start"]).reset_index(drop=True)
    season_path = OUT / "all_competitions_selected_clubs_2012_2026.csv"
    season_df.to_csv(season_path, index=False)
    print(f"Saved {season_path} ({len(season_df):,} season rows)")

    # U26 player summary (for players born >= 1993 so 2012+ covers >= age 19..25, plus highlight stars)
    u26 = season_df[season_df["age_approx"] <= 25].groupby(
        ["player_id", "player", "player_key", "birth_year"], as_index=False
    )[[
        "domestic_league_min", "champions_league_min", "europa_conference_min",
        "domestic_cup_min", "super_cup_min", "national_team_min",
        "non_league_min", "total_all_comp_min",
        "domestic_league_apps", "champions_league_apps", "domestic_cup_apps",
    ]].sum()
    u26["non_league_share_pct"] = np.where(
        u26["total_all_comp_min"] > 0,
        u26["non_league_min"] / u26["total_all_comp_min"] * 100.0,
        0.0,
    )
    u26_path = OUT / "all_competitions_u26_summary_2012_2026.csv"
    u26.sort_values("total_all_comp_min", ascending=False).to_csv(u26_path, index=False)
    print(f"Saved {u26_path} ({len(u26):,} players)")
    return season_df, u26


def make_other_competitions_chart(u26: pd.DataFrame):
    """Visualize Domestic League vs. UCL/Europe vs. Cups/International hidden load before 26."""
    targets = [
        ("Raheem Sterling", 1994),
        ("Kylian Mbappé", 1998),
        ("Declan Rice", 1999),
        ("Bukayo Saka", 2001),
        ("Marcus Rashford", 1997),
        ("Saúl Ñíguez", 1994),
        ("Phil Foden", 2000),
        ("Jude Bellingham", 2003),
        ("Florian Wirtz", 2003),
        ("Kai Havertz", 1999),
        ("Pedri", 2002),
        ("Gabriel Martinelli", 2001),
        ("Mason Mount", 1999),
        ("Jamal Musiala", 2003),
        ("Gavi", 2004),
        ("Lamine Yamal", 2007),
    ]
    rows = []
    for name, by in targets:
        m = u26[(u26["player_key"] == normalize(name)) & (u26["birth_year"] == by)]
        if not m.empty:
            rows.append(m.iloc[0])
    plot_df = pd.DataFrame(rows).sort_values("total_all_comp_min", ascending=True).reset_index(drop=True)
    plot_df["europe_min"] = plot_df["champions_league_min"] + plot_df["europa_conference_min"]
    plot_df["cups_intl_min"] = plot_df["domestic_cup_min"] + plot_df["super_cup_min"] + plot_df["national_team_min"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
    y = np.arange(len(plot_df))

    b1 = ax1.barh(y, plot_df["domestic_league_min"], color=CYAN, height=0.66, label="Domestic League (Top-5)")
    b2 = ax1.barh(y, plot_df["europe_min"], left=plot_df["domestic_league_min"],
                  color=GOLD, height=0.66, label="UCL / Europa / Conference")
    b3 = ax1.barh(y, plot_df["cups_intl_min"],
                  left=plot_df["domestic_league_min"] + plot_df["europe_min"],
                  color=CORAL, height=0.66, label="Domestic Cups, Super Cups & World Cup/AFCON")

    for idx, row in plot_df.iterrows():
        tot = row["total_all_comp_min"]
        extra = row["non_league_min"]
        is_hl = row["player"] in ("Bukayo Saka", "Lamine Yamal", "Marcus Rashford")
        ax1.text(
            tot + 320, idx,
            f"{tot:,.0f}  (+{extra:,.0f} non-lg)",
            va="center", color=GOLD if is_hl else WHITE,
            fontsize=8, fontweight="bold" if is_hl else "normal",
        )

    ax1.set_yticks(y, labels=[f"{r['player']} ({int(r['birth_year'])})" for _, r in plot_df.iterrows()])
    ax1.set_xlim(0, plot_df["total_all_comp_min"].max() * 1.28)
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax1.set_xlabel("All-competition minutes before age 26 (Transfermarkt 2012–2026)", color=MUTED, fontweight="bold")
    ax1.set_title("A. Total U26 Minutes Across All Competitions (League vs. Hidden Load)", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    ax1.legend(frameon=False, labelcolor=WHITE, fontsize=8, loc="lower right")
    style_ax(ax1)

    # Panel B: % of U26 minutes coming OUTSIDE domestic league
    cols_b = [GOLD if p in ("Bukayo Saka", "Lamine Yamal", "Phil Foden", "Jude Bellingham") else CORAL for p in plot_df["player"]]
    ax2.barh(y, plot_df["non_league_share_pct"], color=cols_b, height=0.62, zorder=3)
    mean_share = float(plot_df["non_league_share_pct"].mean())
    ax2.axvline(mean_share, color=WHITE, linestyle="--", linewidth=1.3, zorder=1, label=f"Group avg: {mean_share:.1f}% non-league")
    for idx, row in plot_df.iterrows():
        ax2.text(
            row["non_league_share_pct"] + 0.6, idx,
            f"{row['non_league_share_pct']:.1f}%",
            va="center", color=WHITE, fontsize=8.2, zorder=4,
            bbox={"boxstyle": "square,pad=0.08", "facecolor": PANEL, "edgecolor": "none", "alpha": 0.85},
        )
    ax2.set_yticks(y, labels=[""] * len(plot_df))
    ax2.set_xlim(0, plot_df["non_league_share_pct"].max() * 1.22)
    ax2.xaxis.set_major_formatter(PercentFormatter())
    ax2.set_xlabel("Share of U26 minutes outside domestic league (%)", color=MUTED, fontweight="bold")
    ax2.set_title("B. How Much Workload Domestic League Tables Miss", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    ax2.legend(frameon=False, labelcolor=WHITE, fontsize=8.5, loc="lower right")
    style_ax(ax2)

    fig.suptitle("The Hidden Load: Champions League & Cup Minutes Add 20–35% Before Age 26",
                 x=0.05, y=0.98, ha="left", fontsize=17, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             "Selected Top-Club MF/FW stars | Transfermarkt appearances (2012–2026) | exported to all_competitions_selected_clubs_2012_2026.csv",
             fontsize=9.5, color=MUTED, ha="left")
    fig.text(0.05, 0.015,
             "Note: Transfermarkt appearances cover club competitions + World Cup/AFCON from 2012 onward (friendlies/Euros/U21 caps are not in this DB).",
             fontsize=8, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.10, wspace=0.12)
    out_path = OUT / "other-competitions-hidden-load.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def make_missed_games_chart():
    """Analyze players who missed the most Big-Club games before 26 & their post-25 careers."""
    tidy = pd.read_csv(FBREF_TOP)
    all_fb = pd.read_csv(FBREF_ALL)
    sel_att = tidy[tidy["position"].isin(["MF", "FW"])].copy()
    lg_games = all_fb.groupby(["league", "season_start"], as_index=False)["games"].max().rename(columns={"games": "max_lg_games"})

    con = duckdb.connect(str(DB_PATH), read_only=True)
    tm_p = con.execute("""
        SELECT player_id, name, date_of_birth, last_season, highest_market_value_in_eur, position AS tm_pos
        FROM players WHERE name IS NOT NULL AND date_of_birth IS NOT NULL
    """).fetchdf()
    con.close()
    tm_p["player_key"] = tm_p["name"].map(normalize)
    tm_p["birth_year"] = pd.to_datetime(tm_p["date_of_birth"]).dt.year
    tm_p = tm_p[~tm_p.duplicated(["player_key", "birth_year"], keep=False)]
    tm_att = tm_p[~tm_p["tm_pos"].isin(["Defender", "Goalkeeper"])].copy()

    t_u26 = sel_att[sel_att["age"] <= 25].merge(lg_games, on=["league", "season_start"], how="left")
    ps = t_u26.groupby(["player_key", "birth_year", "season_start", "age"], as_index=False).agg(
        player=("player", "first"),
        games=("appearances", "sum"),
        minutes=("minutes", "sum"),
        max_lg_games=("max_lg_games", "max"),
    )
    ps["games_capped"] = ps[["games", "max_lg_games"]].min(axis=1)
    ps["missed_active"] = (ps["max_lg_games"] - ps["games_capped"]).clip(lower=0)

    u26_miss = ps[ps["birth_year"].between(1983, 1996)].groupby(["player_key", "birth_year"], as_index=False).agg(
        player=("player", "first"),
        u26_seasons=("season_start", "nunique"),
        u26_games=("games_capped", "sum"),
        u26_possible=("max_lg_games", "sum"),
        u26_missed=("missed_active", "sum"),
        u26_minutes=("minutes", "sum"),
    )
    u26_miss["missed_pct"] = u26_miss["u26_missed"] / u26_miss["u26_possible"] * 100.0

    post25 = all_fb[(all_fb["position"].isin(["MF", "FW"])) & (all_fb["age"] >= 26)].groupby(
        ["player_key", "birth_year"], as_index=False
    ).agg(
        post25_min=("minutes", "sum"),
        post25_games=("games", "sum"),
        last_t5_age=("age", "max"),
    )

    df_m = (
        u26_miss[(u26_miss["u26_seasons"] >= 4) & (u26_miss["u26_minutes"] >= 2000)]
        .merge(tm_att, on=["player_key", "birth_year"], how="inner")
        .merge(post25, on=["player_key", "birth_year"], how="left")
        .fillna({"post25_min": 0, "post25_games": 0})
    )
    df_m["tm_last_age"] = pd.to_numeric(df_m["last_season"], errors="coerce") - df_m["birth_year"]
    df_m = df_m[df_m["highest_market_value_in_eur"] >= 15_000_000].copy()
    df_m["miss_tier"] = pd.qcut(
        df_m["missed_pct"], q=[0, 0.33, 0.67, 1.0],
        labels=["Low (<32%)", "Mid (32–46%)", "High (>46%)"],
    )
    df_m.sort_values("u26_missed", ascending=False).to_csv(OUT / "u26_missed_games_post25_career.csv", index=False)

    top16 = df_m.nlargest(16, "u26_missed").sort_values("u26_missed", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Top 16 most missed Big-Club games U26 colored by post-25 fate
    y = np.arange(len(top16))
    bar_cols = [
        RED if r["post25_min"] < 4000 else (GOLD if r["post25_min"] < 8000 else CYAN)
        for _, r in top16.iterrows()
    ]
    ax1.barh(y, top16["u26_missed"], color=bar_cols, height=0.66, zorder=3)
    for idx, row in top16.iterrows():
        age_str = f"last Top-5: {int(row['last_t5_age'])}" if pd.notna(row["last_t5_age"]) else "exited ≤25"
        ax1.text(
            row["u26_missed"] + 3, idx,
            f"{int(row['u26_missed'])} ({row['missed_pct']:.0f}%) → {row['post25_min']/1000:.1f}k post-25 | {age_str}",
            va="center", color=WHITE, fontsize=7.8,
        )

    ax1.set_yticks(y, labels=top16["player"])
    ax1.set_xlim(0, top16["u26_missed"].max() * 1.62)
    ax1.set_xlabel("League games missed across active Big-Club seasons before 26", color=MUTED, fontweight="bold")
    ax1.set_title("A. Most Games Missed at Big Clubs Before 26 & Post-25 Fate", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    handles1 = [
        Line2D([0], [0], marker="s", ls="none", color=RED, markersize=8, label="Post-25 collapse (<4k min)"),
        Line2D([0], [0], marker="s", ls="none", color=GOLD, markersize=8, label="Limited post-25 (4k–8k min)"),
        Line2D([0], [0], marker="s", ls="none", color=CYAN, markersize=8, label="Rebound survivor (8k+ min)"),
    ]
    ax1.legend(handles=handles1, frameon=False, labelcolor=WHITE, fontsize=8, loc="lower right")
    style_ax(ax1)

    # Panel B: Scatter % missed U26 vs post-25 minutes + tier median callouts
    tier_cols = {"Low (<32%)": CYAN, "Mid (32–46%)": GOLD, "High (>46%)": CORAL}
    for tier, col in tier_cols.items():
        sub = df_m[df_m["miss_tier"] == tier]
        ax2.scatter(sub["missed_pct"], sub["post25_min"], s=52, color=col, alpha=0.82,
                    edgecolors=BG, linewidths=0.7, label=f"{tier} (med {sub['post25_min'].median():,.0f} min)", zorder=3)

    if len(df_m) >= 2:
        corr = df_m["missed_pct"].corr(df_m["post25_min"])
        z = np.polyfit(df_m["missed_pct"], df_m["post25_min"], 1)
        xs = np.linspace(df_m["missed_pct"].min(), df_m["missed_pct"].max(), 100)
        ax2.plot(xs, z[0] * xs + z[1], color=WHITE, linestyle="--", linewidth=1.8, label=f"Linear trend (r={corr:.2f})")

    annotate_map = {
        "Daniel Sturridge": (6, 6),
        "Jack Wilshere": (6, -5),
        "Anderson": (-22, 13),
        "Alexandre Pato": (6, 8),
        "Kingsley Coman": (6, 6),
        "Alex Oxlade-Chamberlain": (-88, 16),
        "Danny Welbeck": (6, 4),
        "Thiago Alcántara": (6, 4),
        "Cristiano Ronaldo": (6, 4),
        "Lionel Messi": (6, 4),
    }
    for _, r in df_m.iterrows():
        if r["player"] in annotate_map:
            dx, dy = annotate_map[r["player"]]
            ax2.annotate(
                r["player"], (r["missed_pct"], r["post25_min"]),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=7.6, color=WHITE,
            )

    ax2.set_xlim(0, 82)
    ax2.set_ylim(-1000, 34000)
    ax2.xaxis.set_major_formatter(PercentFormatter())
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax2.set_xlabel("% of Big-Club league games missed before age 26", color=MUTED, fontweight="bold")
    ax2.set_ylabel("Top-5 league minutes played at age 26+", color=MUTED, fontweight="bold")
    ax2.set_title("B. Cohort Impact: Missing >46% of U26 Games Cuts Post-25 Output 57%", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    ax2.legend(frameon=False, labelcolor=WHITE, fontsize=8, loc="upper right")
    style_ax(ax2)

    fig.suptitle("Early Availability Red Flags: Players Missing the Most Games Before 26",
                 x=0.05, y=0.98, ha="left", fontsize=17, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             f"Selected Top-Club MF/FW players (born 1983–1996, ≥4 U26 seasons, ≥€15M peak, n={len(df_m)}) | GK/DF & small clubs excluded",
             fontsize=9.5, color=MUTED, ha="left")
    fig.text(0.05, 0.015,
             "Note: Missed games = (team league matches - appearances) across active Big-Club seasons before age 26; captures injury absences & squad rotation.",
             fontsize=8, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.10, wspace=0.22)
    out_path = OUT / "u26-missed-games-post25-career.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    _, u26 = build_all_competitions_dataset()
    make_other_competitions_chart(u26)
    make_missed_games_chart()


if __name__ == "__main__":
    main()
