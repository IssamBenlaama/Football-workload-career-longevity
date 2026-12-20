"""Build Charts/other-competitions-injury-report.png paired with other-competitions-hidden-load.png.

Shows Transfermarkt in-match injury substitutions (league vs. UCL/cups) and
total club matches missed across all competitions for the 16 profiled stars.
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


BASE = Path(__file__).resolve().parent
OUT = BASE / "Charts"
OUT.mkdir(exist_ok=True)
DB_PATH = BASE / "transfermarkt-datasets.duckdb"
U26_ALL_COMP = OUT / "all_competitions_u26_summary_2012_2026.csv"

BG = "#101827"
PANEL = "#111b2b"
WHITE = "#f5f7fb"
MUTED = "#9ba8b8"
GRID = "#263449"
GOLD = "#ffd166"
CYAN = "#45c4d2"
CORAL = "#f28a67"
RED = "#ef6461"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "savefig.facecolor": BG,
})

TARGETS = [
    ("Declan Rice", 1999),
    ("Kai Havertz", 1999),
    ("Raheem Sterling", 1994),
    ("Kylian Mbappé", 1998),
    ("Saúl Ñíguez", 1994),
    ("Marcus Rashford", 1997),
    ("Bukayo Saka", 2001),
    ("Jude Bellingham", 2003),
    ("Phil Foden", 2000),
    ("Florian Wirtz", 2003),
    ("Pedri", 2002),
    ("Mason Mount", 1999),
    ("Gabriel Martinelli", 2001),
    ("Jamal Musiala", 2003),
    ("Gavi", 2004),
    ("Lamine Yamal", 2007),
]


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


def main():
    u26 = pd.read_csv(U26_ALL_COMP)
    t_df = pd.DataFrame(TARGETS, columns=["player_label", "birth_year"])
    t_df["player_key"] = t_df["player_label"].map(normalize)

    matched = t_df.merge(
        u26[["player_id", "player_key", "birth_year", "total_all_comp_min", "non_league_min", "non_league_share_pct"]],
        on=["player_key", "birth_year"],
        how="inner",
    )
    pids = matched["player_id"].astype(int).tolist()

    con = duckdb.connect(str(DB_PATH), read_only=True)
    inj = con.execute("""
        SELECT ge.player_id,
               COUNT(*) AS total_inj_subs,
               SUM(CASE WHEN c.sub_type = 'first_tier' THEN 1 ELSE 0 END) AS league_inj_subs,
               SUM(CASE WHEN c.sub_type != 'first_tier' THEN 1 ELSE 0 END) AS cup_ucl_inj_subs
        FROM game_events ge
        JOIN games g ON g.game_id = ge.game_id
        JOIN competitions c ON c.competition_id = g.competition_id
        WHERE ge.player_id IN (SELECT UNNEST(?))
          AND ge.type = 'Substitutions'
          AND LOWER(ge.description) LIKE '%injur%'
        GROUP BY 1
    """, [pids]).fetchdf()

    apps_s = con.execute("""
        SELECT a.player_id, g.season, a.player_club_id AS club_id,
               COUNT(DISTINCT a.game_id) AS player_apps
        FROM appearances a
        JOIN games g ON g.game_id = a.game_id
        WHERE a.player_id IN (SELECT UNNEST(?))
        GROUP BY 1, 2, 3
    """, [pids]).fetchdf()

    club_games_cnt = con.execute("""
        SELECT g.season, cg.club_id, COUNT(DISTINCT cg.game_id) AS club_total_games
        FROM club_games cg
        JOIN games g ON g.game_id = cg.game_id
        GROUP BY 1, 2
    """).fetchdf()
    con.close()

    apps_c = apps_s.merge(club_games_cnt, on=["season", "club_id"], how="left")
    p_apps = apps_c.groupby(["player_id", "season"], as_index=False).agg(
        player_apps=("player_apps", "sum"),
        club_games=("club_total_games", "max"),
    )
    p_apps["missed_club_games"] = (p_apps["club_games"] - p_apps["player_apps"]).clip(lower=0)
    miss_tot = p_apps.groupby("player_id", as_index=False).agg(
        total_apps=("player_apps", "sum"),
        total_club_games=("club_games", "sum"),
        total_missed_games=("missed_club_games", "sum"),
    )
    miss_tot["missed_pct"] = np.where(
        miss_tot["total_club_games"] > 0,
        miss_tot["total_missed_games"] / miss_tot["total_club_games"] * 100.0,
        0.0,
    )

    df = (
        matched.merge(inj, on="player_id", how="left")
        .merge(miss_tot, on="player_id", how="left")
        .fillna(0)
        .sort_values("total_all_comp_min", ascending=True)
        .reset_index(drop=True)
    )
    df.to_csv(OUT / "other_competitions_injury_report.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8.2), gridspec_kw={"width_ratios": [1.05, 1.05]})
    y = np.arange(len(df))

    # Panel A: In-match injury exits (League vs UCL/Cups)
    ax1.barh(y, df["league_inj_subs"], color=CORAL, height=0.65, label="Domestic League injury exits", zorder=3)
    ax1.barh(y, df["cup_ucl_inj_subs"], left=df["league_inj_subs"], color=GOLD, height=0.65,
             label="UCL / Cups / Intl injury exits", zorder=3)
    for idx, row in df.iterrows():
        tot = int(row["total_inj_subs"])
        ax1.text(
            tot + 0.4, idx,
            f"{tot}  ({int(row['cup_ucl_inj_subs'])} cup/UCL)",
            va="center", color=GOLD if tot >= 15 else WHITE,
            fontsize=8, fontweight="bold" if tot >= 15 else "normal",
        )
    ax1.set_yticks(y, labels=[f"{r['player_label']} ({int(r['birth_year'])})" for _, r in df.iterrows()])
    ax1.set_xlim(0, max(33, float(df["total_inj_subs"].max()) * 1.32))
    ax1.set_xlabel("In-match injury-forced substitutions (all competitions, 2012–2026)", color=MUTED, fontweight="bold")
    ax1.set_title("A. In-Match Injury Exits: League vs. Cup/UCL Matches", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    ax1.legend(frameon=False, labelcolor=WHITE, fontsize=8, loc="lower right")
    style_ax(ax1)

    # Panel B: Club matches missed across active seasons (all competitions)
    cols_b = [RED if pct >= 30 else (GOLD if pct >= 20 else CYAN) for pct in df["missed_pct"]]
    ax2.barh(y, df["total_missed_games"], color=cols_b, height=0.65, zorder=3)
    for idx, row in df.iterrows():
        ax2.text(
            row["total_missed_games"] + 3, idx,
            f"{int(row['total_missed_games'])} missed ({row['missed_pct']:.0f}% of {int(row['total_club_games'])} games)",
            va="center", color=WHITE, fontsize=7.8,
        )
    ax2.set_yticks(y, labels=[""] * len(df))
    ax2.set_xlim(0, float(df["total_missed_games"].max()) * 1.55)
    ax2.set_xlabel("Club matches missed across active seasons (all competitions)", color=MUTED, fontweight="bold")
    ax2.set_title("B. Total Club Matches Missed (Injury Layoffs & Squad Absences)", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    handles_b = [
        Line2D([0], [0], marker="s", ls="none", color=RED, markersize=8, label="≥30% of club games missed"),
        Line2D([0], [0], marker="s", ls="none", color=GOLD, markersize=8, label="20%–29% missed"),
        Line2D([0], [0], marker="s", ls="none", color=CYAN, markersize=8, label="<20% missed"),
    ]
    ax2.legend(handles=handles_b, frameon=False, labelcolor=WHITE, fontsize=8, loc="lower right")
    style_ax(ax2)

    fig.suptitle("The Injury Report Behind the Hidden Load: Exits & Missed Matches (2012–2026)",
                 x=0.05, y=0.98, ha="left", fontsize=17, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             "Same 16 Selected Top-Club MF/FW stars ordered by all-competition U26 minutes | Transfermarkt game_events & club_games",
             fontsize=9.5, color=MUTED, ha="left")
    fig.text(0.05, 0.015,
             "Note: Panel A counts in-match injury substitutions; Panel B measures (club_total_games - appearances) across seasons with ≥1 appearance.",
             fontsize=8, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.10, wspace=0.12)

    out_path = OUT / "other-competitions-injury-report.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
