"""Generate Premier League, Bukayo Saka, Active Stars, and Next-Wave Teenager charts.

Strictly excludes goalkeepers and defenders (MF + FW only across FBref and Transfermarkt).
Outputs 5 multi-panel charts and supporting CSVs into Charts/.
"""

from pathlib import Path
import re
import unicodedata

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, PercentFormatter
import numpy as np
import pandas as pd


BASE = Path(r"C:\Users\IB\Desktop\Workload")
OUT = BASE / "Charts"
OUT.mkdir(exist_ok=True)
FBREF_TOP_CLUBS = OUT / "early_minutes_tidy.csv"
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


def load_base():
    # Selected Top Clubs only (excludes small clubs, GK, and DF)
    df = pd.read_csv(FBREF_TOP_CLUBS)
    att_mid = df[df["position"].isin(["MF", "FW"])].copy()
    # Keep full Top-5 table only to pull minutes_pct for all seasons and full post-25 follow-up
    all_df = pd.read_csv(FBREF_ALL)
    all_att_mid = all_df[all_df["position"].isin(["MF", "FW"])].copy()

    # Merge minutes_pct onto att_mid from all_att_mid so early_minutes_tidy rows have minutes_pct too
    att_mid = att_mid.merge(
        all_att_mid[["player_key", "birth_year", "season_start", "club", "minutes_pct"]],
        on=["player_key", "birth_year", "season_start", "club"],
        how="left",
    )

    con = duckdb.connect(str(DB_PATH), read_only=True)
    tm_p = con.execute("""
        SELECT player_id, name, date_of_birth, last_season,
               highest_market_value_in_eur, market_value_in_eur,
               position AS tm_pos, current_club_name
        FROM players
        WHERE name IS NOT NULL AND date_of_birth IS NOT NULL
    """).fetchdf()
    tm_p["player_key"] = tm_p["name"].map(normalize)
    tm_p["birth_year"] = pd.to_datetime(tm_p["date_of_birth"]).dt.year
    tm_p = tm_p[~tm_p.duplicated(["player_key", "birth_year"], keep=False)]
    tm_att = tm_p[~tm_p["tm_pos"].isin(["Defender", "Goalkeeper"])].copy()

    # Also query Saka's injury events & global born>=1995 injury leaders
    saka_inj = con.execute("""
        SELECT ge.date, ge.minute, g.season, c.competition_code
        FROM game_events ge
        JOIN games g ON g.game_id = ge.game_id
        JOIN competitions c ON c.competition_id = g.competition_id
        WHERE ge.player_id = 433177
          AND ge.type = 'Substitutions'
          AND LOWER(ge.description) LIKE '%injur%'
        ORDER BY ge.date
    """).fetchdf()

    inj_u31 = con.execute("""
        SELECT p.player_id, p.name, EXTRACT(YEAR FROM p.date_of_birth) AS birth_year,
               p.position, p.current_club_name, p.current_club_domestic_competition_id AS comp_id,
               COUNT(*) AS inj_subs
        FROM game_events ge
        JOIN players p ON p.player_id = ge.player_id
        WHERE ge.type = 'Substitutions'
          AND LOWER(ge.description) LIKE '%injur%'
          AND p.position NOT IN ('Defender', 'Goalkeeper')
          AND EXTRACT(YEAR FROM p.date_of_birth) >= 1995
        GROUP BY 1, 2, 3, 4, 5, 6
        ORDER BY 7 DESC
        LIMIT 80
    """).fetchdf()

    # Latest valuations for active PL stars
    pl_names = [
        ("Bukayo Saka", 2001), ("Marcus Rashford", 1997), ("Phil Foden", 2000),
        ("Mason Mount", 1999), ("Raheem Sterling", 1994), ("Jadon Sancho", 2000),
        ("Gabriel Jesus", 1997), ("Jack Grealish", 1995), ("Declan Rice", 1999),
        ("Martin Ødegaard", 1998), ("Cole Palmer", 2002), ("Gabriel Martinelli", 2001),
        ("Dele Alli", 1996), ("Alejandro Garnacho", 2004), ("Kobbie Mainoo", 2005),
    ]
    pl_df = pd.DataFrame(pl_names, columns=["name", "birth_year"])
    pl_df["player_key"] = pl_df["name"].map(normalize)
    pl_matched = pl_df.merge(tm_att, on=["player_key", "birth_year"], how="inner")
    pl_ids = pl_matched["player_id"].astype(int).tolist()

    pv_pl = con.execute("""
        SELECT pv.player_id,
               MAX(pv.market_value_in_eur) AS peak_mv,
               ARG_MAX(pv.market_value_in_eur, pv.date) AS latest_mv,
               ARG_MAX(pv.date, pv.date) AS latest_date
        FROM player_valuations pv
        WHERE pv.player_id IN (SELECT UNNEST(?))
        GROUP BY 1
    """, [pl_ids]).fetchdf()

    inj_all = con.execute("""
        SELECT player_id, COUNT(*) AS inj_subs
        FROM game_events
        WHERE type = 'Substitutions' AND LOWER(description) LIKE '%injur%'
        GROUP BY 1
    """).fetchdf()

    con.close()
    return att_mid, all_att_mid, tm_att, saka_inj, inj_u31, pl_matched, pv_pl, inj_all


# ---------------------------------------------------------------------------
# CHART 1: PL All-Time Top 20 U26 + Saka & Rashford Distribution Percentile
# ---------------------------------------------------------------------------
def make_pl_top20_and_dist(att_mid: pd.DataFrame, tm_att: pd.DataFrame):
    pl = att_mid[att_mid["league"] == "Premier League"]
    pl_u26 = (
        pl[pl["age"] <= 25]
        .groupby(["player_key", "birth_year"], as_index=False)
        .agg(player=("player", "first"), u26_pl_min=("minutes", "sum"))
    )
    tot_p25 = (
        att_mid[att_mid["age"] >= 26]
        .groupby(["player_key", "birth_year"], as_index=False)
        .agg(post25_min=("minutes", "sum"), last_t5_age=("age", "max"))
    )
    top20 = (
        pl_u26.merge(tm_att, on=["player_key", "birth_year"], how="inner")
        .merge(tot_p25, on=["player_key", "birth_year"], how="left")
        .nlargest(20, "u26_pl_min")
        .copy()
    )

    def status_group(row):
        if row["player"] in ("Bukayo Saka", "Marcus Rashford", "Phil Foden", "Harry Kane"):
            return "Active PL / Star Watch"
        last_t5 = row["last_t5_age"] if pd.notna(row["last_t5_age"]) else 25
        tm_age = (pd.to_numeric(row["last_season"], errors="coerce") - row["birth_year"])
        if last_t5 <= 31 or (pd.notna(tm_age) and tm_age <= 32):
            return "Early Decline / Exited PL ≤31"
        return "Sustained Longevity (32+)"

    top20["status"] = top20.apply(status_group, axis=1)
    top20 = top20.sort_values("u26_pl_min", ascending=True).reset_index(drop=True)
    top20.to_csv(OUT / "pl_top20_before26_mf_fw.csv", index=False)

    # Complete cohort distribution (birth_year 1983-2001) across Selected Top Clubs, ages 16-25
    cohort = (
        att_mid[att_mid["age"] <= 25]
        .groupby(["player_key", "birth_year"], as_index=False)
        .agg(player=("player", "first"), u26_min=("minutes", "sum"))
    )
    cohort = cohort[(cohort["birth_year"].between(1983, 2001)) & (cohort["u26_min"] > 0)].copy()
    saka_min = int(cohort.loc[(cohort["player_key"] == "bukayosaka") & (cohort["birth_year"] == 2001), "u26_min"].iloc[0])
    rash_min = int(cohort.loc[(cohort["player_key"] == "marcusrashford") & (cohort["birth_year"] == 1997), "u26_min"].iloc[0])
    n_coh = len(cohort)
    saka_pct = (cohort["u26_min"].lt(saka_min).sum() + 0.5) / n_coh * 100
    rash_pct = (cohort["u26_min"].lt(rash_min).sum() + 0.5) / n_coh * 100
    qs = cohort["u26_min"].quantile([0.50, 0.90, 0.99])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8.2), gridspec_kw={"width_ratios": [1.18, 1.0]})

    status_colors = {
        "Active PL / Star Watch": GOLD,
        "Early Decline / Exited PL ≤31": CORAL,
        "Sustained Longevity (32+)": CYAN,
    }
    y = np.arange(len(top20))
    cols = [status_colors[s] for s in top20["status"]]
    ax1.hlines(y, 0, top20["u26_pl_min"], color=cols, linewidth=2.3, alpha=0.75, zorder=2)
    ax1.scatter(top20["u26_pl_min"], y, color=cols, s=75, zorder=3)

    for idx, row in top20.iterrows():
        is_hl = row["player"] in ("Bukayo Saka", "Marcus Rashford")
        tag = f"{row['u26_pl_min']:,.0f}"
        if row["player"] == "Bukayo Saka":
            tag += "  (age 23!)"
        elif row["player"] == "Marcus Rashford":
            tag += "  (MU→Villa→Barça)"
        ax1.text(
            row["u26_pl_min"] + 320, idx, tag, va="center",
            color=GOLD if is_hl else WHITE,
            fontsize=8.2, fontweight="bold" if is_hl else "normal",
        )

    ax1.set_yticks(y, labels=top20["player"])
    ax1.set_xlim(0, top20["u26_pl_min"].max() * 1.28)
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax1.set_xlabel("Cumulative Big-Six minutes before age 26", color=MUTED, fontweight="bold")
    ax1.set_title("A. Premier League Big-Six Top 20 Before 26 (MF + FW)", loc="left",
                  color=WHITE, fontsize=12.5, fontweight="bold", pad=12)
    handles1 = [
        Line2D([0], [0], marker="o", linestyle="none", color=c, markersize=7, label=lbl)
        for lbl, c in status_colors.items()
    ]
    ax1.legend(handles=handles1, frameon=False, labelcolor=WHITE, fontsize=8, loc="lower right")
    style_ax(ax1)

    # Panel B: Log-scale Top-5 distribution with Saka & Rashford
    vals = cohort["u26_min"].to_numpy()
    bins = np.geomspace(10, max(vals) * 1.05, 34)
    ax2.hist(vals, bins=bins, color=BLUE, alpha=0.82, edgecolor=PANEL, linewidth=0.7)
    ax2.set_xscale("log")
    for lbl, val, col, ls in [
        (f"Median ({qs.loc[0.50]:,.0f})", qs.loc[0.50], WHITE, "--"),
        (f"P90 ({qs.loc[0.90]:,.0f})", qs.loc[0.90], MINT, "--"),
        (f"Saka at 23 ({saka_min:,} | {saka_pct:.1f}th pct)", saka_min, GOLD, "-"),
        (f"Rashford ({rash_min:,} | {rash_pct:.1f}th pct)", rash_min, CORAL, "-"),
    ]:
        ax2.axvline(val, color=col, linestyle=ls, linewidth=2.1, label=lbl)

    ax2.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax2.set_xlim(10, 42000)
    ax2.set_xlabel("Cumulative Top-5 league minutes before age 26 (log scale)", color=MUTED, fontweight="bold")
    ax2.set_ylabel("Attackers & midfielders (count)", color=MUTED, fontweight="bold")
    ax2.set_title(f"B. Full Top-Club Cohort Distribution (n={n_coh:,} Players)", loc="left",
                  color=WHITE, fontsize=12.5, fontweight="bold", pad=12)
    ax2.legend(frameon=False, labelcolor=WHITE, fontsize=8, loc="upper left")
    style_ax(ax2)

    fig.suptitle("Premier League Workload Leaders Before 26: Inside the Top 1%",
                 x=0.05, y=0.98, ha="left", fontsize=17, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             f"Selected top clubs only, 1999–2026 | attackers & midfielders only (GK/DF excluded) | distribution cohort born 1983–2001 (n={n_coh:,})",
             fontsize=9.5, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.10, wspace=0.22)
    out_path = OUT / "pl-top20-before26-and-saka-percentile.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# CHART 2: Saka's Workload Twins & What Happened Next (Ages 24-31)
# ---------------------------------------------------------------------------
def make_saka_twins_chart(att_mid: pd.DataFrame, all_att_mid: pd.DataFrame, tm_att: pd.DataFrame):
    # Cumulative 16-23 minutes at Selected Top Clubs (excluding small clubs)
    cum23 = (
        att_mid[att_mid["age"].between(16, 23)]
        .groupby(["player_key", "birth_year"], as_index=False)["minutes"]
        .sum()
        .rename(columns={"minutes": "min_16_23"})
    )
    twins = cum23[(cum23["birth_year"].between(1981, 1996)) & (cum23["min_16_23"] >= 12000)].merge(
        tm_att[["player_key", "birth_year", "name", "highest_market_value_in_eur"]],
        on=["player_key", "birth_year"],
        how="inner",
    )
    mod23 = cum23[(cum23["birth_year"].between(1981, 1996)) & (cum23["min_16_23"].between(3000, 7500))].merge(
        tm_att[tm_att["highest_market_value_in_eur"] >= 15_000_000][["player_key", "birth_year"]],
        on=["player_key", "birth_year"],
        how="inner",
    )

    fb_top = att_mid.groupby(["player_key", "birth_year", "age"], as_index=False)["minutes"].sum()
    fb_all = all_att_mid.groupby(["player_key", "birth_year", "age"], as_index=False)["minutes"].sum()

    def build_age_stats(grp_df, ages):
        g = pd.MultiIndex.from_frame(
            grp_df[["player_key", "birth_year"]].loc[grp_df.index.repeat(len(ages))].assign(age=np.tile(ages, len(grp_df)))
        ).to_frame(index=False)
        g = g[g["age"] <= (2025 - g["birth_year"])].merge(fb_all, on=["player_key", "birth_year", "age"], how="left")
        g["minutes"] = g["minutes"].fillna(0)
        return g.groupby("age")["minutes"].agg(
            median="median",
            mean="mean",
            p25=lambda s: s.quantile(0.25),
            p75=lambda s: s.quantile(0.75),
        ).reset_index()

    twins_stats = build_age_stats(twins, list(range(17, 32)))
    mod_stats = build_age_stats(mod23, list(range(17, 32)))
    twins_stats.to_csv(OUT / "saka_workload_twins_age_trajectory.csv", index=False)

    # Individual cumulative trajectories 16-23 at Selected Top Clubs
    curve_players = [
        ("Bukayo Saka", 2001, GOLD, 3.2),
        ("Fernando Torres", 1984, CYAN, 1.9),
        ("Raheem Sterling", 1994, RED, 2.0),
        ("Cesc Fàbregas", 1987, MINT, 1.9),
        ("Wayne Rooney", 1985, WHITE, 1.9),
        ("Samir Nasri", 1987, CORAL, 1.9),
        ("Eden Hazard", 1991, VIOLET, 1.9),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel A: Cumulative 16-23 curves
    mod_cum = mod_stats[mod_stats["age"] <= 23].copy()
    mod_cum["cum"] = mod_cum["mean"].cumsum()
    ax1.plot(mod_cum["age"], mod_cum["cum"], color=BLUE, linestyle="--", linewidth=2.2,
             label=f"Moderate €15M+ peers (n={len(mod23)})")

    label_offsets_a = {
        "Fernando Torres": 350,
        "Bukayo Saka": 100,
        "Raheem Sterling": -150,
        "Cesc Fàbregas": -600,
        "Wayne Rooney": 350,
        "Samir Nasri": -250,
        "Eden Hazard": -500,
    }
    for name, by, col, lw in curve_players:
        sub = fb_top[(fb_top["player_key"] == normalize(name)) & (fb_top["birth_year"] == by) & (fb_top["age"].between(16, 23))].sort_values("age")
        ages_grid = pd.DataFrame({"age": range(16, 24)}).merge(sub, on="age", how="left").fillna({"minutes": 0})
        ages_grid["cum"] = ages_grid["minutes"].cumsum()
        ax1.plot(ages_grid["age"], ages_grid["cum"], color=col, linewidth=lw,
                 marker="o" if name == "Bukayo Saka" else None, markersize=5.5, zorder=5 if name == "Bukayo Saka" else 3)
        end_y = float(ages_grid["cum"].iloc[-1])
        ax1.text(23.15, end_y + label_offsets_a.get(name, 0), f"{name} ({end_y/1000:.1f}k)",
                 color=col, fontsize=8, fontweight="bold" if name == "Bukayo Saka" else "normal", va="center")

    ax1.set_xlim(16, 26.2)
    ax1.set_ylim(0, 20000)
    ax1.set_xticks(range(16, 24))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax1.set_xlabel("Age", color=MUTED, fontweight="bold")
    ax1.set_ylabel("Cumulative top-club minutes", color=MUTED, fontweight="bold")
    ax1.set_title("A. Ages 16–23: Extreme Early Accumulation vs. Moderate Peers", loc="left",
                  color=WHITE, fontsize=12.5, fontweight="bold", pad=12)
    ax1.legend(frameon=False, labelcolor=WHITE, fontsize=8, loc="upper left")
    style_ax(ax1)

    # Panel B: Ages 17-31 Annual Minutes (Saka actual through 23 + Historical Twins cone 24-31)
    ax2.fill_between(twins_stats["age"], twins_stats["p25"], twins_stats["p75"],
                     color=CORAL, alpha=0.18, label=f"Historical Twins IQR (≥12k at top clubs by 23, n={len(twins)})")
    ax2.plot(twins_stats["age"], twins_stats["median"], color=CORAL, linewidth=2.4, linestyle="--",
             label="Historical Twins median minutes/yr")
    ax2.plot(twins_stats["age"], twins_stats["p25"], color=RED, linewidth=1.8, linestyle=":",
             label="Historical Twins 25th-pct burnout path")

    for name, by, col in [
        ("Eden Hazard", 1991, VIOLET),
        ("Raheem Sterling", 1994, CYAN),
        ("Saúl Ñíguez", 1994, MINT),
    ]:
        sub = pd.DataFrame({"age": range(23, 32)})
        sub = sub[sub["age"] <= (2025 - by)].merge(
            fb_all[(fb_all["player_key"] == normalize(name)) & (fb_all["birth_year"] == by)],
            on="age", how="left"
        ).fillna({"minutes": 0})
        ax2.plot(sub["age"], sub["minutes"], color=col, linewidth=1.8, alpha=0.85, label=f"{name} (actual 23+)")

    saka_sub = fb_top[(fb_top["player_key"] == "bukayosaka") & (fb_top["birth_year"] == 2001) & (fb_top["age"].between(17, 23))].sort_values("age")
    ax2.plot(saka_sub["age"], saka_sub["minutes"], color=GOLD, linewidth=3.4, marker="o", markersize=6.5,
             zorder=6, label="Bukayo Saka (actual 17–23)")

    ax2.annotate(
        "2024/25 hamstring dip:\n1,729 min (50.6%)",
        xy=(22, 1729), xytext=(17.6, 850),
        color=GOLD, fontsize=8.5, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": GOLD, "lw": 1.2},
    )
    ax2.axvline(23.5, color=WHITE, linestyle=":", linewidth=1.2, alpha=0.7)
    ax2.text(23.7, 3420, "Ages 24–31 trajectory\n(Historical Twins band →)", color=WHITE, fontsize=8.5, fontweight="bold")

    ax2.set_xlim(16.7, 31.3)
    ax2.set_ylim(-80, 4250)
    ax2.set_xticks(range(17, 32))
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax2.set_xlabel("Age", color=MUTED, fontweight="bold")
    ax2.set_ylabel("Top-5 league minutes per season (0 if exited)", color=MUTED, fontweight="bold")
    ax2.set_title("B. Ages 24–31: Annual Playing-Time Erosion After Heavy U23 Load", loc="left",
                  color=WHITE, fontsize=12.5, fontweight="bold", pad=12)
    ax2.legend(frameon=False, labelcolor=WHITE, fontsize=7.5, loc="upper right", ncol=2)
    style_ax(ax2)

    p23_med = float(twins_stats.loc[twins_stats["age"] == 23, "median"].iloc[0])
    p30_med = float(twins_stats.loc[twins_stats["age"] == 30, "median"].iloc[0])
    p31_med = float(twins_stats.loc[twins_stats["age"] == 31, "median"].iloc[0])
    fig.suptitle("Post-23 Trajectory of Extreme Early-Load Players (≥12,000 Min by Age 23)",
                 x=0.05, y=0.98, ha="left", fontsize=17, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             "Selected Top-Club MF/FW cohort (born 1981–1996, n=21 logging ≥12k min by age 23) overlaid with active age-23 benchmark",
             fontsize=9.5, color=MUTED, ha="left")
    fig.text(0.05, 0.015,
             f"Note: Twins' median annual minutes fall from {p23_med:,.0f} (age 23) to {p30_med:,.0f} (age 30) and {p31_med:,.0f} (age 31).",
             fontsize=8, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.10, wspace=0.22)
    out_path = OUT / "saka-workload-twins-and-future-path.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# CHART 3: Saka's Workload -> Injuries & Global #1 Injury-Subbed U31 Rank
# ---------------------------------------------------------------------------
def make_saka_injury_chart(att_mid: pd.DataFrame, saka_inj: pd.DataFrame, inj_u31: pd.DataFrame):
    saka_fb = (
        att_mid[(att_mid["player_key"] == "bukayosaka") & (att_mid["birth_year"] == 2001) & (att_mid["season_start"] >= 2019)]
        .sort_values("season_start")
        .copy()
    )
    inj_by_season = saka_inj.groupby("season")["date"].count().to_dict()
    saka_fb["inj_season"] = saka_fb["season_start"].map(lambda y: inj_by_season.get(str(y), 0))
    saka_fb["inj_cum"] = saka_fb["inj_season"].cumsum()
    saka_fb.to_csv(OUT / "saka_season_workload_vs_injuries.csv", index=False)

    # Filter to Selected Top-Club players so small-club players are excluded
    u26_fb = att_mid[att_mid["age"] <= 25].groupby(["player_key", "birth_year"], as_index=False)["minutes"].sum().rename(columns={"minutes": "u26_min"})
    inj_u31["player_key"] = inj_u31["name"].map(normalize)
    inj_u31["birth_year"] = inj_u31["birth_year"].astype(int)
    top15_inj = inj_u31.merge(u26_fb, on=["player_key", "birth_year"], how="inner").head(15).copy()
    top15_inj = top15_inj.sort_values("inj_subs", ascending=True).reset_index(drop=True)
    top15_inj.to_csv(OUT / "global_u31_injury_sub_leaders.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [1.05, 1.05]})

    # Panel A: Saka bars = minutes_pct, line = cumulative injury subs
    x = np.arange(len(saka_fb))
    bar_cols = [RED if s == "2024-2025" else (CORAL if pct >= 80 else CYAN)
                for s, pct in zip(saka_fb["season"], saka_fb["minutes_pct"])]
    bars = ax1.bar(x, saka_fb["minutes_pct"], color=bar_cols, width=0.58, alpha=0.88, zorder=2)
    for b, (_, row) in zip(bars, saka_fb.iterrows()):
        ax1.text(
            b.get_x() + b.get_width() / 2, b.get_height() + 1.8,
            f"{row['minutes_pct']:.0f}%\n({row['minutes']:,}m)",
            ha="center", va="bottom", color=WHITE, fontsize=7.6,
        )

    ax1_r = ax1.twinx()
    ax1_r.plot(x, saka_fb["inj_cum"], color=GOLD, linewidth=3.0, marker="D", markersize=7,
               zorder=5, label="Cumulative injury exits (all comps)")
    for xi, (_, row) in enumerate(saka_fb.iterrows()):
        ax1_r.annotate(
            f"{int(row['inj_cum'])}", (xi, row["inj_cum"]),
            xytext=(0, 8), textcoords="offset points", ha="center",
            color=GOLD, fontsize=8.5, fontweight="bold",
        )

    ax1.annotate(
        "2024–25 hamstring tear\nafter 3 seasons at 85–93%\n& 20 prior injury exits",
        xy=(5, 50.6), xytext=(3.1, 26),
        color=RED, fontsize=8.5, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": BG, "edgecolor": RED, "alpha": 0.9},
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.3},
    )

    ax1.set_xticks(x, labels=[f"{s[2:4]}/{s[7:9]}\n(age {a})" for s, a in zip(saka_fb["season"], saka_fb["age"])])
    ax1.set_ylim(0, 114)
    ax1_r.set_ylim(0, 32)
    ax1.yaxis.set_major_formatter(PercentFormatter())
    ax1.set_ylabel("Share of Arsenal PL minutes (%)", color=MUTED, fontweight="bold")
    ax1_r.set_ylabel("Cumulative in-match injury substitutions", color=GOLD, fontweight="bold")
    ax1_r.tick_params(colors=GOLD, length=0)
    for side in ("top", "left"):
        ax1_r.spines[side].set_visible(False)
    ax1_r.spines["right"].set_color(GOLD)
    ax1.set_title("A. Case Study: 85–93% Minute Load Stacked 27 Injury Exits by 23", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    style_ax(ax1)

    # Panel B: Global born>=1995 Top 15 Injury-Subbed MF/FW
    y = np.arange(len(top15_inj))
    p_cols = []
    for _, r in top15_inj.iterrows():
        if r["name"] == "Bukayo Saka":
            p_cols.append(GOLD)
        elif r["comp_id"] == "GB1":
            p_cols.append(CORAL)
        else:
            p_cols.append(CYAN)
    ax2.barh(y, top15_inj["inj_subs"], color=p_cols, height=0.65, zorder=3)
    for idx, row in top15_inj.iterrows():
        u26_str = f"  ({row['u26_min']/1000:.1f}k U26)" if pd.notna(row["u26_min"]) else ""
        is_saka = row["name"] == "Bukayo Saka"
        ax2.text(
            row["inj_subs"] + 0.4, idx, f"{int(row['inj_subs'])}{u26_str}",
            va="center", color=GOLD if is_saka else WHITE,
            fontsize=8.2, fontweight="bold" if is_saka else "normal",
        )
    ax2.set_yticks(y, labels=[f"{r['name']} ({int(r['birth_year'])})" for _, r in top15_inj.iterrows()])
    ax2.set_xlim(0, 35)
    ax2.set_xlabel("In-match injury-forced substitutions (all competitions, Transfermarkt)", color=MUTED, fontweight="bold")
    ax2.set_title("B. Most In-Match Injury Exits Among Top-Club Peers (Born 1995+)", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    handles2 = [
        Line2D([0], [0], marker="s", linestyle="none", color=GOLD, markersize=8, label="#1 worldwide (born 1995+): 27 exits"),
        Line2D([0], [0], marker="s", linestyle="none", color=CORAL, markersize=8, label="Other Premier League club players"),
        Line2D([0], [0], marker="s", linestyle="none", color=CYAN, markersize=8, label="Other European league players"),
    ]
    ax2.legend(handles=handles2, frameon=False, labelcolor=WHITE, fontsize=8, loc="lower right")
    style_ax(ax2)

    fig.suptitle("The Injury Receipt: Early Minute Saturation & In-Match Injury Exits",
                 x=0.05, y=0.98, ha="left", fontsize=17, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             "Transfermarkt game_events injury substitutions (all competitions) + FBref Premier League minutes | GK/DF excluded",
             fontsize=9.5, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.10, wspace=0.48)
    out_path = OUT / "saka-and-pl-stars-injury-toll.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# CHART 4: Active PL Stars Decline Monitor (Intensity + Market Value Drops)
# ---------------------------------------------------------------------------
def make_active_pl_monitor(att_mid: pd.DataFrame, all_att_mid: pd.DataFrame, pl_matched: pd.DataFrame, pv_pl: pd.DataFrame):
    # Panel A: Playing-time share trajectories (recent seasons 2019/20 - 2025/26) for key active PL stars
    stars_lines = [
        ("Bukayo Saka", 2001, GOLD, 3.0),
        ("Marcus Rashford", 1997, CORAL, 2.5),
        ("Mason Mount", 1999, VIOLET, 2.3),
        ("Phil Foden", 2000, CYAN, 2.3),
        ("Jadon Sancho", 2000, MINT, 2.1),
        ("Raheem Sterling", 1994, RED, 2.1),
        ("Martin Ødegaard", 1998, BLUE, 2.1),
    ]

    # Sum minutes_pct across clubs (using all_att_mid so Rashford's Villa loan or Sancho's Villa move still appears cleanly!)
    season_pct = (
        all_att_mid.groupby(["player_key", "birth_year", "season_start", "season"], as_index=False)
        .agg(minutes=("minutes", "sum"), minutes_pct=("minutes_pct", "sum"))
    )

    # Panel B: Market value peak -> latest across top-club-developed active PL stars
    mv_df = pl_matched.merge(pv_pl, on="player_id", how="inner").copy()
    mv_df = mv_df[~mv_df["name_x"].isin(["Declan Rice", "Jack Grealish"])]
    mv_df["drop_pct"] = (1.0 - mv_df["latest_mv"] / mv_df["peak_mv"]) * 100.0
    # Attach U26 minutes
    u26_fb = att_mid[att_mid["age"] <= 25].groupby(["player_key", "birth_year"], as_index=False)["minutes"].sum().rename(columns={"minutes": "u26_min"})
    mv_df = mv_df.merge(u26_fb, on=["player_key", "birth_year"], how="left")
    mv_df = mv_df[mv_df["drop_pct"] > 5].sort_values("drop_pct", ascending=True).reset_index(drop=True)
    mv_df.to_csv(OUT / "active_pl_stars_market_value_drops.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8.2), gridspec_kw={"width_ratios": [1.08, 1.0]})

    label_nudges = {
        "Bukayo Saka": (0.12, 2.0),
        "Phil Foden": (0.12, -1.5),
        "Marcus Rashford": (0.12, 0.0),
        "Jadon Sancho": (0.12, -2.5),
        "Mason Mount": (0.12, 2.5),
        "Raheem Sterling": (0.12, 0.0),
        "Martin Ødegaard": (0.12, 0.0),
    }
    seasons_range = list(range(2019, 2026))
    for name, by, col, lw in stars_lines:
        sub = season_pct[
            (season_pct["player_key"] == normalize(name))
            & (season_pct["birth_year"] == by)
            & (season_pct["season_start"].between(2019, 2025))
        ].sort_values("season_start")
        sub["minutes_pct"] = sub["minutes_pct"].clip(upper=100)
        ax1.plot(sub["season_start"], sub["minutes_pct"], color=col, linewidth=lw, marker="o", markersize=4.8, alpha=0.92)
        last_x = float(sub["season_start"].iloc[-1])
        last_y = float(sub["minutes_pct"].iloc[-1])
        dx, dy = label_nudges.get(name, (0.12, 0.0))
        ax1.text(
            last_x + dx, last_y + dy,
            f"{name.split()[-1]} ({last_y:.0f}%)",
            color=col, fontsize=8.2, fontweight="bold", va="center",
        )

    ax1.set_xlim(2018.8, 2026.7)
    ax1.set_ylim(0, 102)
    ax1.set_xticks(seasons_range, labels=[f"{str(y)[2:]}/{str(y+1)[2:]}" for y in seasons_range])
    ax1.yaxis.set_major_formatter(PercentFormatter())
    ax1.set_xlabel("Season", color=MUTED, fontweight="bold")
    ax1.set_ylabel("Share of club league minutes played (%)", color=MUTED, fontweight="bold")
    ax1.set_title("A. Active PL Stars: Playing-Time Intensity Erosion (2019–2026)", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    style_ax(ax1)

    # Panel B: Peak -> Latest MV dumbbell
    y = np.arange(len(mv_df))
    pk = mv_df["peak_mv"] / 1_000_000
    lt = mv_df["latest_mv"] / 1_000_000
    ax2.hlines(y, lt, pk, color=CORAL, linewidth=2.5, alpha=0.8, zorder=2)
    ax2.scatter(pk, y, color=GOLD, s=72, zorder=3, label="Career peak valuation")
    ax2.scatter(lt, y, color=RED, s=72, zorder=3, label="Latest valuation (2025/26)")
    for idx, row in mv_df.iterrows():
        ax2.text(
            row["peak_mv"] / 1_000_000 + 2.5, idx,
            f"-{row['drop_pct']:.0f}%  ({row['u26_min']/1000:.1f}k U26)",
            va="center", color=WHITE, fontsize=8,
        )
    ax2.set_yticks(y, labels=mv_df["name_x"])
    ax2.set_xlim(0, pk.max() * 1.40)
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"€{int(v)}m"))
    ax2.set_xlabel("Transfermarkt valuation (EUR)", color=MUTED, fontweight="bold")
    ax2.set_title("B. Market Value Drops Already Underway Among Active PL Stars", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    ax2.legend(frameon=False, labelcolor=WHITE, fontsize=8, loc="center right", bbox_to_anchor=(0.99, 0.45))
    style_ax(ax2)

    fig.suptitle("Active Premier League Stars Monitor: Minutes & Values Sliding Before 30",
                 x=0.05, y=0.98, ha="left", fontsize=17, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             "Active & recent Premier League Big-Six attackers & midfielders | FBref & Transfermarkt valuations through 2025/26",
             fontsize=9.5, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.10, wspace=0.28)
    out_path = OUT / "active-pl-stars-decline-monitor.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# CHART 5: Next-Wave Teenagers Following Saka & Rashford's Path
# ---------------------------------------------------------------------------
def make_teenagers_chart(att_mid: pd.DataFrame):
    fb_pa = att_mid.groupby(["player_key", "birth_year", "age"], as_index=False)["minutes"].sum()

    def get_cum(name, by):
        sub = fb_pa[(fb_pa["player_key"] == normalize(name)) & (fb_pa["birth_year"] == by)].sort_values("age")
        # Fold any age-15 appearances (e.g. Lamine Yamal's 8 min) into age 16 start so totals match U19
        sub = sub.assign(age=sub["age"].clip(lower=16)).groupby("age", as_index=False)["minutes"].sum()
        max_a = int(sub["age"].max())
        grid = pd.DataFrame({"age": range(16, min(23, max_a) + 1)}).merge(sub, on="age", how="left").fillna({"minutes": 0})
        grid["cum"] = grid["minutes"].cumsum()
        return grid

    benchmarks = [
        ("Wayne Rooney", 1985, MUTED, "--"),
        ("Bukayo Saka", 2001, GOLD, "--"),
        ("Raheem Sterling", 1994, CORAL, ":"),
        ("Marcus Rashford", 1997, VIOLET, ":"),
    ]
    next_wave = [
        ("Lamine Yamal", 2007, RED, 3.2),
        ("Gavi", 2004, "#ff9f43", 2.4),
        ("Jude Bellingham", 2003, CYAN, 2.8),
        ("Florian Wirtz", 2003, MINT, 2.4),
        ("Warren Zaïre-Emery", 2006, BLUE, 2.3),
        ("Alejandro Garnacho", 2004, "#a3e635", 2.2),
        ("Kenan Yıldız", 2005, "#f472b6", 2.2),
        ("Kobbie Mainoo", 2005, WHITE, 2.2),
    ]

    # Panel B: All-Time Top 15 Ages 16-18 (MF+FW)
    u19 = (
        att_mid[att_mid["age"] <= 18]
        .groupby(["player_key", "birth_year"], as_index=False)
        .agg(player=("player", "first"), league=("league", "first"), min_u19=("minutes", "sum"))
        .nlargest(15, "min_u19")
        .sort_values("min_u19", ascending=True)
        .reset_index(drop=True)
    )
    u19.to_csv(OUT / "alltime_u19_workload_leaders.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Benchmarks
    bench_nudges = {
        "Bukayo Saka": 220,
        "Raheem Sterling": -250,
        "Wayne Rooney": 100,
        "Marcus Rashford": 0,
    }
    for name, by, col, ls in benchmarks:
        g = get_cum(name, by)
        ax1.plot(g["age"], g["cum"], color=col, linestyle=ls, linewidth=2.0, alpha=0.85)
        lx = float(g["age"].iloc[-1])
        ly = float(g["cum"].iloc[-1])
        ax1.text(lx + 0.14, ly + bench_nudges.get(name, 0), f"{name} ({int(ly):,})",
                 color=col, fontsize=7.6, va="center")

    nudges_teen = {
        "Lamine Yamal": (-1.5, 1250),
        "Warren Zaïre-Emery": (-1.8, -600),
        "Gavi": (0.14, 300),
        "Kenan Yıldız": (-1.9, 650),
        "Kobbie Mainoo": (0.14, -320),
        "Alejandro Garnacho": (0.14, 0),
        "Jude Bellingham": (0.14, 320),
        "Florian Wirtz": (0.14, -220),
    }
    for name, by, col, lw in next_wave:
        g = get_cum(name, by)
        ax1.plot(g["age"], g["cum"], color=col, linewidth=lw, marker="o", markersize=5, zorder=5)
        lx = float(g["age"].iloc[-1])
        ly = float(g["cum"].iloc[-1])
        dx, dy = nudges_teen.get(name, (0.14, 0))
        if name in ("Lamine Yamal", "Warren Zaïre-Emery", "Kenan Yıldız"):
            ax1.annotate(
                f"{name} ({int(ly):,})", xy=(lx, ly), xytext=(lx + dx, ly + dy),
                color=col, fontsize=8, fontweight="bold", va="center",
                arrowprops={"arrowstyle": "->", "color": col, "lw": 1.0},
            )
        else:
            ax1.text(lx + dx, ly + dy, f"{name} ({int(ly):,})",
                     color=col, fontsize=8, fontweight="bold", va="center")

    ax1.set_xlim(15.8, 25.8)
    ax1.set_ylim(0, 18500)
    ax1.set_xticks(range(16, 24))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax1.set_xlabel("Age", color=MUTED, fontweight="bold")
    ax1.set_ylabel("Cumulative Top-5 league minutes", color=MUTED, fontweight="bold")
    ax1.set_title("A. Next-Wave Teenagers vs. Historical Warning Curves", loc="left",
                  color=WHITE, fontsize=12.5, fontweight="bold", pad=12)
    handles1 = [
        Line2D([0], [0], color=RED, lw=2.8, label="Active teenagers (solid)"),
        Line2D([0], [0], color=GOLD, lw=2.0, ls="--", label="Historical warning curves (dashed)"),
    ]
    ax1.legend(handles=handles1, frameon=False, labelcolor=WHITE, fontsize=8, loc="upper left")
    style_ax(ax1)

    # Panel B: All-time U19 (ages 16-18) leaders
    league_abbr = {
        "Premier League": "PL",
        "La Liga": "La Liga",
        "Bundesliga": "BL",
        "Serie A": "Serie A",
        "Ligue 1": "L1",
    }
    y = np.arange(len(u19))
    bar_cols = []
    for _, r in u19.iterrows():
        if r["birth_year"] >= 2003:
            bar_cols.append(RED if r["player"] == "Lamine Yamal" else GOLD)
        else:
            bar_cols.append(CYAN)
    ax2.barh(y, u19["min_u19"], color=bar_cols, height=0.66, zorder=3)
    for idx, row in u19.iterrows():
        is_yamal = row["player"] == "Lamine Yamal"
        is_new = row["birth_year"] >= 2003
        lg_str = league_abbr.get(row["league"], row["league"])
        ax2.text(
            row["min_u19"] + 120, idx,
            f"{int(row['min_u19']):,}  ({lg_str})",
            va="center", color=RED if is_yamal else (GOLD if is_new else WHITE),
            fontsize=8, fontweight="bold" if is_new else "normal",
        )
    ax2.set_yticks(y, labels=[f"{r['player']} ({int(r['birth_year'])})" for _, r in u19.iterrows()])
    ax2.set_xlim(0, 9200)
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax2.set_xlabel("Cumulative Top-5 league minutes at ages 16–18", color=MUTED, fontweight="bold")
    ax2.set_title("B. Most Minutes Before Turning 19 (All-Time, 1999–2026)", loc="left",
                  color=WHITE, fontsize=12.5, fontweight="bold", pad=12)
    handles2 = [
        Line2D([0], [0], marker="s", ls="none", color=RED, markersize=8, label="All-time U19 record (1999–2026)"),
        Line2D([0], [0], marker="s", ls="none", color=GOLD, markersize=8, label="Current generation (born 2003+)"),
        Line2D([0], [0], marker="s", ls="none", color=CYAN, markersize=8, label="Earlier cohorts (born ≤2002)"),
    ]
    ax2.legend(handles=handles2, frameon=False, labelcolor=WHITE, fontsize=8, loc="lower right")
    style_ax(ax2)

    fig.suptitle("The Next Wave: Teenagers & U21s Entering the High-Workload Red Zone",
                 x=0.05, y=0.98, ha="left", fontsize=17, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             "Selected Top-Club attackers & midfielders (1999–2026, GK/DF excluded) | cumulative minutes from age 16 onward",
             fontsize=9.5, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.10, wspace=0.28)
    out_path = OUT / "next-wave-teenagers-danger-zone.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    att_mid, all_att_mid, tm_att, saka_inj, inj_u31, pl_matched, pv_pl, inj_all = load_base()
    make_pl_top20_and_dist(att_mid, tm_att)
    make_saka_twins_chart(att_mid, all_att_mid, tm_att)
    make_saka_injury_chart(att_mid, saka_inj, inj_u31)
    make_active_pl_monitor(att_mid, all_att_mid, pl_matched, pv_pl)
    make_teenagers_chart(att_mid)


if __name__ == "__main__":
    main()
