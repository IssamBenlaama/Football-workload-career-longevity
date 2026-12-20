"""Generate 3 analytical proof & mechanism charts addressing control-group survival,
lagged red-zone congestion risk, and peak-age / career-runway compression.

Outputs into Charts/:
1. control-group-survival-and-tail-risk.png (+ control_group_survival_2x2.csv)
2. lagged-redzone-injury-risk.png (+ lagged_redzone_season_risk.csv)
3. career-length-and-peak-age-by-load.png (+ career_length_peak_age_summary.csv)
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
FBREF_TOP_CLUBS = OUT / "early_minutes_tidy.csv"
FBREF_ALL = OUT / "all_fbref_top5_tidy.csv"
ALL_COMP_CSV = OUT / "all_competitions_selected_clubs_2012_2026.csv"
MISSED_CSV = OUT / "u26_missed_games_post25_career.csv"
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


def load_core_tables():
    top_df = pd.read_csv(FBREF_TOP_CLUBS)
    top_am = top_df[top_df["position"].isin(["MF", "FW"])].copy()
    all_df = pd.read_csv(FBREF_ALL)
    att_mid = all_df[all_df["position"].isin(["MF", "FW"])].copy()

    con = duckdb.connect(str(DB_PATH), read_only=True)
    tm_players = con.execute("""
        SELECT player_id, name, date_of_birth, last_season,
               highest_market_value_in_eur, position AS tm_pos
        FROM players
        WHERE name IS NOT NULL AND date_of_birth IS NOT NULL
    """).fetchdf()
    tm_players["player_key"] = tm_players["name"].map(normalize)
    tm_players["birth_year"] = pd.to_datetime(tm_players["date_of_birth"]).dt.year
    tm_players = tm_players[~tm_players.duplicated(["player_key", "birth_year"], keep=False)]
    tm_players = tm_players[~tm_players["tm_pos"].isin(["Defender", "Goalkeeper"])].copy()

    u26 = (
        top_am[top_am["age"] <= 25]
        .groupby(["player_key", "birth_year"], as_index=False)
        .agg(
            player=("player", "first"),
            u26_minutes=("minutes", "sum"),
            u21_minutes=("minutes", lambda s: s[top_am.loc[s.index, "age"] <= 20].sum()),
            debut_age=("age", "min"),
        )
    )
    post25 = (
        att_mid[att_mid["age"] >= 26]
        .groupby(["player_key", "birth_year"], as_index=False)
        .agg(
            post25_minutes=("minutes", "sum"),
            last_top5_age=("age", "max"),
        )
    )
    reg_post = (
        att_mid[att_mid["minutes"] >= 1500]
        .groupby(["player_key", "birth_year"], as_index=False)
        .agg(last_reg_age=("age", "max"))
    )

    players = (
        u26.merge(post25, on=["player_key", "birth_year"], how="left")
        .merge(reg_post, on=["player_key", "birth_year"], how="left")
        .merge(tm_players, on=["player_key", "birth_year"], how="inner")
    )
    players["post25_minutes"] = players["post25_minutes"].fillna(0)
    pids = players["player_id"].astype(int).tolist()

    pv = con.execute("""
        SELECT player_id, date, market_value_in_eur
        FROM player_valuations
        WHERE player_id IN (SELECT UNNEST(?)) AND market_value_in_eur > 0
    """, [pids]).fetchdf()
    pv = pv.merge(players[["player_id", "date_of_birth"]], on="player_id", how="left")
    pv["date"] = pd.to_datetime(pv["date"])
    pv["age"] = (pv["date"] - pd.to_datetime(pv["date_of_birth"])).dt.days / 365.25
    pv["age_yr"] = np.floor(pv["age"]).astype(int)

    mv_u25 = (
        pv[pv["age_yr"] <= 25]
        .groupby("player_id", as_index=False)["market_value_in_eur"]
        .max()
        .rename(columns={"market_value_in_eur": "mv_peak_u25"})
    )
    pv_sorted = pv.sort_values(["player_id", "market_value_in_eur", "age"], ascending=[True, False, True])
    peak_mv = (
        pv_sorted.groupby("player_id", as_index=False)
        .first()[["player_id", "age"]]
        .rename(columns={"age": "peak_mv_age"})
    )
    players = players.merge(mv_u25, on="player_id", how="left").merge(peak_mv, on="player_id", how="left")

    inj_u26 = con.execute("""
        SELECT ge.player_id,
               SUM(CASE WHEN CAST(FLOOR((ge.date - CAST(p.date_of_birth AS DATE)) / 365.25) AS INTEGER) <= 25 THEN 1 ELSE 0 END) AS inj_u26,
               SUM(CASE WHEN CAST(FLOOR((ge.date - CAST(p.date_of_birth AS DATE)) / 365.25) AS INTEGER) >= 26 THEN 1 ELSE 0 END) AS inj_26plus
        FROM game_events ge
        JOIN players p ON p.player_id = ge.player_id
        WHERE ge.player_id IN (SELECT UNNEST(?))
          AND ge.type = 'Substitutions'
          AND LOWER(ge.description) LIKE '%injur%'
        GROUP BY 1
    """, [pids]).fetchdf()
    players = players.merge(inj_u26, on="player_id", how="left").fillna({"inj_u26": 0, "inj_26plus": 0})
    con.close()
    return top_am, att_mid, players


# ---------------------------------------------------------------------------
# CHART 1: Control-Group Survival & Load x Injury Exit Mechanism
# ---------------------------------------------------------------------------
def build_chart_1(att_mid: pd.DataFrame, players: pd.DataFrame):
    c87 = players[
        players["birth_year"].between(1987, 1995)
        & (players["u26_minutes"] >= 1800)
        & (players["highest_market_value_in_eur"] >= 10_000_000)
    ].copy()
    c87["group"] = np.where(
        c87["u26_minutes"] >= 11000,
        np.where(c87["inj_u26"] >= 5, "Heavy U26 + ≥5 Inj Exits", "Heavy U26 + <5 Inj Exits"),
        np.where(c87["inj_u26"] >= 5, "Mod/Light U26 + ≥5 Inj Exits", "Mod/Light U26 + <5 Inj Exits"),
    )

    yr_mins = att_mid.groupby(["player_key", "birth_year", "age"], as_index=False)["minutes"].sum()
    surv_rows = []
    for age in range(26, 33):
        elig = (
            c87[2025 - c87["birth_year"] >= age]
            .merge(yr_mins[yr_mins["age"] == age], on=["player_key", "birth_year"], how="left")
            .fillna({"minutes": 0})
        )
        for grp, sub in elig.groupby("group"):
            surv_rows.append({
                "age": age,
                "group": grp,
                "n": len(sub),
                "pct_1500": (sub["minutes"] >= 1500).mean() * 100.0,
            })
    surv_df = pd.DataFrame(surv_rows)
    surv_df.to_csv(OUT / "control_group_survival_2x2.csv", index=False)

    heavy_clean_med = float(c87[c87["group"] == "Heavy U26 + <5 Inj Exits"]["post25_minutes"].median())
    mod_inj_med = float(c87[c87["group"] == "Mod/Light U26 + ≥5 Inj Exits"]["post25_minutes"].median())
    heavy_inj = c87[c87["group"] == "Heavy U26 + ≥5 Inj Exits"].sort_values("post25_minutes", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8.2), gridspec_kw={"width_ratios": [1.05, 1.05]})

    styles = [
        ("Heavy U26 + <5 Inj Exits", CYAN, "-", "o", "Heavy U26 (≥11k min) + <5 U26 inj exits (n=41)"),
        ("Heavy U26 + ≥5 Inj Exits", RED, "-", "s", "Heavy U26 (≥11k min) + ≥5 U26 inj exits (n=15)"),
        ("Mod/Light U26 + <5 Inj Exits", BLUE, "--", "^", "Mod/Light (<11k) + <5 U26 inj exits (n=165)"),
        ("Mod/Light U26 + ≥5 Inj Exits", GOLD, "--", "D", "Mod/Light (<11k) + ≥5 U26 inj exits (n=30)"),
    ]
    for grp, col, ls, mk, lbl in styles:
        sub = surv_df[surv_df["group"] == grp].sort_values("age")
        ax1.plot(sub["age"], sub["pct_1500"], color=col, linestyle=ls, marker=mk,
                 linewidth=2.6 if "Heavy" in grp else 2.0, markersize=6, label=lbl, zorder=3)

    # Highlight the age-30 and age-32 divergence inside Heavy U26
    s30_clean = float(surv_df[(surv_df["group"] == "Heavy U26 + <5 Inj Exits") & (surv_df["age"] == 30)]["pct_1500"].iloc[0])
    s30_inj = float(surv_df[(surv_df["group"] == "Heavy U26 + ≥5 Inj Exits") & (surv_df["age"] == 30)]["pct_1500"].iloc[0])
    ax1.vlines(30, s30_inj, s30_clean, color=WHITE, linestyle=":", linewidth=1.4, alpha=0.85)
    ax1.annotate(
        f"Age 30 gap: {s30_clean:.0f}% vs {s30_inj:.0f}%\n(-{s30_clean - s30_inj:.0f} pp)",
        xy=(30, (s30_clean + s30_inj) / 2), xytext=(30.35, 51),
        color=WHITE, fontsize=8.3, fontweight="bold",
        arrowprops={"arrowstyle": "-", "color": WHITE, "lw": 0.9},
    )
    ax1.text(32.12, 44.7, "45%", color=CYAN, fontsize=8.5, fontweight="bold", va="center")
    ax1.text(32.12, 20.0, "20%", color=RED, fontsize=8.5, fontweight="bold", va="center")
    ax1.text(32.12, 12.8, "13%", color=BLUE, fontsize=8, va="center")
    ax1.text(32.12, 5.9, "6%", color=GOLD, fontsize=8, va="center")

    ax1.set_xlim(25.7, 32.8)
    ax1.set_ylim(0, 92)
    ax1.set_xticks(range(26, 33))
    ax1.yaxis.set_major_formatter(PercentFormatter())
    ax1.set_xlabel("Age", color=MUTED, fontweight="bold")
    ax1.set_ylabel("Share playing ≥1,500 Top-5 league minutes (%)", color=MUTED, fontweight="bold")
    ax1.set_title("A. Top-5 Regular Survival by U26 Load × Injury Exits", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    ax1.legend(frameon=False, labelcolor=WHITE, fontsize=8, loc="lower left")
    style_ax(ax1)

    # Panel B: Individual post-25 minutes for all 15 Heavy U26 + >=5 Inj Exits players
    y = np.arange(len(heavy_inj))
    cols_b = [RED if m < 8000 else (GOLD if m < heavy_clean_med else CYAN) for m in heavy_inj["post25_minutes"]]
    ax2.barh(y, heavy_inj["post25_minutes"], color=cols_b, height=0.65, zorder=3)
    ax2.axvline(heavy_clean_med, color=CYAN, linestyle="--", linewidth=1.6, zorder=2,
                label=f"Heavy U26 + <5 Inj median ({heavy_clean_med:,.0f}m)")
    ax2.axvline(mod_inj_med, color=GOLD, linestyle=":", linewidth=1.4, zorder=2,
                label=f"Mod/Light + ≥5 Inj median ({mod_inj_med:,.0f}m)")

    for idx, row in heavy_inj.iterrows():
        m = int(row["post25_minutes"])
        ax2.text(
            m + 260, idx,
            f"{m:,}m  ({int(row['inj_u26'])} U26 inj)",
            va="center", color=WHITE, fontsize=7.9, zorder=5,
            bbox={"facecolor": PANEL, "edgecolor": "none", "pad": 1.0, "alpha": 0.88},
        )
    below_cnt = int((heavy_inj["post25_minutes"] < heavy_clean_med).sum())
    ax2.set_yticks(y, labels=[f"{r['player']} ({int(r['u26_minutes']/1000):.1f}k)" for _, r in heavy_inj.iterrows()])
    ax2.set_xlim(0, float(heavy_inj["post25_minutes"].max()) * 1.32)
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v/1000)}k" if v > 0 else "0"))
    ax2.set_xlabel("Total Top-5 league minutes at age 26+", color=MUTED, fontweight="bold")
    ax2.set_title(f"B. Inside Heavy + ≥5 Injury Group ({below_cnt} of {len(heavy_inj)} Fall Below Clean Median)", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    ax2.legend(frameon=False, labelcolor=WHITE, fontsize=8, loc="lower right")
    style_ax(ax2)

    fig.suptitle("Why Heavy Load Splits Into Ironmen vs. Burnouts: Early Injury Exits Cut Survival in Half",
                 x=0.05, y=0.98, ha="left", fontsize=16.5, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             "Selected Top-Club MF/FW (born 1987–1995, ≥€10M peak, GK/DF excluded) | FBref 1999–2026 & Transfermarkt game_events",
             fontsize=9.5, color=MUTED, ha="left")
    fig.text(0.05, 0.015,
             "Note: Heavy U26 + <5 injury exits sustain 59% regular survival at age 30; ≥5 U26 injury exits drop survival to 33% at 30 and 20% at 32 (Saka already has 27).",
             fontsize=8, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.10, wspace=0.28)

    out_path = OUT / "control-group-survival-and-tail-risk.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# CHART 2: Lagged Red-Zone Season -> Next-Season Breakdown
# ---------------------------------------------------------------------------
def build_chart_2(top_am: pd.DataFrame, att_mid: pd.DataFrame):
    all_comp = pd.read_csv(ALL_COMP_CSV)
    ac_pids = all_comp["player_id"].unique().tolist()

    con = duckdb.connect(str(DB_PATH), read_only=True)
    inj_s = con.execute("""
        SELECT ge.player_id, g.season AS season_start_str, COUNT(*) AS inj_subs
        FROM game_events ge
        JOIN games g ON g.game_id = ge.game_id
        WHERE ge.player_id IN (SELECT UNNEST(?))
          AND ge.type = 'Substitutions'
          AND LOWER(ge.description) LIKE '%injur%'
        GROUP BY 1, 2
    """, [ac_pids]).fetchdf()
    con.close()
    inj_s["season_start"] = pd.to_numeric(inj_s["season_start_str"], errors="coerce")

    ac = all_comp.merge(inj_s[["player_id", "season_start", "inj_subs"]], on=["player_id", "season_start"], how="left")
    ac["inj_subs"] = ac["inj_subs"].fillna(0)
    ac = ac.sort_values(["player_id", "season_start"]).reset_index(drop=True)

    streaks = []
    cur_pid, cur_s, prev_yr = None, 0, None
    for _, r in ac.iterrows():
        if r["player_id"] != cur_pid or (prev_yr is not None and r["season_start"] != prev_yr + 1):
            cur_pid, cur_s = r["player_id"], 0
        cur_s = cur_s + 1 if r["total_all_comp_min"] >= 3000 else 0
        streaks.append(cur_s)
        prev_yr = r["season_start"]
    ac["streak_3k"] = streaks

    nxt = ac[["player_id", "season_start", "total_all_comp_min", "inj_subs"]].copy()
    nxt["season_start"] = nxt["season_start"] - 1
    nxt = nxt.rename(columns={"total_all_comp_min": "next_min", "inj_subs": "next_inj_subs"})
    lag_ac = ac.merge(nxt, on=["player_id", "season_start"], how="inner")
    lag_ac = lag_ac[(lag_ac["age_approx"].between(17, 28)) & (lag_ac["season_start"] <= 2024) & (lag_ac["total_all_comp_min"] >= 500)].copy()
    lag_ac["streak_bin"] = lag_ac["streak_3k"].clip(upper=3)

    streak_sum = (
        lag_ac.groupby("streak_bin", as_index=False)
        .agg(
            n=("player_id", "count"),
            pct_2plus_inj=("next_inj_subs", lambda s: (s >= 2).mean() * 100.0),
            mean_next_inj=("next_inj_subs", "mean"),
        )
    )

    # Panel B: FBref Season t minutes_pct -> Season t+1 share collapse
    fb_top_keys = top_am[["player_key", "birth_year"]].drop_duplicates()
    fb_all = (
        att_mid.groupby(["player_key", "birth_year", "season_start"], as_index=False)
        .agg(minutes=("minutes", "sum"), minutes_pct=("minutes_pct", "max"), age=("age", "first"))
        .merge(fb_top_keys, on=["player_key", "birth_year"], how="inner")
        .sort_values(["player_key", "birth_year", "season_start"])
        .reset_index(drop=True)
    )
    fb_nxt = fb_all[["player_key", "birth_year", "season_start", "minutes", "minutes_pct"]].copy()
    fb_nxt["season_start"] = fb_nxt["season_start"] - 1
    fb_nxt = fb_nxt.rename(columns={"minutes": "next_min", "minutes_pct": "next_pct"})
    fb_lag = fb_all.merge(fb_nxt, on=["player_key", "birth_year", "season_start"], how="inner")
    fb_lag = fb_lag[(fb_lag["age"].between(18, 28)) & (fb_lag["minutes_pct"].notna()) & (fb_lag["season_start"] <= 2024)].copy()
    fb_lag["pct_bin"] = pd.cut(fb_lag["minutes_pct"], bins=[-1, 40, 65, 80, 105], labels=["<40%", "40%–65%", "65%–80%", "80%+"])
    fb_lag["drop_25pp"] = (fb_lag["minutes_pct"] - fb_lag["next_pct"]) >= 25.0
    fb_lag["delta_min"] = fb_lag["next_min"] - fb_lag["minutes"]

    fb_sum = (
        fb_lag.groupby("pct_bin", observed=False, as_index=False)
        .agg(
            n=("player_key", "count"),
            pct_drop_25pp=("drop_25pp", lambda s: s.mean() * 100.0),
            med_delta_min=("delta_min", "median"),
        )
    )

    out_csv = pd.concat([
        streak_sum.assign(panel="A_all_comp_streak_3000m"),
        fb_sum.assign(panel="B_fbref_minutes_pct"),
    ], ignore_index=True)
    out_csv.to_csv(OUT / "lagged_redzone_season_risk.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8.0), gridspec_kw={"width_ratios": [1.0, 1.0]})

    # Panel A
    x1 = np.arange(len(streak_sum))
    cols_a = [BLUE, MINT, GOLD, RED]
    bars1 = ax1.bar(x1, streak_sum["pct_2plus_inj"], color=cols_a, width=0.56, zorder=3)
    for b, (_, r) in zip(bars1, streak_sum.iterrows()):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.5,
                 f"{h:.1f}%\n(avg {r['mean_next_inj']:.2f} exits)",
                 ha="center", va="bottom", color=WHITE, fontsize=8.5, fontweight="bold")
    lbls_a = ["0 seasons\n(n=4,436)", "1 season\n(n=677)", "2 straight\n(n=239)", "3+ straight\n(n=236)"]
    ax1.set_xticks(x1, labels=lbls_a)
    ax1.set_ylim(0, 27.5)
    ax1.yaxis.set_major_formatter(PercentFormatter())
    ax1.set_xlabel("Consecutive ≥3,000-min all-competition seasons ending in Season t", color=MUTED, fontweight="bold")
    ax1.set_ylabel("Players suffering ≥2 injury exits in Season t+1 (%)", color=MUTED, fontweight="bold")
    ax1.set_title("A. Consecutive 3,000+ Min Seasons → +46% Injury-Exit Risk", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    ax1.annotate(
        "+46% jump in 2+ injury-exit\nseasons (14.8% → 21.6%)",
        xy=(3, 21.6), xytext=(1.55, 24.4),
        color=RED, fontsize=8.8, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.2},
    )
    style_ax(ax1)

    # Panel B
    x2 = np.arange(len(fb_sum))
    cols_b = [BLUE, MINT, GOLD, CORAL]
    bars2 = ax2.bar(x2, fb_sum["pct_drop_25pp"], color=cols_b, width=0.56, zorder=3)
    for b, (_, r) in zip(bars2, fb_sum.iterrows()):
        h = b.get_height()
        dm = int(round(r["med_delta_min"]))
        sign = "+" if dm > 0 else ""
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.8,
                 f"{h:.1f}%\n(med Δ {sign}{dm:,}m)",
                 ha="center", va="bottom", color=WHITE, fontsize=8.5, fontweight="bold")
    lbls_b = [f"{r['pct_bin']}\n(n={int(r['n']):,})" for _, r in fb_sum.iterrows()]
    ax2.set_xticks(x2, labels=lbls_b)
    ax2.set_ylim(0, 44)
    ax2.yaxis.set_major_formatter(PercentFormatter())
    ax2.set_xlabel("Season t team league minute share (FBref ages 18–28)", color=MUTED, fontweight="bold")
    ax2.set_ylabel("Seasons followed by ≥25 pp share drop in Season t+1 (%)", color=MUTED, fontweight="bold")
    ax2.set_title("B. 80%+ Minute-Share Saturation Triggers Next-Season Drop", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    style_ax(ax2)

    fig.suptitle("The Red-Zone Mechanism: Heavy Congestion Precedes Next-Year Injury & Availability Drops",
                 x=0.05, y=0.98, ha="left", fontsize=16.5, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             "Lagged Season t → Season t+1 across ages 17–28 (late-career decline excluded) | Transfermarkt 2012–2025 (n=5,588) & FBref 1999–2025 (n=10,365)",
             fontsize=9.2, color=MUTED, ha="left")
    fig.text(0.05, 0.015,
             "Note: Panel A tracks consecutive ≥3,000 all-comp min seasons with ≥500 min in Season t; Panel B measures YoY league minute-share change.",
             fontsize=8, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.11, wspace=0.22)

    out_path = OUT / "lagged-redzone-injury-risk.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# CHART 3: Career Length & Peak Age Compression
# ---------------------------------------------------------------------------
def build_chart_3(players: pd.DataFrame):
    mg = pd.read_csv(MISSED_CSV)
    mg_m = mg.merge(players[["player_id", "peak_mv_age", "last_reg_age", "last_top5_age"]], on="player_id", how="left")

    tier_order = ["Low (<32%)", "Mid (32–46%)", "High (>46%)"]
    a_rows = []
    for t in tier_order:
        sub = mg_m[mg_m["miss_tier"] == t]
        a_rows.append({
            "label": t,
            "n": len(sub),
            "peak_mv_age": sub["peak_mv_age"].median(),
            "last_reg_age": sub["last_reg_age"].median(),
            "last_reg_p25": sub["last_reg_age"].quantile(0.25),
            "last_top5_age": sub["last_top5_age"].median(),
        })
    adf = pd.DataFrame(a_rows)

    # Panel B: Teenage debut age (Peak MV age) + Load x Injury (Last regular >=1,500m age)
    c_deb = players[
        players["birth_year"].between(1983, 1994)
        & (players["u26_minutes"] >= 1800)
        & (players["mv_peak_u25"] >= 15_000_000)
    ].copy()
    c_deb["debut_tier"] = pd.cut(c_deb["debut_age"], bins=[0, 18, 20, 25], labels=["Debut ≤18", "Debut 19–20", "Debut 21+"])

    c87 = players[
        players["birth_year"].between(1987, 1995)
        & (players["u26_minutes"] >= 1800)
        & (players["highest_market_value_in_eur"] >= 10_000_000)
    ].copy()
    c87["group"] = np.where(
        c87["u26_minutes"] >= 11000,
        np.where(c87["inj_u26"] >= 5, "Heavy U26 + ≥5 Inj", "Heavy U26 + <5 Inj"),
        np.where(c87["inj_u26"] >= 5, "Mod/Light + ≥5 Inj", "Mod/Light + <5 Inj"),
    )

    b_rows = []
    for lbl in ["Debut ≤18", "Debut 19–20", "Debut 21+"]:
        s = c_deb[c_deb["debut_tier"] == lbl]["peak_mv_age"].dropna()
        b_rows.append({"section": "Peak MV Age", "label": f"{lbl} (n={len(s)})", "med": s.median(), "p25": s.quantile(0.25), "p75": s.quantile(0.75)})
    s6k = c_deb[c_deb["u21_minutes"] >= 6000]["peak_mv_age"].dropna()
    b_rows.append({"section": "Peak MV Age", "label": f"6k+ U21 min (n={len(s6k)})", "med": s6k.median(), "p25": s6k.quantile(0.25), "p75": s6k.quantile(0.75)})

    for grp in ["Heavy U26 + <5 Inj", "Heavy U26 + ≥5 Inj", "Mod/Light + <5 Inj", "Mod/Light + ≥5 Inj"]:
        s = c87[c87["group"] == grp]["last_reg_age"].dropna()
        b_rows.append({"section": "Last ≥1,500m Age", "label": f"{grp} (n={len(s)})", "med": s.median(), "p25": s.quantile(0.25), "p75": s.quantile(0.75)})

    bdf = pd.DataFrame(b_rows)
    pd.concat([adf.assign(panel="A_missed_tiers"), bdf.assign(panel="B_debut_and_load_inj")], ignore_index=True).to_csv(
        OUT / "career_length_peak_age_summary.csv", index=False
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8.0), gridspec_kw={"width_ratios": [1.0, 1.08]})

    # Panel A: Career milestone compression across U26 missed-game tiers
    y1 = np.arange(len(adf))[::-1]
    for yi, (_, r) in zip(y1, adf.iterrows()):
        ax1.hlines(yi, r["peak_mv_age"], r["last_top5_age"], color=GRID, linewidth=6, alpha=0.9, zorder=2)
        ax1.hlines(yi, r["peak_mv_age"], r["last_reg_age"], color=CORAL if "High" in r["label"] else CYAN,
                   linewidth=6, alpha=0.85, zorder=3)
        ax1.scatter(r["peak_mv_age"], yi, color=GOLD, s=110, zorder=4)
        ax1.scatter(r["last_reg_age"], yi, color=RED if "High" in r["label"] else MINT, s=110, zorder=4)
        ax1.scatter(r["last_top5_age"], yi, color=BLUE, s=110, zorder=4)
        ax1.text(r["peak_mv_age"], yi + 0.16, f"{r['peak_mv_age']:.1f}", ha="center", color=GOLD, fontsize=8.8, fontweight="bold")
        ax1.text(r["last_reg_age"], yi + 0.16, f"{r['last_reg_age']:.1f}", ha="center",
                 color=RED if "High" in r["label"] else MINT, fontsize=8.8, fontweight="bold")
        ax1.text(r["last_top5_age"] + 0.12, yi, f"{r['last_top5_age']:.1f}", va="center", color=BLUE, fontsize=8.8, fontweight="bold")

    ax1.set_yticks(y1, labels=[f"{r['label']}\n(n={int(r['n'])})" for _, r in adf.iterrows()])
    ax1.set_xlim(23.5, 32.3)
    ax1.set_ylim(-0.6, 2.7)
    ax1.set_xlabel("Median player age (years)", color=MUTED, fontweight="bold")
    ax1.set_title("A. U26 Missed-Game Tiers Compress Prime Span by 3 Years", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    handles_a = [
        Line2D([0], [0], marker="o", ls="none", color=GOLD, markersize=8, label="Peak market value age"),
        Line2D([0], [0], marker="o", ls="none", color=MINT, markersize=8, label="Last ≥1,500m Top-5 season (Low/Mid)"),
        Line2D([0], [0], marker="o", ls="none", color=RED, markersize=8, label="Last ≥1,500m Top-5 season (High Missed: 27.0)"),
        Line2D([0], [0], marker="o", ls="none", color=BLUE, markersize=8, label="Last Top-5 season (any minutes)"),
    ]
    ax1.legend(handles=handles_a, frameon=False, labelcolor=WHITE, fontsize=7.8, loc="lower left")
    style_ax(ax1)

    # Panel B: IQR range & median for Peak MV Age (top block) and Last Regular Age (bottom block)
    # Order top-to-bottom cleanly with a visual separator
    y_pos = np.array([8.2, 7.2, 6.2, 5.2, 3.2, 2.2, 1.2, 0.2])
    colors_b = [CORAL, GOLD, BLUE, RED, CYAN, RED, BLUE, GOLD]
    for yp, col, (_, r) in zip(y_pos, colors_b, bdf.iterrows()):
        ax2.hlines(yp, r["p25"], r["p75"], color=col, linewidth=4.5, alpha=0.65, zorder=2)
        ax2.scatter(r["med"], yp, color=col, s=110, edgecolors=WHITE, linewidth=0.9, zorder=4)
        ax2.text(r["p75"] + 0.18, yp, f"med {r['med']:.1f}  (IQR {r['p25']:.1f}–{r['p75']:.1f})",
                 va="center", color=WHITE, fontsize=8.0)

    ax2.axhline(4.2, color=GRID, linestyle="--", linewidth=1.2)
    ax2.text(22.3, 8.75, "PEAK MARKET VALUE AGE (born 1983–1994, ≥€15M U25 peak)", color=GOLD, fontsize=8.3, fontweight="bold")
    ax2.text(22.3, 3.75, "LAST ≥1,500-MIN TOP-5 SEASON AGE (born 1987–1995, ≥€10M peak)", color=CYAN, fontsize=8.3, fontweight="bold")
    ax2.set_yticks(y_pos, labels=bdf["label"])
    ax2.set_xlim(22.0, 38.2)
    ax2.set_ylim(-0.5, 9.2)
    ax2.set_xlabel("Age (median dot & 25th–75th percentile bar)", color=MUTED, fontweight="bold")
    ax2.set_title("B. Teenage Entry Pulls Peak Earlier; Injury Exits Cut Regular Span", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    style_ax(ax2)

    fig.suptitle("Peak Age & Career Runway: Early Congestion Compresses Elite Prime Years",
                 x=0.05, y=0.98, ha="left", fontsize=16.5, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             "Complete Selected Top-Club cohorts (GK/DF excluded) | FBref 1999–2026 & Transfermarkt valuations / game_events",
             fontsize=9.5, color=MUTED, ha="left")
    fig.text(0.05, 0.015,
             "Note: Panel A uses the n=192 Big-Club regulars cohort; Panel B contrasts teenage entry (Peak MV age) and U26 load × injury exits (last ≥1,500m season).",
             fontsize=8, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.10, wspace=0.32)

    out_path = OUT / "career-length-and-peak-age-by-load.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    top_am, att_mid, players = load_core_tables()
    build_chart_1(att_mid, players)
    build_chart_2(top_am, att_mid)
    build_chart_3(players)


if __name__ == "__main__":
    main()
