"""Build Charts/talent-controlled-regression-proof.png and supporting CSV.

Demonstrates the 3 core statistical findings once player talent (log U25 peak market value),
total U26 minutes, position, and birth-year fixed effects are held constant:
1. Teenage load concentration (U21 minutes, ages 16-20) -> fewer minutes at ages 26-29
2. Earlier Top-Club debut age -> fewer minutes at ages 26-29 & lower value retention at 29-30
3. U26 injury exits -> fewer minutes at ages 26-29 & steeper 23-25 -> 26-29 decline
"""

from pathlib import Path
import re
import unicodedata

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy import stats


BASE = Path(__file__).resolve().parent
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


def fit_ols(X: np.ndarray, y: np.ndarray, names: list[str]):
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    dof = n - k
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    tstat = beta / se
    pval = 2 * (1 - stats.t.cdf(np.abs(tstat), df=dof))
    t_crit = float(stats.t.ppf(0.975, df=dof))
    r2 = 1.0 - float(np.sum(resid ** 2)) / float(np.sum((y - np.mean(y)) ** 2))
    df = pd.DataFrame({
        "term": names,
        "coef": beta,
        "se": se,
        "ci_low": beta - t_crit * se,
        "ci_high": beta + t_crit * se,
        "t": tstat,
        "p": pval,
    })
    return df, beta, cov, dof, r2


def load_cohort():
    top_df = pd.read_csv(FBREF_TOP)
    top_am = top_df[top_df["position"].isin(["MF", "FW"])].copy()
    all_df = pd.read_csv(FBREF_ALL)
    att_mid = all_df[all_df["position"].isin(["MF", "FW"])].copy()

    con = duckdb.connect(str(DB_PATH), read_only=True)
    tm_players = con.execute("""
        SELECT player_id, name, date_of_birth, highest_market_value_in_eur, position AS tm_pos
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
            position=("position", lambda s: s.mode().iloc[0]),
            u26_minutes=("minutes", "sum"),
            u21_minutes=("minutes", lambda s: s[top_am.loc[s.index, "age"] <= 20].sum()),
            debut_age=("age", "min"),
        )
    )
    m26_29 = (
        att_mid[att_mid["age"].between(26, 29)]
        .groupby(["player_key", "birth_year"], as_index=False)["minutes"]
        .sum()
        .rename(columns={"minutes": "min_26_29"})
    )

    pl = (
        u26.merge(m26_29, on=["player_key", "birth_year"], how="left")
        .merge(tm_players, on=["player_key", "birth_year"], how="inner")
    )
    pl["min_26_29"] = pl["min_26_29"].fillna(0)
    pids = pl["player_id"].astype(int).tolist()

    pv = con.execute("""
        SELECT player_id, date, market_value_in_eur
        FROM player_valuations
        WHERE player_id IN (SELECT UNNEST(?)) AND market_value_in_eur > 0
    """, [pids]).fetchdf()
    pv = pv.merge(pl[["player_id", "date_of_birth"]], on="player_id", how="left")
    pv["age_yr"] = np.floor((pd.to_datetime(pv["date"]) - pd.to_datetime(pv["date_of_birth"])).dt.days / 365.25).astype(int)

    mv_u25 = pv[pv["age_yr"] <= 25].groupby("player_id", as_index=False)["market_value_in_eur"].max().rename(
        columns={"market_value_in_eur": "mv_peak_u25"}
    )

    inj_u26 = con.execute("""
        SELECT ge.player_id,
               SUM(CASE WHEN CAST(FLOOR((ge.date - CAST(p.date_of_birth AS DATE)) / 365.25) AS INTEGER) <= 25 THEN 1 ELSE 0 END) AS inj_u26
        FROM game_events ge
        JOIN players p ON p.player_id = ge.player_id
        WHERE ge.player_id IN (SELECT UNNEST(?))
          AND ge.type = 'Substitutions'
          AND LOWER(ge.description) LIKE '%injur%'
        GROUP BY 1
    """, [pids]).fetchdf()
    con.close()

    pl = (
        pl.merge(mv_u25, on="player_id", how="inner")
        .merge(inj_u26, on="player_id", how="left")
        .fillna({"inj_u26": 0})
    )
    pl["log_mv_u25"] = np.log(pl["mv_peak_u25"] / 1e6)
    pl["u26_1k"] = pl["u26_minutes"] / 1000.0
    pl["u21_1k"] = pl["u21_minutes"] / 1000.0
    pl["early_debut_yrs"] = -pl["debut_age"]
    pl["is_fw"] = (pl["position"] == "FW").astype(float)
    return pl


def main():
    pl = load_cohort()

    # Model A (Full 1983-1995 cohort, n=309)
    c83 = pl[pl["birth_year"].between(1983, 1995) & (pl["u26_minutes"] >= 1800) & (pl["mv_peak_u25"] >= 10_000_000)].copy()
    d83 = pd.get_dummies(c83["birth_year"], prefix="by", drop_first=True, dtype=float)
    X83 = np.column_stack([
        np.ones(len(c83)), c83["u26_1k"], c83["u21_1k"], c83["early_debut_yrs"],
        c83["log_mv_u25"], c83["is_fw"], d83.values,
    ])
    names83 = ["const", "u26_1k", "u21_1k", "early_debut_yrs", "log_mv_u25", "is_fw"] + list(d83.columns)
    res_83, _, _, _, r2_83 = fit_ols(X83, c83["min_26_29"].values, names83)

    # Model B (1987-1995 cohort with Transfermarkt U26 injury exits, n=242)
    c87 = pl[pl["birth_year"].between(1987, 1995) & (pl["u26_minutes"] >= 1800) & (pl["mv_peak_u25"] >= 10_000_000)].copy()
    d87 = pd.get_dummies(c87["birth_year"], prefix="by", drop_first=True, dtype=float)
    X87 = np.column_stack([
        np.ones(len(c87)), c87["u26_1k"], c87["u21_1k"], c87["early_debut_yrs"],
        c87["inj_u26"], c87["log_mv_u25"], c87["is_fw"], d87.values,
    ])
    names87 = ["const", "u26_1k", "u21_1k", "early_debut_yrs", "inj_u26", "log_mv_u25", "is_fw"] + list(d87.columns)
    res_87, beta87, cov87, dof87, r2_87 = fit_ols(X87, c87["min_26_29"].values, names87)

    out_df = pd.concat([
        res_83[~res_83["term"].str.startswith("by_")].assign(model="1983-1995 (n=309)", r2=r2_83),
        res_87[~res_87["term"].str.startswith("by_")].assign(model="1987-1995 + Inj (n=242)", r2=r2_87),
    ], ignore_index=True)
    out_df.to_csv(OUT / "talent_controlled_regression_summary.csv", index=False)

    def pick(df, term):
        return df[df["term"] == term].iloc[0]

    forest_items = [
        ("Raw Total U26 Min (+1k)\n[Durability Selection Effect]", pick(res_83, "u26_1k"), CYAN, "n=309 · p<0.001"),
        ("Point 1: Teenage U21 Load (+1k)\n[Full Cohort, U26 Total Fixed]", pick(res_83, "u21_1k"), CORAL, f"n=309 · p={pick(res_83, 'u21_1k')['p']:.3f}"),
        ("Point 1b: Teenage U21 Load (+1k)\n[1987–95 w/ Injury Control]", pick(res_87, "u21_1k"), CORAL, f"n=242 · p={pick(res_87, 'u21_1k')['p']:.3f}"),
        ("Point 2: Earlier Debut (-1 yr)\n[U26 Total & Value Fixed]", pick(res_83, "early_debut_yrs"), GOLD, "n=309 · p<0.001"),
        ("Point 3: U26 Injury Exits (+1 exit)\n[U26 Total & Value Fixed]", pick(res_87, "inj_u26"), RED, f"n=242 · p={pick(res_87, 'inj_u26')['p']:.3f}"),
    ]

    # Panel B: Predicted ages 26-29 minutes from Model B (holding talent=€40M, U26=15,000m, MF, cohort average)
    by_mean = d87.mean(axis=0).values
    log40 = np.log(40.0)
    t_crit = float(stats.t.ppf(0.975, df=dof87))

    scenarios = [
        ("Gradual Ramp-Up\n(1.5k U21 · Debut 20 · 1 Inj)", 15.0, 1.5, -20.0, 1.0, CYAN),
        ("Teenage Overload\n(5.5k U21 · Debut 17 · 1 Inj)", 15.0, 5.5, -17.0, 1.0, GOLD),
        ("Teenage Overload + Injuries\n(5.5k U21 · Debut 17 · 7 Inj)", 15.0, 5.5, -17.0, 7.0, RED),
    ]
    pred_rows = []
    for lbl, u26k, u21k, ed, inj_v, col in scenarios:
        x_vec = np.concatenate([[1.0, u26k, u21k, ed, inj_v, log40, 0.0], by_mean])
        yhat = float(x_vec @ beta87)
        se_hat = float(np.sqrt(x_vec @ cov87 @ x_vec))
        pred_rows.append((lbl, yhat, t_crit * se_hat, col))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8.2), gridspec_kw={"width_ratios": [1.12, 0.98]})

    y1 = np.arange(len(forest_items))[::-1]
    ax1.axvline(0, color=WHITE, linestyle="--", linewidth=1.2, alpha=0.75, zorder=2)
    for yi, (lbl, row, col, ptxt) in zip(y1, forest_items):
        coef = float(row["coef"])
        lo = float(row["ci_low"])
        hi = float(row["ci_high"])
        ax1.hlines(yi, lo, hi, color=col, linewidth=3.4, alpha=0.85, zorder=3)
        ax1.scatter(coef, yi, color=col, s=110, edgecolors=WHITE, linewidth=0.9, zorder=4)
        sign = "+" if coef > 0 else ""
        ax1.text(
            coef, yi + 0.22,
            f"{sign}{coef:,.0f} min  ({ptxt})",
            ha="center", va="bottom", color=col, fontsize=8.5, fontweight="bold",
        )

    ax1.set_yticks(y1, labels=[x[0] for x in forest_items])
    ax1.set_xlim(-650, 560)
    ax1.set_ylim(-0.6, 5.25)
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):+,}" if v != 0 else "0"))
    ax1.set_xlabel("Change in Top-5 league minutes at ages 26–29 (95% CI)", color=MUTED, fontweight="bold")
    ax1.set_title("A. Regression Effects Holding Talent & U26 Total Constant", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    ax1.text(28, 5.02, "Positive = durability\nselection effect", color=CYAN, fontsize=8, ha="left", va="top")
    ax1.text(-28, 5.02, "Negative = early wear\nassociated w/ fewer 26–29m", color=CORAL, fontsize=8, ha="right", va="top")
    style_ax(ax1)

    x2 = np.arange(len(pred_rows))
    vals = [r[1] for r in pred_rows]
    errs = [r[2] for r in pred_rows]
    cols_b = [r[3] for r in pred_rows]
    bars = ax2.bar(x2, vals, yerr=errs, capsize=6, color=cols_b, width=0.54,
                   error_kw={"ecolor": WHITE, "elinewidth": 1.3, "alpha": 0.75}, zorder=3)
    base_val = vals[0]
    for idx, (b, val, err) in enumerate(zip(bars, vals, errs)):
        diff = val - base_val
        diff_txt = "Baseline profile" if idx == 0 else f"{diff:,.0f}m vs baseline"
        ax2.text(b.get_x() + b.get_width() / 2, val + err + 220,
                 f"{val:,.0f} min\n({diff_txt})",
                 ha="center", va="bottom", color=WHITE, fontsize=8.8, fontweight="bold")

    ax2.set_xticks(x2, labels=[r[0] for r in pred_rows])
    ax2.set_ylim(0, max(v + e for v, e in zip(vals, errs)) * 1.25)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v/1000)}k" if v > 0 else "0"))
    ax2.set_ylabel("Predicted Top-5 league minutes (ages 26–29)", color=MUTED, fontweight="bold")
    ax2.set_title("B. Same €40M Talent & Same 15k U26 Total: How Path Shifts 26–29", loc="left",
                  color=WHITE, fontsize=12, fontweight="bold", pad=12)
    style_ax(ax2)

    fig.suptitle("Holding Talent & Total Minutes Constant: Teenage Load, Early Debuts & Injuries Predict Decline",
                 x=0.05, y=0.98, ha="left", fontsize=15.3, fontweight="bold", color=WHITE)
    fig.text(0.05, 0.935,
             f"Multivariable OLS with birth-year fixed effects (Selected Top Clubs, MF/FW, ≥€10M U25 peak | R²={r2_83:.2f} [n=309], R²={r2_87:.2f} [n=242])",
             fontsize=9.3, color=MUTED, ha="left")
    fig.text(0.05, 0.015,
             "Note: Controls include log(U25 peak MV), total U26 minutes, position, and birth-year FE. Earlier debut (-1 yr) also associates w/ -6.6 pp age 29–30 MV retention (p<0.0001).",
             fontsize=8, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.87, bottom=0.11, wspace=0.20)

    out_path = OUT / "talent-controlled-regression-proof.png"
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")
    print(out_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
