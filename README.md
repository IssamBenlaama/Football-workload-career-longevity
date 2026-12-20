# The Mileage Tax — Does Playing Too Much Before 26 Shorten Elite Football Careers?

An end-to-end empirical sports analytics study analyzing **27 seasons (`1999/00 – 2025/26`)** of Top-5 European league data (`FBref`) matched with **Transfermarkt** valuations, all-competition appearances (`2012–2026`), club schedules (`club_games`), and in-match injury substitutions (`game_events`).

> **Core takeaway:** Raw under-26 minutes look durable when unadjusted because elite players play more both before and after 26. Once player quality (`log` U25 peak market value), total U26 minutes, position, and birth year are held constant, **heavy teenage load (U21 minutes)**, **earlier Top-Club debuts**, and **early U26 injury exits** are all significantly associated with fewer playing minutes in ages 26–29 (`R² = 0.31–0.32`, `p < 0.05`).

---

## Scope & Methodology

- **Positions:** Attackers and Midfielders (`MF + FW`) only — Goalkeepers (`GK`) and Defenders (`DF`) are excluded across both FBref and Transfermarkt filters.
- **Clubs:** 26 Selected Top Clubs across Europe's Top-5 leagues (`Premier League` Big Six, `La Liga`, `Bundesliga`, `Serie A`, `Ligue 1`) so U26 cohorts are not distorted by smaller-club rotation noise, while post-25 follow-up tracks players across **all** Top-5 clubs (`72,978` rows across `17,763` players).
- **Datasets Generated (`Charts/`):**
  - `Charts/all_fbref_top5_tidy.csv` (`72,978` player-season rows, `1999/00 – 2025/26`).
  - `Charts/early_minutes_tidy.csv` (`10,163` Selected Top-Club `MF+FW` rows across `2,996` players).
  - `Charts/all_competitions_selected_clubs_2012_2026.csv` (`11,238` season rows) & `Charts/all_competitions_u26_summary_2012_2026.csv` (`1,423` U26 players).
  - Analytical summary CSVs for regression (`talent_controlled_regression_summary.csv`), survival splits (`control_group_survival_2x2.csv`), lagged congestion (`lagged_redzone_season_risk.csv`), prime compression (`career_length_peak_age_summary.csv`), and all-competition injury reports (`other_competitions_injury_report.csv`).

---

## Key Empirical Findings

1. **Talent-Controlled Multivariable OLS (`n = 309` born `1983–1995`; `n = 242` born `1987–1995` with injury logs):**
   - **Durability selection bias:** Unadjusted total U26 minutes correlate positively with ages 26–29 minutes (`+320m` per `1k` U26 min, `p < 0.001`).
   - **Teenage U21 concentration (`ages 16–20`):** Holding talent and total U26 minutes fixed, every `+1,000` U21 minutes is associated with **`-266m`** (`p = 0.035`, `n=309`) to **`-339m`** (`p = 0.019`, `n=242`) fewer Top-5 minutes at ages 26–29.
   - **Earlier Top-Club debut:** Each year younger at debut is associated with **`-350m`** at ages 26–29 (`p < 0.001`) and **`-6.6 percentage points`** lower market-value retention at age 29–30 (`p < 0.0001`).
   - **Early U26 injury exits:** Each U26 in-match injury exit is associated with **`-210m`** at ages 26–29 (`p = 0.019`).
2. **Control-Group Survival Split (`n = 41` vs. `n = 15`, born `1987–1995`, `≥€10M` peak):**
   - Among Heavy U26 stars (`≥11k` min), players with `<5` U26 injury exits sustain **`58.5%`** Top-5 regular survival (`≥1,500` min/yr) at age 30 (`44.7%` at 32). Those with `≥5` U26 injury exits drop to **`33.3%`** at age 30 and **`20.0%`** at 32 (`11 of 15` below the clean heavy-load median).
3. **Hidden Non-League Congestion (`2012–2026`):**
   - Domestic league tables miss **`20%–35%`** of U26 load across profiled stars (`28.1%` avg; `5,419m` cohort median across `n=1,423`): `+7,096m` for Jude Bellingham, `+6,942m` for Phil Foden, `+6,342m` for Marcus Rashford, `+4,881m` for Bukayo Saka, and `+4,022m` (`35.4%`) for Lamine Yamal.
4. **Lagged Season-to-Season Pattern (`ages 17–28`):**
   - Across `n=5,588` all-competition seasons, `3+` consecutive `≥3,000`-minute seasons precede a **`+46%`** jump in next-season `2+` injury-exit risk (`14.8% → 21.6%`). Across `n=10,365` FBref seasons, `80%+` league minute-share seasons are followed by a `≥25 pp` drop `35.5%` of the time.
5. **Active Case Studies & Next-Wave U21s:**
   - **Bukayo Saka** logged `17,343` PL minutes by age 23 (`98.8th` pct) and stacked **`27`** in-match injury exits (`~12.1` per `10k` all-comp min, `#1` worldwide among `born 1995+` Top-Club peers) around his `2024/25` hamstring absence (`50.6%` PL share).
   - **Lamine Yamal** (`7,327` league minutes at age 18) ranks **`#1` all-time before turning 19** (`+70%` ahead of Saka's age-18 pace).

---

## Limitations & Scope Notes

- **Observational, not causal proof:** Even with talent, debut age, and birth-year controls (`R² = 0.31–0.32`), tactical changes, genetics, coaching, and off-pitch context still influence individual trajectories.
- **In-match injury proxy:** Transfermarkt `game_events` tracks in-match injury-forced substitutions (`2012+`), missing off-pitch training injuries and post-match scans, and raw exit counts partly reflect playing-time exposure.
- **Conservative all-competition totals:** Transfermarkt `appearances` omits UEFA Nations League, WC/Euro qualifiers, friendlies, U21/youth caps, and EFL Cup (`CGB`) metadata—making all-competition totals a conservative lower bound (e.g., Saka logs `22,288m` here vs. `~28,440m` full career club + country minutes).

---

## Repository Structure

### Core Analytical & Modeling Scripts
- `post25_career_impact_charts.py` — Post-25 market value crashes, playing-intensity erosion (`-10.9 pp` at 26), injury-exit rates, club tier downfall matrix, and Top-35 Ironmen vs. Early Exits split.
- `proof_and_mechanism_charts.py` — `2×2` U26 Load × Injury survival split (`n=41 vs. 15`), lagged Season $t \rightarrow t+1$ congestion risk, and peak-age / career-runway compression.
- `regression_proof_chart.py` — Multivariable OLS models with birth-year fixed effects (`n=309` / `242`) holding talent, total U26 minutes, and position constant.
- `other_competitions_and_missed_games.py` & `other_competitions_injury_chart.py` — Transfermarkt all-competition ETL (`2012–2026`), hidden non-league load, paired 16-star injury report, and U26 missed-games vs. post-25 output (`n=192`).
- `premier_league_and_active_charts.py` — Premier League Big Six, Saka's `n=21` workload twins, Saka's injury toll, active PL stars monitor, and 2003–2007 next-wave teenagers.

### Supporting Scripts & Presentation Builders
- `early_minutes_analysis.py`, `early_load_distribution.py`, `early_load_comparison_charts.py`, `early_load_top20_scatter.py`, `early_minutes_market_value_trajectory.py`, `early_minutes_advanced.py`, `premier_league_big_six_top15_scatter.py` — Data ingestion (`FBref` HTML parser), cohort percentiles, K-means archetypes, league leaderboards, and debut-age charts.
- `build_og_cover.py` — Generates the `1200×1200` tactical pitch cover (`Charts/project-cover-banner.png`) and `1200×630` Open Graph preview.
- `build_slide8_caveats.py` — Generates the methodology & caveats summary card (`Charts/slide8-what-this-does-not-show.png`).
- `build_linkedin_carousel.py` — Generates the 10-slide `16:9` summary PDF (`Charts/LinkedIn_Workload_Carousel.pdf`).
- `brand_all_charts.py` — Idempotently stamps the LinkedIn signature footer across all PNGs in `Charts/`.

*Note: Raw scraped FBref HTML snapshots and `transfermarkt-datasets.duckdb` are excluded via `.gitignore` due to size; all processed cohort CSVs and generated visuals are included in `Charts/`.*

---

## Featured Charts

![Project Cover](Charts/project-cover-banner.png)
![Regression Proof](Charts/talent-controlled-regression-proof.png)
![Survival Split](Charts/control-group-survival-and-tail-risk.png)
![Ironmen vs Early Exits](Charts/post25-ironmen-vs-early-retirements.png)
![Saka Injury Toll](Charts/saka-and-pl-stars-injury-toll.png)
![Hidden Load](Charts/other-competitions-hidden-load.png)
![Club Downfall](Charts/post25-club-downfall-trajectories.png)
![Next-Wave Teenagers](Charts/next-wave-teenagers-danger-zone.png)
![Methodology & Caveats](Charts/slide8-what-this-does-not-show.png)
