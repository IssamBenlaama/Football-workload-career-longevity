"""Build a 10-slide 16:9 LinkedIn PDF Carousel (Cover + 9 curated slides)."""

from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
from PIL import Image


BASE = Path(__file__).resolve().parent
OUT = BASE / "Charts"
SITE_ASSETS = BASE / "site" / "assets"
PDF_PATH = OUT / "LinkedIn_Workload_Carousel.pdf"

BG = "#101827"
PANEL = "#162235"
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
    "savefig.facecolor": BG,
})

SLIDES = [
    (
        "saka-and-pl-stars-injury-toll.png",
        "SLIDE 2 OF 10  |  THE LIVE CASE STUDY",
        "Saka stacked 20 injury exits across 85%–93% seasons (27 total, ~12.1 / 10k min)",
    ),
    (
        "other-competitions-hidden-load.png",
        "SLIDE 3 OF 10  |  THE HIDDEN LOAD",
        "UCL, cups & tournaments add +20% to +35% extra minutes missed by league tables",
    ),
    (
        "post25-playing-intensity-erosion.png",
        "SLIDE 4 OF 10  |  THE AGE-26 DROP",
        "High-load (15k+ U26) players drop -10.9 pp in minute share right at age 26",
    ),
    (
        "post25-ironmen-vs-early-retirements.png",
        "SLIDE 5 OF 10  |  IRONMEN VS. EARLY EXITS",
        "Messi & Ronaldo endured past 38—while 14 of the top 35 faded or exited by ≤31",
    ),
    (
        "control-group-survival-and-tail-risk.png",
        "SLIDE 6 OF 10  |  THE SURVIVAL SPLIT (n=41 vs. n=15)",
        "Among 11k+ U26 stars, ≥5 U26 injury exits cut age-30 regular survival from 59% → 33%",
    ),
    (
        "talent-controlled-regression-proof.png",
        "SLIDE 7 OF 10  |  TALENT-CONTROLLED REGRESSION (n=309 / 242)",
        "Holding talent & U26 total fixed: U21 load, early debuts & injuries drive 26–29 decline",
    ),
    (
        "career-length-and-peak-age-by-load.png",
        "SLIDE 8 OF 10  |  DEBUT AGE & PRIME SPAN",
        "Earlier Top-Club debuts peak sooner and early injury exits trim regular runways",
    ),
    (
        "slide8-what-this-does-not-show.png",
        "SLIDE 9 OF 10  |  METHODOLOGY & LIMITATIONS",
        "Observational scope, in-match injury proxy, missing national caps & small subgroups",
    ),
    (
        "next-wave-teenagers-danger-zone.png",
        "SLIDE 10 OF 10  |  THE NEXT WAVE & OPEN QUESTION",
        "5 of the top 7 all-time U19s are active now—how should clubs manage teenage load?",
    ),
]


def add_cover_slide(pdf: PdfPages):
    fig = plt.figure(figsize=(16, 9), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(BG)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.06, 0.88), 0.22, 0.04, boxstyle="round,pad=0.005",
                                facecolor=GOLD, edgecolor="none"))
    ax.text(0.17, 0.90, "THE MILEAGE TAX  ·  1999–2026", color=BG, fontsize=11,
            fontweight="bold", ha="center", va="center")

    ax.text(0.06, 0.80, "Does Playing Too Much Before 26\nShorten Elite Football Careers?",
            color=WHITE, fontsize=34, fontweight="bold", ha="left", va="top", linespacing=1.2)
    ax.text(0.06, 0.60,
            "27 seasons (1999/00 – 2025/26) across Europe's Top-5 leagues  |  26 Selected Top Clubs only\n"
            "Attackers & midfielders (GK & DF excluded) matched to Transfermarkt valuations & injury exits",
            color=MUTED, fontsize=14, ha="left", va="top", linespacing=1.5)

    cards = [
        ("1,614", "Top-Club MF/FW Cohort", "Matched from 72,978 FBref\nrows across 27 seasons", CYAN),
        ("-339m", "Per +1k U21 Minutes", "Teenage load penalty at 26–29\n(talent & U26 total fixed)", GOLD),
        ("59% → 33%", "Age-30 Survival Split", "Heavy U26 w/ <5 vs. ≥5\nU26 inj exits (n=41 vs. 15)", CORAL),
        ("+28.1%", "Hidden Non-League Load", "Extra UCL & cup minutes\nmissed by league tables", RED),
    ]
    xs = [0.06, 0.29, 0.52, 0.75]
    for x, (big, title, sub, col) in zip(xs, cards):
        ax.add_patch(FancyBboxPatch((x, 0.16), 0.19, 0.30, boxstyle="round,pad=0.015",
                                    facecolor=PANEL, edgecolor=GRID, linewidth=1.5))
        ax.text(x + 0.015, 0.41, big, color=col, fontsize=23, fontweight="bold", ha="left", va="top")
        ax.text(x + 0.015, 0.31, title, color=WHITE, fontsize=12.2, fontweight="bold", ha="left", va="top")
        ax.text(x + 0.015, 0.25, sub, color=MUTED, fontsize=10.3, ha="left", va="top", linespacing=1.4)

    ax.text(0.06, 0.06, "Swipe through the 10-slide study  →   |   Issam Benlaama  ·  FBref (1999–2026) & Transfermarkt",
            color=GOLD, fontsize=12, fontweight="bold", ha="left", va="center")

    pdf.savefig(fig, facecolor=BG)
    plt.close(fig)


def add_chart_slide(pdf: PdfPages, filename: str, kicker: str, headline: str):
    fig = plt.figure(figsize=(16, 9), dpi=150)
    ax_bg = fig.add_axes([0, 0, 1, 1])
    ax_bg.set_facecolor(BG)
    ax_bg.axis("off")

    ax_bg.text(0.03, 0.965, kicker, color=GOLD, fontsize=10.5, fontweight="bold", ha="left", va="top")
    ax_bg.text(0.03, 0.935, headline, color=WHITE, fontsize=16.5, fontweight="bold", ha="left", va="top")

    img = Image.open(OUT / filename)
    ax_img = fig.add_axes([0.02, 0.02, 0.96, 0.87])
    ax_img.imshow(img)
    ax_img.axis("off")

    pdf.savefig(fig, facecolor=BG)
    plt.close(fig)


def main():
    with PdfPages(PDF_PATH) as pdf:
        add_cover_slide(pdf)
        for fname, kicker, headline in SLIDES:
            add_chart_slide(pdf, fname, kicker, headline)
    SITE_ASSETS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PDF_PATH, SITE_ASSETS / PDF_PATH.name)
    print(f"Saved {PDF_PATH} and synced to {SITE_ASSETS / PDF_PATH.name}")


if __name__ == "__main__":
    main()
