"""Build Charts/slide8-what-this-does-not-show.png — Slide 8 Limitations & Caveats card."""

from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import brand_all_charts


BASE = Path(__file__).resolve().parent
OUT = BASE / "Charts"
OUT.mkdir(exist_ok=True)

BG = "#101827"
CARD_BG = "#141f33"
BORDER = "#263449"
WHITE = "#f5f7fb"
MUTED = "#9ba8b8"
GOLD = "#ffd166"
CYAN = "#45c4d2"
CORAL = "#f28a67"
BLUE = "#71a7ff"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
})


def main():
    fig = plt.figure(figsize=(16, 8.6), dpi=180)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header
    ax.text(0.05, 0.945, "METHODOLOGY & HONEST CAVEATS", color=GOLD,
            fontsize=10.5, fontweight="bold", ha="left", va="top")
    ax.text(0.05, 0.905, "What This Study Does NOT Show", color=WHITE,
            fontsize=24, fontweight="bold", ha="left", va="top")
    ax.text(0.05, 0.840, "Strong sports analytics names its blind spots before drawing conclusions.",
            color=MUTED, fontsize=11.5, ha="left", va="top")

    cards = [
        (
            0.05, 0.48, 0.435, 0.30, CORAL, "1. OBSERVATIONAL, NOT CAUSAL PROOF",
            "Even after holding peak value, total U26 minutes, debut age & birth year constant (R² = 0.31–0.32), football is not 1 + 1 = 2.",
            "Tactics, genetics, coaching, role changes & off-pitch context still shape every career. Findings show historical associations, not deterministic fate.",
        ),
        (
            0.515, 0.48, 0.435, 0.30, GOLD, "2. IN-MATCH PROXY, NOT MEDICAL LOGS",
            "Transfermarkt game_events records in-match injury substitutions (2012+), not full club medical files.",
            "It misses training-ground injuries, post-match scans & players who play through knocks—and raw exit counts depend partly on minutes played (exposure).",
        ),
        (
            0.05, 0.145, 0.435, 0.30, CYAN, "3. CONSERVATIVE MINUTE TOTALS",
            "DuckDB appearances omits Nations League, WC/Euro qualifiers, friendlies, youth caps & EFL Cup.",
            "Example: Bukayo Saka logs 22.3k min in our all-comp table vs. ~28.4k full career club + country minutes. Real mileage is higher than shown.",
        ),
        (
            0.515, 0.145, 0.435, 0.30, BLUE, "4. STRICT SCOPE & SMALL SUBGROUPS",
            "Cohort is filtered strictly to 26 Selected Top Clubs (MF + FW only; GK & DF excluded).",
            "In the 2×2 survival split, the Heavy + ≥5 U26 injury subgroup is small (n = 15 vs. n = 41). Historical rates describe past cohorts—not individual predictions.",
        ),
    ]

    for x, y, w, h, col, tag, lead, body in cards:
        # Card panel
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.008",
            facecolor=CARD_BG, edgecolor=BORDER, linewidth=1.4, zorder=1,
        ))
        # Left accent bar inside card
        ax.add_patch(FancyBboxPatch(
            (x + 0.012, y + 0.025), 0.004, h - 0.050, boxstyle="round,pad=0.001",
            facecolor=col, edgecolor="none", zorder=2,
        ))
        # Pill tag
        ax.text(x + 0.028, y + h - 0.032, tag, color=col,
                fontsize=10.5, fontweight="bold", ha="left", va="top", zorder=3)

        lead_wrapped = textwrap.fill(lead, width=54)
        body_wrapped = textwrap.fill(body, width=58)

        ax.text(x + 0.028, y + h - 0.082, lead_wrapped, color=WHITE,
                fontsize=11.0, fontweight="bold", ha="left", va="top", linespacing=1.35, zorder=3)
        ax.text(x + 0.028, y + h - 0.190, body_wrapped, color=MUTED,
                fontsize=10.0, ha="left", va="top", linespacing=1.40, zorder=3)

    # Bottom takeaway strip
    ax.add_patch(FancyBboxPatch(
        (0.05, 0.040), 0.90, 0.068, boxstyle="round,pad=0.006",
        facecolor="#172338", edgecolor=GOLD, linewidth=1.0, alpha=0.95, zorder=1,
    ))
    ax.text(
        0.070, 0.074,
        "Bottom line:  Data cannot predict any single player's future — but ignoring early mileage makes us judge late-20s declines too harshly.",
        color=WHITE, fontsize=11.0, fontweight="bold", ha="left", va="center", zorder=2,
    )

    out_path = OUT / "slide8-what-this-does-not-show.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    brand_all_charts.stamp_image(out_path)
    print(f"Saved and branded {out_path}")


if __name__ == "__main__":
    main()
