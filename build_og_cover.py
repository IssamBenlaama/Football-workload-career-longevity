"""Generate football-styled project covers:
1. site/assets/og-cover.png (1200x630 for Netlify Open Graph / link previews)
2. Charts/project-cover-banner.png (1200x1200 1:1 square for LinkedIn & Facebook feeds so it renders fully uncropped without clicking)
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin


BASE = Path(__file__).resolve().parent
SITE_ASSETS = BASE / "site" / "assets"
SITE_ASSETS.mkdir(parents=True, exist_ok=True)
CHARTS = BASE / "Charts"
CHARTS.mkdir(parents=True, exist_ok=True)

BG = "#0b111e"
PITCH_BG = "#0e1a28"
PITCH_LINE = "#21384d"
PANEL = "#121e31"
PANEL_ALT = "#16243a"
BORDER = "#283c59"
WHITE = "#f5f7fb"
MUTED = "#9ba8b8"
GOLD = "#ffd166"
CYAN = "#45c4d2"
CORAL = "#f28a67"
MINT = "#55c6a9"
RED = "#ef6461"
LINKEDIN_BLUE = (10, 102, 194)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
})


def draw_pitch_lines(ax, alpha=0.45, lw=1.4):
    """Draw subtle tactical football pitch chalk lines across axes [0..1, 0..1]."""
    col = PITCH_LINE
    # Outer touchline & goal lines
    ax.add_patch(Rectangle((0.03, 0.04), 0.94, 0.92, fill=False, edgecolor=col, lw=lw, alpha=alpha, zorder=0))
    # Halfway line + center circle + spot
    ax.plot([0.03, 0.97], [0.50, 0.50], color=col, lw=lw, alpha=alpha, zorder=0)
    ax.add_patch(Circle((0.50, 0.50), 0.11, fill=False, edgecolor=col, lw=lw, alpha=alpha, zorder=0))
    ax.add_patch(Circle((0.50, 0.50), 0.006, facecolor=col, edgecolor="none", alpha=alpha, zorder=0))
    # Top & bottom penalty boxes + 6-yard boxes + penalty arcs
    ax.add_patch(Rectangle((0.26, 0.80), 0.48, 0.16, fill=False, edgecolor=col, lw=lw, alpha=alpha, zorder=0))
    ax.add_patch(Rectangle((0.38, 0.90), 0.24, 0.06, fill=False, edgecolor=col, lw=lw, alpha=alpha, zorder=0))
    ax.add_patch(Arc((0.50, 0.84), 0.18, 0.12, angle=0, theta1=215, theta2=325, edgecolor=col, lw=lw, alpha=alpha, zorder=0))

    ax.add_patch(Rectangle((0.26, 0.04), 0.48, 0.16, fill=False, edgecolor=col, lw=lw, alpha=alpha, zorder=0))
    ax.add_patch(Rectangle((0.38, 0.04), 0.24, 0.06, fill=False, edgecolor=col, lw=lw, alpha=alpha, zorder=0))
    ax.add_patch(Arc((0.50, 0.16), 0.18, 0.12, angle=0, theta1=35, theta2=145, edgecolor=col, lw=lw, alpha=alpha, zorder=0))


def stamp_footer_exact_size(path: Path, right_txt: str):
    """Add LinkedIn [in] + Issam Benlaama footer inside bottom 54px while preserving exact dimensions & AuthorBrand."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size

    footer_h = 56
    draw = ImageDraw.Draw(rgb)
    y0 = h - footer_h
    draw.rectangle([0, y0, w, h], fill=(11, 17, 30))
    draw.line([(0, y0), (w, y0)], fill=(37, 52, 77), width=2)

    fdir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    font_name = ImageFont.truetype(str(fdir / "DejaVuSans-Bold.ttf"), 20)
    font_icon = ImageFont.truetype(str(fdir / "DejaVuSans-Bold.ttf"), 18)
    font_src = ImageFont.truetype(str(fdir / "DejaVuSans.ttf"), 16)

    pad_x = 36
    cy = y0 + footer_h // 2
    box_s = 32
    bx0, by0 = pad_x, cy - box_s // 2
    bx1, by1 = bx0 + box_s, by0 + box_s
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=6, fill=LINKEDIN_BLUE)

    ibbox = draw.textbbox((0, 0), "in", font=font_icon)
    draw.text(
        (bx0 + (box_s - (ibbox[2] - ibbox[0])) / 2 - ibbox[0],
         by0 + (box_s - (ibbox[3] - ibbox[1])) / 2 - ibbox[1]),
        "in", font=font_icon, fill=(255, 255, 255),
    )

    tx = bx1 + 12
    nbbox = draw.textbbox((0, 0), "Issam Benlaama", font=font_name)
    draw.text((tx, cy - (nbbox[3] - nbbox[1]) / 2 - nbbox[1]), "Issam Benlaama", font=font_name, fill=(245, 247, 251))

    rbbox = draw.textbbox((0, 0), right_txt, font=font_src)
    rw = rbbox[2] - rbbox[0]
    rh = rbbox[3] - rbbox[1]
    draw.text((w - pad_x - rw - rbbox[0], cy - rh / 2 - rbbox[1]), right_txt, font=font_src, fill=(154, 167, 184))

    meta = PngImagePlugin.PngInfo()
    meta.add_text("AuthorBrand", "Issam Benlaama")
    rgb.save(path, format="PNG", pnginfo=meta, optimize=True)


def build_og_cover(heavy: pd.DataFrame, low: pd.DataFrame):
    """Build 1200x630 Open Graph preview image for Netlify / social link unfurls."""
    fig = plt.figure(figsize=(12, 6.3), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    draw_pitch_lines(ax, alpha=0.35, lw=1.2)

    ax_plot = fig.add_axes([0.56, 0.30, 0.40, 0.56])
    ax_plot.set_facecolor(PANEL)
    ax_plot.plot(heavy["age"], heavy["minutes_pct"], color=CORAL, linewidth=3.4, marker="o", markersize=6, label="15k+ U26 min")
    ax_plot.plot(low["age"], low["minutes_pct"], color=CYAN, linewidth=2.4, linestyle="--", alpha=0.85, label="<6k U26 min")
    ax_plot.fill_between(heavy["age"], heavy["minutes_pct"], 20, color=CORAL, alpha=0.10)
    ax_plot.axvline(25.5, color=GOLD, linestyle=":", linewidth=1.6, alpha=0.9)
    ax_plot.text(25.75, 81, "Age 26\n-10.9 pp", color=GOLD, fontsize=9, fontweight="bold", va="top")
    ax_plot.set_xlim(19.8, 32.3)
    ax_plot.set_ylim(20, 86)
    ax_plot.set_xticks([20, 23, 25, 26, 29, 32])
    ax_plot.set_yticks([30, 50, 70])
    ax_plot.set_yticklabels(["30%", "50%", "70%"])
    ax_plot.tick_params(colors=MUTED, labelsize=8.5, length=0, pad=5)
    ax_plot.grid(color=BORDER, linewidth=0.6, alpha=0.7)
    for s in ("top", "right"):
        ax_plot.spines[s].set_visible(False)
    ax_plot.spines["left"].set_color(BORDER)
    ax_plot.spines["bottom"].set_color(BORDER)
    ax_plot.set_title("Share of Club League Minutes by Age (Selected Top Clubs)",
                      loc="left", color=WHITE, fontsize=9.5, fontweight="bold", pad=8)
    ax_plot.legend(frameon=False, labelcolor=WHITE, fontsize=8, loc="lower left")

    ax.add_patch(FancyBboxPatch((0.045, 0.84), 0.36, 0.062, boxstyle="round,pad=0.008",
                                facecolor="#262218", edgecolor=GOLD, linewidth=1.2))
    ax.text(0.225, 0.871, "27 SEASONS · TOP-5 EUROPEAN LEAGUES", color=GOLD,
            fontsize=10, fontweight="bold", ha="center", va="center")

    ax.text(0.045, 0.76, "THE MILEAGE TAX", color=WHITE, fontsize=36, fontweight="bold", ha="left", va="top")
    ax.text(0.045, 0.63,
            "Does Playing Too Much Before 26\nShorten Elite Football Careers?",
            color=GOLD, fontsize=20, fontweight="bold", ha="left", va="top", linespacing=1.25)
    ax.text(0.045, 0.44,
            "72,978 FBref rows (1999–2026) matched to Transfermarkt\nvaluations, injury exits, & all-competition load.\nSelected Top Clubs · Attackers & Midfielders only.",
            color=MUTED, fontsize=11.5, ha="left", va="top", linespacing=1.45)

    cards = [
        ("1,614", "Matched Top-Club MF/FW", CYAN),
        ("-10.9 pp", "Drop Right at Age 26 (15k+)", GOLD),
        ("59% → 33%", "Survival w/ 5+ Inj (n=41 vs 15)", CORAL),
        ("-350m / yr", "Per Younger Debut Yr (n=309)", RED),
    ]
    xs = [0.045, 0.278, 0.511, 0.744]
    for x, (num, desc, col) in zip(xs, cards):
        ax.add_patch(FancyBboxPatch((x, 0.06), 0.21, 0.165, boxstyle="round,pad=0.01",
                                    facecolor=PANEL, edgecolor=BORDER, linewidth=1.2))
        ax.text(x + 0.015, 0.195, num, color=col, fontsize=18, fontweight="bold", ha="left", va="top")
        ax.text(x + 0.015, 0.115, desc, color=WHITE, fontsize=9.2, fontweight="bold", ha="left", va="top")

    out_site = SITE_ASSETS / "og-cover.png"
    fig.savefig(out_site, dpi=100)
    plt.close(fig)
    print(f"Saved {out_site} (1200x630)")


def build_linkedin_square_cover(heavy: pd.DataFrame, low: pd.DataFrame, surv: pd.DataFrame):
    """Build 1200x1200 (1:1 square) footy editorial cover suited for full-frame LinkedIn & Facebook feed display."""
    fig = plt.figure(figsize=(12, 12), dpi=100)  # exact 1200x1200 px
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(PITCH_BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Subtle tactical pitch lines across the canvas
    draw_pitch_lines(ax, alpha=0.55, lw=1.6)

    # Soft vignette panel behind top header for crisp typography contrast
    ax.add_patch(FancyBboxPatch((0.05, 0.68), 0.90, 0.265, boxstyle="round,pad=0.012",
                                facecolor="#0d1726", edgecolor=BORDER, linewidth=1.3, alpha=0.92, zorder=1))

    # Top match-day pill + scope tag
    ax.add_patch(FancyBboxPatch((0.075, 0.878), 0.44, 0.040, boxstyle="round,pad=0.006",
                                facecolor="#262115", edgecolor=GOLD, linewidth=1.2, zorder=2))
    ax.text(0.295, 0.898, "27 SEASONS  ·  TOP-5 EUROPEAN LEAGUES", color=GOLD,
            fontsize=11, fontweight="bold", ha="center", va="center", zorder=3)
    ax.text(0.925, 0.898, "1999/00 – 2025/26  |  MF + FW ONLY", color=CYAN,
            fontsize=10.5, fontweight="bold", ha="right", va="center", zorder=3)

    # Big Title + Question
    ax.text(0.075, 0.848, "THE MILEAGE TAX", color=WHITE, fontsize=42, fontweight="bold", ha="left", va="top", zorder=2)
    ax.text(0.075, 0.776, "Does Playing Too Much Before 26 Shorten Elite Football Careers?",
            color=GOLD, fontsize=19, fontweight="bold", ha="left", va="top", zorder=2)
    ax.text(0.075, 0.728,
            "72,978 FBref rows matched to Transfermarkt valuations, injury exits, & all-comp load across Selected Top Clubs.",
            color=MUTED, fontsize=12.2, ha="left", va="top", zorder=2)

    # Centerpiece dual tactical chart row (2 side-by-side cards inside pitch area)
    # Card L: Age-26 Intensity Drop
    ax_l = fig.add_axes([0.085, 0.315, 0.39, 0.315])
    ax_l.set_facecolor(PANEL)
    ax_l.plot(heavy["age"], heavy["minutes_pct"], color=CORAL, linewidth=3.4, marker="o", markersize=6, label="15k+ U26 min")
    ax_l.plot(low["age"], low["minutes_pct"], color=CYAN, linewidth=2.3, linestyle="--", alpha=0.88, label="<6k U26 min")
    ax_l.fill_between(heavy["age"], heavy["minutes_pct"], 20, color=CORAL, alpha=0.11)
    ax_l.axvline(25.5, color=GOLD, linestyle=":", linewidth=1.6)
    ax_l.text(25.75, 82, "Age 26\n-10.9 pp", color=GOLD, fontsize=9.5, fontweight="bold", va="top")
    ax_l.set_xlim(19.8, 32.3)
    ax_l.set_ylim(20, 87)
    ax_l.set_xticks([20, 23, 25, 26, 29, 32])
    ax_l.set_yticks([30, 50, 70])
    ax_l.set_yticklabels(["30%", "50%", "70%"])
    ax_l.tick_params(colors=MUTED, labelsize=9, length=0, pad=5)
    ax_l.grid(color=BORDER, linewidth=0.6, alpha=0.7)
    for s in ("top", "right"):
        ax_l.spines[s].set_visible(False)
    ax_l.spines["left"].set_color(BORDER)
    ax_l.spines["bottom"].set_color(BORDER)
    ax_l.set_title("1. Playing-Time Share Drop at Age 26", loc="left", color=WHITE, fontsize=11.5, fontweight="bold", pad=10)
    ax_l.legend(frameon=False, labelcolor=WHITE, fontsize=8.8, loc="lower left")

    # Card R: Survival Split (Heavy + <5 inj vs Heavy + >=5 inj)
    h_clean = surv[surv["group"] == "Heavy U26 + <5 Inj Exits"].sort_values("age")
    h_inj = surv[surv["group"] == "Heavy U26 + ≥5 Inj Exits"].sort_values("age")

    ax_r = fig.add_axes([0.555, 0.315, 0.39, 0.315])
    ax_r.set_facecolor(PANEL)
    ax_r.plot(h_clean["age"], h_clean["pct_1500"], color=MINT, linewidth=3.4, marker="o", markersize=6, label="11k+ min, <5 U26 inj")
    ax_r.plot(h_inj["age"], h_inj["pct_1500"], color=RED, linewidth=3.4, marker="s", markersize=6, label="11k+ min, ≥5 U26 inj")
    ax_r.fill_between(h_inj["age"], h_inj["pct_1500"], h_clean["pct_1500"], color=RED, alpha=0.10)
    ax_r.annotate("Age 30 (n=41 vs 15):\n59% vs 33%", xy=(30, 33.3), xytext=(29.8, 12),
                  color=GOLD, fontsize=8.8, fontweight="bold", ha="center",
                  arrowprops={"arrowstyle": "->", "color": GOLD, "lw": 1.2})
    ax_r.set_xlim(25.8, 32.3)
    ax_r.set_ylim(0, 90)
    ax_r.set_xticks([26, 27, 28, 29, 30, 31, 32])
    ax_r.set_yticks([20, 40, 60, 80])
    ax_r.set_yticklabels(["20%", "40%", "60%", "80%"])
    ax_r.tick_params(colors=MUTED, labelsize=9, length=0, pad=5)
    ax_r.grid(color=BORDER, linewidth=0.6, alpha=0.7)
    for s in ("top", "right"):
        ax_r.spines[s].set_visible(False)
    ax_r.spines["left"].set_color(BORDER)
    ax_r.spines["bottom"].set_color(BORDER)
    ax_r.set_title("2. Top-5 Survival When Injury Exits Stack", loc="left", color=WHITE, fontsize=11.5, fontweight="bold", pad=10)
    ax_r.legend(frameon=False, labelcolor=WHITE, fontsize=8.8, loc="upper right")

    # 4 KPI Match-Report Stat Cards across bottom third (above 56px footer)
    cards = [
        ("1,614", "Top-Club MF/FW", "Matched across 27 seasons", CYAN),
        ("-339m", "Per +1k U21 Min", "Teenage load penalty (26–29)", GOLD),
        ("59% → 33%", "Age-30 Survival", "With ≥5 U26 inj (n=41 vs 15)", CORAL),
        ("+28.1%", "Hidden Load", "Extra UCL, Cup & WC/AFCON", RED),
    ]
    xs = [0.055, 0.285, 0.515, 0.745]
    for x, (num, title, sub, col) in zip(xs, cards):
        ax.add_patch(FancyBboxPatch((x, 0.082), 0.20, 0.165, boxstyle="round,pad=0.01",
                                    facecolor=PANEL_ALT, edgecolor=BORDER, linewidth=1.4, zorder=2))
        ax.text(x + 0.015, 0.222, num, color=col, fontsize=24, fontweight="bold", ha="left", va="top", zorder=3)
        ax.text(x + 0.015, 0.155, title, color=WHITE, fontsize=12, fontweight="bold", ha="left", va="top", zorder=3)
        ax.text(x + 0.015, 0.118, sub, color=MUTED, fontsize=9.5, ha="left", va="top", zorder=3)

    out_charts = CHARTS / "project-cover-banner.png"
    fig.savefig(out_charts, dpi=100)
    plt.close(fig)
    stamp_footer_exact_size(out_charts, "FBref (1999–2026) · Transfermarkt · Selected Top Clubs (MF + FW)")
    print(f"Saved {out_charts} (1200x1200)")


def main():
    df = pd.read_csv(CHARTS / "post25_intensity_minutes_pct_by_age.csv")
    heavy = df[df["tier"] == "15k+ min"].sort_values("age")
    low = df[df["tier"] == "<6k min"].sort_values("age")
    surv = pd.read_csv(CHARTS / "control_group_survival_2x2.csv")

    build_og_cover(heavy, low)
    build_linkedin_square_cover(heavy, low, surv)


if __name__ == "__main__":
    main()
