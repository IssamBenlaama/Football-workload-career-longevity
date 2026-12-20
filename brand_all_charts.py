"""Stamp a crisp LinkedIn [in] + Issam Benlaama signature footer onto all chart PNGs,
sync unique PNGs to site/charts/, and rebuild Charts/LinkedIn_Workload_Carousel.pdf.

Idempotent: checks PNG metadata AuthorBrand == 'Issam Benlaama' so running twice
never double-stamps a chart.
"""

from pathlib import Path
import hashlib
import shutil

import matplotlib
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

import build_linkedin_carousel


BASE = Path(__file__).resolve().parent
CHARTS = BASE / "Charts"
SITE_CHARTS = BASE / "site" / "charts"
SITE_ASSETS = BASE / "site" / "assets"

FOOTER_BG = (11, 17, 30)       # #0b111e
BORDER_COL = (37, 52, 77)      # #25344d
LINKEDIN_BLUE = (10, 102, 194) # #0a66c2
WHITE = (245, 247, 251)        # #f5f7fb
MUTED = (154, 167, 184)        # #9aa7b8
BRAND_TAG = "Issam Benlaama"


def load_fonts(footer_h: int):
    fdir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    bold_path = fdir / "DejaVuSans-Bold.ttf"
    reg_path = fdir / "DejaVuSans.ttf"
    name_size = max(16, int(footer_h * 0.40))
    icon_size = max(14, int(footer_h * 0.36))
    src_size = max(13, int(footer_h * 0.32))
    return (
        ImageFont.truetype(str(bold_path), name_size),
        ImageFont.truetype(str(bold_path), icon_size),
        ImageFont.truetype(str(reg_path), src_size),
    )


def stamp_image(path: Path) -> bool:
    with Image.open(path) as im:
        if im.info.get("AuthorBrand") == BRAND_TAG:
            return False
        rgb = im.convert("RGB")
        w, h = rgb.size

    footer_h = max(48, int(round(w * 0.022)))
    canvas = Image.new("RGB", (w, h + footer_h), FOOTER_BG)
    canvas.paste(rgb, (0, 0))

    draw = ImageDraw.Draw(canvas)
    # Subtle top divider line
    draw.line([(0, h), (w, h)], fill=BORDER_COL, width=2)

    font_name, font_icon, font_src = load_fonts(footer_h)
    pad_x = max(24, int(w * 0.025))
    cy = h + footer_h // 2

    # LinkedIn rounded square icon [in]
    box_s = int(footer_h * 0.58)
    bx0 = pad_x
    by0 = cy - box_s // 2
    bx1 = bx0 + box_s
    by1 = by0 + box_s
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=max(4, box_s // 5), fill=LINKEDIN_BLUE)

    ibbox = draw.textbbox((0, 0), "in", font=font_icon)
    iw = ibbox[2] - ibbox[0]
    ih = ibbox[3] - ibbox[1]
    draw.text(
        (bx0 + (box_s - iw) / 2 - ibbox[0], by0 + (box_s - ih) / 2 - ibbox[1]),
        "in", font=font_icon, fill=(255, 255, 255),
    )

    # Name next to LinkedIn badge
    tx = bx1 + max(10, int(footer_h * 0.25))
    nbbox = draw.textbbox((0, 0), BRAND_TAG, font=font_name)
    nh = nbbox[3] - nbbox[1]
    draw.text(
        (tx, cy - nh / 2 - nbbox[1]),
        BRAND_TAG, font=font_name, fill=WHITE,
    )

    # Right-aligned dataset tag
    right_txt = "FBref (1999–2026) · Transfermarkt · Selected Top Clubs (MF + FW)"
    rbbox = draw.textbbox((0, 0), right_txt, font=font_src)
    rw = rbbox[2] - rbbox[0]
    rh = rbbox[3] - rbbox[1]
    if tx + (nbbox[2] - nbbox[0]) + rw + 40 < w:
        draw.text(
            (w - pad_x - rw - rbbox[0], cy - rh / 2 - rbbox[1]),
            right_txt, font=font_src, fill=MUTED,
        )

    meta = PngImagePlugin.PngInfo()
    meta.add_text("AuthorBrand", BRAND_TAG)
    canvas.save(path, format="PNG", pnginfo=meta, optimize=True)
    return True


def main():
    stamped = 0
    for p in sorted(CHARTS.glob("*.png")):
        if stamp_image(p):
            stamped += 1
    print(f"Stamped {stamped} chart(s) in {CHARTS}")

    # Sync unique PNGs to site/charts/
    SITE_CHARTS.mkdir(parents=True, exist_ok=True)
    seen = set()
    synced = 0
    for p in sorted(CHARTS.glob("*.png")):
        if p.name == "project-cover-banner.png":
            continue
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        shutil.copy2(p, SITE_CHARTS / p.name)
        synced += 1
    print(f"Synced {synced} unique charts to {SITE_CHARTS}")

    # Rebuild LinkedIn PDF Carousel with branded charts and copy to site/assets/
    build_linkedin_carousel.main()
    SITE_ASSETS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CHARTS / "LinkedIn_Workload_Carousel.pdf", SITE_ASSETS / "LinkedIn_Workload_Carousel.pdf")
    print(f"Updated {SITE_ASSETS / 'LinkedIn_Workload_Carousel.pdf'}")


if __name__ == "__main__":
    main()
