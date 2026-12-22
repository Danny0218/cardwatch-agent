"""On-demand synthetic graded-card slab PNG generator shared by tests and offline eval."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from cardwatch.config.settings import PROJECT_ROOT

DEFAULT_FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures"

SYNTHETIC_SLAB_SPECS: list[tuple[str, str, str, str, str]] = [
    (
        "card_L101_psa10_wemby.png",
        "PSA GEM MT 10",
        "2023 PANINI PRIZM SILVER",
        "VICTOR WEMBANYAMA #136",
        "CERT #88001010",
    ),
    (
        "card_L202_psa10_wemby_auto.png",
        "PSA GEM MT 10",
        "2023 PANINI PRIZM SILVER AUTO",
        "VICTOR WEMBANYAMA #136",
        "CERT #88002020",
    ),
    (
        "card_L404_psa10_chet.png",
        "PSA GEM MT 10",
        "2023 PANINI PRIZM SILVER",
        "CHET HOLMGREN #240",
        "CERT #88004040",
    ),
    (
        "card_L505_psa9_mismatch.png",
        "PSA MINT 9",
        "2023 PANINI PRIZM SILVER",
        "VICTOR WEMBANYAMA #136",
        "CERT #88005050",
    ),
    (
        "card_L606_psa10_charizard.png",
        "PSA GEM MT 10",
        "2023 POKEMON 151 SIR",
        "CHARIZARD EX #199",
        "CERT #88006060",
    ),
]


def ensure_synthetic_card_images(
    target_dir: Path = DEFAULT_FIXTURES_DIR,
    *,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Generate clean, readable synthetic graded-card slab PNGs if missing (or when overwrite=True)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    created: dict[str, Path] = {}
    for filename, grade_banner, set_line, subject_line, cert_line in SYNTHETIC_SLAB_SPECS:
        img_path = target_dir / filename
        if img_path.is_file() and not overwrite:
            created[filename] = img_path
            continue

        img = Image.new("RGB", (600, 840), color=(240, 242, 245))
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 20, 580, 820], outline=(40, 48, 60), width=6)
        draw.rectangle([40, 40, 560, 220], fill=(255, 255, 255), outline=(190, 30, 45), width=6)

        try:
            font_lg = ImageFont.load_default(size=36)
            font_md = ImageFont.load_default(size=24)
            font_sm = ImageFont.load_default(size=20)
        except TypeError:
            font_lg = font_md = font_sm = None

        draw.text((65, 58), grade_banner, fill=(190, 20, 35), font=font_lg)
        draw.text((65, 118), set_line, fill=(20, 25, 35), font=font_md)
        draw.text((65, 155), subject_line, fill=(20, 25, 35), font=font_md)
        draw.text((65, 190), cert_line, fill=(90, 95, 105), font=font_sm)

        draw.rectangle([60, 260, 540, 780], fill=(28, 42, 68), outline=(210, 180, 90), width=5)
        draw.text((95, 440), subject_line, fill=(255, 255, 255), font=font_md)
        draw.text((95, 490), set_line, fill=(210, 225, 245), font=font_sm)
        draw.text((95, 540), f"SLAB LABEL: {grade_banner}", fill=(255, 220, 110), font=font_md)

        img.save(img_path, format="PNG")
        created[filename] = img_path
    return created
