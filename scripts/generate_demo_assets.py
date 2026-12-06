"""Generate synthetic sample ID card images for IDeve testing and demonstration.

All generated card images are 100% synthetic demo assets matching `data/demo_registry.csv`.
To seed the Supabase PostgreSQL database with the matching records, run:
    python scripts/seed_supabase.py

Run from project root:
    python scripts/generate_demo_assets.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ideve.config import DEFAULT_CONFIG


def _load_font(
    size: int,
    bold: bool = False,
    mono: bool = False,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if mono:
        candidates = [
            "C:/Windows/Fonts/consolab.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        ]
    elif bold:
        candidates = [
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    else:
        candidates = [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for font_path in candidates:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default()


def _draw_crest_logo(draw: ImageDraw.ImageDraw, cx: int, cy: int) -> None:
    """Draw a crisp synthetic institutional shield emblem in the header."""
    shield = [
        (cx - 38, cy - 36),
        (cx + 38, cy - 36),
        (cx + 38, cy + 4),
        (cx, cy + 42),
        (cx - 38, cy + 4),
    ]
    draw.polygon(shield, fill=(212, 168, 67), outline=(250, 240, 210), width=3)
    inner = [
        (cx - 28, cy - 26),
        (cx + 28, cy - 26),
        (cx + 28, cy + 1),
        (cx, cy + 30),
        (cx - 28, cy + 1),
    ]
    draw.polygon(inner, fill=(22, 48, 86))
    # Stylized geometric book/star lines inside crest
    draw.line([(cx - 16, cy - 6), (cx, cy + 8), (cx + 16, cy - 6)], fill=(212, 168, 67), width=4)
    draw.ellipse((cx - 7, cy - 20, cx + 7, cy - 6), fill=(242, 208, 118))


def _draw_synthetic_portrait(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    accent_color: tuple[int, int, int],
    bg_color: tuple[int, int, int],
) -> None:
    """Draw a clean, non-biometric synthetic avatar illustration inside the portrait box."""
    x1, y1, x2, y2 = box
    draw.rounded_rectangle(box, radius=12, fill=bg_color, outline=(180, 192, 210), width=3)

    # Subtle vertical-clipped backdrop lines strictly inside the portrait box
    for offset in range(18, (x2 - x1) - 18, 22):
        draw.line(
            [(x1 + offset, y1 + 8), (x1 + offset, y2 - 8)],
            fill=(bg_color[0] - 8, bg_color[1] - 8, bg_color[2] - 6),
            width=2,
        )

    cx = (x1 + x2) // 2
    head_cy = y1 + int((y2 - y1) * 0.36)
    head_r = int((x2 - x1) * 0.21)

    # Shoulders / blazer silhouette
    shoulder_box = (
        cx - int((x2 - x1) * 0.38),
        y1 + int((y2 - y1) * 0.57),
        cx + int((x2 - x1) * 0.38),
        y2 + 45,
    )
    draw.pieslice(shoulder_box, start=180, end=360, fill=accent_color, outline=(30, 45, 70), width=2)
    # Shirt collar V
    collar = [
        (cx - 22, y1 + int((y2 - y1) * 0.59)),
        (cx + 22, y1 + int((y2 - y1) * 0.59)),
        (cx, y1 + int((y2 - y1) * 0.74)),
    ]
    draw.polygon(collar, fill=(240, 244, 250))

    # Neck & head
    draw.rectangle((cx - 16, head_cy + head_r - 6, cx + 16, head_cy + head_r + 22), fill=(216, 178, 148))
    draw.ellipse(
        (cx - head_r, head_cy - head_r, cx + head_r, head_cy + head_r),
        fill=(226, 188, 158),
        outline=(150, 118, 94),
        width=2,
    )
    # Hair arc
    draw.pieslice(
        (cx - head_r - 2, head_cy - head_r - 4, cx + head_r + 2, head_cy + head_r - 8),
        start=185,
        end=355,
        fill=(42, 38, 44),
    )

    # Re-draw clean inner border to clip edges neatly
    draw.rounded_rectangle(box, radius=12, outline=(130, 148, 175), width=3)


def render_campus_id_card(
    student_id: str,
    full_name: str,
    department: str,
    institution: str,
    valid_until: str,
    role_badge: str = "STUDENT",
    header_color: tuple[int, int, int] = (22, 48, 86),
    avatar_accent: tuple[int, int, int] = (38, 76, 128),
    avatar_bg: tuple[int, int, int] = (222, 231, 242),
) -> Image.Image:
    """Render a crisp 1000x630 synthetic horizontal campus ID card."""
    width, height = 1000, 630
    # Off-white card stock prevents false pure-255 glare triggers
    img = Image.new("RGB", (width, height), color=(244, 246, 250))
    draw = ImageDraw.Draw(img)

    # Outer subtle card border
    draw.rectangle((0, 0, width - 1, height - 1), outline=(170, 182, 198), width=4)

    # Top institutional header banner (y: 0..146)
    draw.rectangle((2, 2, width - 3, 142), fill=header_color)
    draw.rectangle((2, 142, width - 3, 151), fill=(212, 168, 67))  # Gold accent bar

    # Crest logo on left of header
    _draw_crest_logo(draw, cx=92, cy=72)

    # Header titles
    font_inst = _load_font(31, bold=True)
    font_sub = _load_font(18, bold=False)
    font_label = _load_font(21, bold=True)
    font_id_value = _load_font(30, bold=True)
    font_value = _load_font(29, bold=True)
    font_value_sm = _load_font(25, bold=False)
    font_badge = _load_font(20, bold=True)
    font_footer = _load_font(15, bold=False)

    draw.text((160, 34), institution.upper(), fill=(248, 250, 252), font=font_inst)
    draw.text(
        (162, 84),
        "CAMPUS IDENTITY CARD  |  SYNTHETIC DEMO DATA",
        fill=(218, 228, 242),
        font=font_sub,
    )

    # Left portrait box + role badge
    portrait_box = (48, 184, 306, 486)
    _draw_synthetic_portrait(draw, portrait_box, accent_color=avatar_accent, bg_color=avatar_bg)

    badge_box = (48, 502, 306, 546)
    draw.rounded_rectangle(badge_box, radius=8, fill=header_color)
    bbox_b = draw.textbbox((0, 0), role_badge, font=font_badge)
    bw = bbox_b[2] - bbox_b[0]
    draw.text((48 + (258 - bw) // 2, 511), role_badge, fill=(248, 250, 252), font=font_badge)

    # Right structured fields (clear spacing for accurate EasyOCR line grouping)
    x_label = 348
    x_val = 515
    rows = [
        ("ID No:", student_id, font_id_value, (16, 42, 82)),
        ("Name:", full_name, font_value, (18, 24, 36)),
        ("Department:", department, font_value_sm, (32, 42, 58)),
        ("Valid Until:", valid_until, font_value_sm, (32, 42, 58)),
    ]

    y = 198
    for label, val, val_font, val_color in rows:
        draw.text((x_label, y + 4), label, fill=(84, 98, 118), font=font_label)
        draw.text((x_val, y), val, fill=val_color, font=val_font)
        # Subtle divider line beneath each field
        draw.line([(x_label, y + 52), (952, y + 52)], fill=(218, 224, 234), width=2)
        y += 82

    # Decorative micro-barcode strip on bottom-right (non-text visual cue)
    bx = 735
    bar_widths = [3, 2, 5, 2, 3, 4, 2, 2, 5, 3, 2, 4, 2, 3, 5, 2, 3, 2, 4, 3, 2, 5]
    for idx, bw_px in enumerate(bar_widths):
        if idx % 2 == 0:
            draw.rectangle((bx, 514, bx + bw_px, 554), fill=(48, 58, 74))
        bx += bw_px + 4

    # Footer strip
    draw.rectangle((2, 578, width - 3, height - 3), fill=(230, 235, 244))
    draw.text(
        (48, 594),
        "IDeve Prototype Sample  •  Synthetic Record  •  Not Valid for Real Access",
        fill=(72, 86, 108),
        font=font_footer,
    )

    return img


def make_degraded_blur_glare(card: Image.Image) -> Image.Image:
    """Create a heavily blurred & glare-affected copy for Scenario 6 (SUSPICIOUS)."""
    blurred = card.filter(ImageFilter.GaussianBlur(radius=6.5))
    arr = np.asarray(blurred, dtype=np.float32)
    h, w = arr.shape[:2]

    # Add realistic bright specular glare hotspot across upper-right region
    yy, xx = np.mgrid[0:h, 0:w]
    dist_sq = ((xx - w * 0.62) / (w * 0.28)) ** 2 + ((yy - h * 0.38) / (h * 0.30)) ** 2
    glare = np.exp(-dist_sq * 1.4) * 235.0
    arr = np.clip(arr + glare[:, :, None], 0, 255).astype(np.uint8)

    # Slight downscale & upscale to simulate low-res phone capture
    small = cv2.resize(arr, (420, 265), interpolation=cv2.INTER_AREA)
    restored = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return Image.fromarray(restored)


def generate_all() -> None:
    samples_dir = DEFAULT_CONFIG.default_samples_dir
    samples_dir.mkdir(parents=True, exist_ok=True)

    # 1. Scenario 1 – GENUINE (valid active record STU-001, crisp image, matching template)
    genuine_card = render_campus_id_card(
        student_id="STU-001",
        full_name="Aarav Menon",
        department="Information Technology",
        institution="Crestview Institute of Technology",
        valid_until="2027-08-31",
        role_badge="STUDENT",
        avatar_accent=(34, 78, 130),
    )
    genuine_card.save(samples_dir / "genuine_STU001.png")

    # 2. Scenario 2 – SUSPICIOUS (ID absent from authorised demo database)
    unknown_card = render_campus_id_card(
        student_id="STU-999",
        full_name="Riya Sen",
        department="Applied Physics",
        institution="Crestview Institute of Technology",
        valid_until="2027-08-31",
        role_badge="STUDENT",
        avatar_accent=(62, 92, 118),
    )
    unknown_card.save(samples_dir / "suspicious_unknown_STU999.png")

    # 3. Scenario 3 – FAKE (High-confidence ID-to-person contradiction against STU-002)
    # STU-002 in demo_registry.csv belongs to "Diya Kapoor" (Computer Science)
    conflict_card = render_campus_id_card(
        student_id="STU-002",
        full_name="Kabir Malhotra",
        department="Mechanical Engineering",
        institution="Crestview Institute of Technology",
        valid_until="2027-08-31",
        role_badge="STUDENT",
        avatar_accent=(98, 52, 62),
    )
    conflict_card.save(samples_dir / "fake_conflict_STU002.png")

    # 4. Extra Demo – FAKE (Revoked record STU-004)
    revoked_card = render_campus_id_card(
        student_id="STU-004",
        full_name="Neha Deshmukh",
        department="Electrical Engineering",
        institution="Crestview Institute of Technology",
        valid_until="2027-08-31",
        role_badge="STUDENT",
        avatar_accent=(112, 62, 54),
    )
    revoked_card.save(samples_dir / "fake_revoked_STU004.png")

    # 5. Extra Demo – SUSPICIOUS (Expired record STU-005 — never FAKE solely for expiry)
    expired_card = render_campus_id_card(
        student_id="STU-005",
        full_name="Siddharth Rao",
        department="Mechanical Engineering",
        institution="Crestview Institute of Technology",
        valid_until="2025-06-30",
        role_badge="STUDENT",
        avatar_accent=(64, 82, 98),
    )
    expired_card.save(samples_dir / "suspicious_expired_STU005.png")

    # 6. Extra Demo – SUSPICIOUS (Heavily blurred & glared valid card — never FAKE for quality)
    blurry_card = make_degraded_blur_glare(genuine_card)
    blurry_card.save(samples_dir / "suspicious_blurry_STU001.png")

    # 7. Extra Demo – GENUINE (Leading-zero ID preservation test: 00412)
    leading_zero_card = render_campus_id_card(
        student_id="00412",
        full_name="Rohan Kulkarni",
        department="Mechanical Engineering",
        institution="Crestview Institute of Technology",
        valid_until="2027-06-30",
        role_badge="STUDENT",
        avatar_accent=(44, 88, 92),
    )
    leading_zero_card.save(samples_dir / "genuine_leading_zero_00412.png")

    print(f"Generated 7 synthetic demo ID cards in: {samples_dir}")
    print("To seed matching records into Supabase PostgreSQL, run: python scripts/seed_supabase.py")


if __name__ == "__main__":
    generate_all()
