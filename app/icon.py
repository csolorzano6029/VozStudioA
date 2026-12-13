"""Programmatic generator for VozStudio AI's brand application and tray icons."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

WEB_DIR = Path(__file__).resolve().parent / "web"
ICO_PATH = WEB_DIR / "vozstudio.ico"
PNG_PATH = WEB_DIR / "icon.png"

ICO_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def _draw_round_cap_line(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    width: int,
    fill: tuple[int, int, int, int],
) -> None:
    draw.line([p0, p1], fill=fill, width=width)
    r = width / 2.0
    for px, py in (p0, p1):
        draw.ellipse((px - r, py - r, px + r, py + r), fill=fill)


def render_app_icon(size: int = 256) -> Image.Image:
    """Render the VozStudio AI rounded-square gradient microphone icon at `size`x`size`."""
    # 4x supersampling (at least 512 px) for smooth anti-aliased strokes and arcs
    hi = max(512, size * 4)
    margin = hi * 0.04
    box = (margin, margin, hi - margin, hi - margin)
    radius = hi * 0.275

    # 135-degree diagonal gradient matching CSS:
    # linear-gradient(135deg, rgba(56,189,248,0.25), rgba(52,211,153,0.18)) over #121826
    # Top-left: #1d425c (29, 66, 92) -> Bottom-right: #193e3e (25, 62, 62)
    coords = np.linspace(0.0, 1.0, hi, dtype=np.float32)
    t = 0.5 * (coords[:, None] + coords[None, :])  # 0 at top-left, 1 at bottom-right
    c0 = np.array([29.0, 66.0, 92.0], dtype=np.float32)
    c1 = np.array([25.0, 62.0, 62.0], dtype=np.float32)
    rgb = np.clip(c0[None, None, :] * (1.0 - t[:, :, None]) + c1[None, None, :] * t[:, :, None], 0, 255).astype(
        np.uint8
    )
    alpha = np.full((hi, hi, 1), 255, dtype=np.uint8)
    grad_img = Image.fromarray(np.concatenate([rgb, alpha], axis=2), mode="RGBA")

    # Rounded-square alpha mask
    mask = Image.new("L", (hi, hi), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rounded_rectangle(box, radius=radius, fill=255)

    img = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
    img.paste(grad_img, (0, 0), mask)

    draw = ImageDraw.Draw(img)

    # Border matching rgba(56, 189, 248, 0.4) over dark base
    border_w = max(2, round(hi * 0.025))
    draw.rounded_rectangle(box, radius=radius, outline=(46, 125, 163, 255), width=border_w)

    # Center the 24x24 SVG glyph at ~56% of the icon square
    glyph_scale = (hi * 0.56) / 24.0
    ox = (hi - 24.0 * glyph_scale) / 2.0
    oy = (hi - 24.0 * glyph_scale) / 2.0

    def pt(x: float, y: float) -> tuple[float, float]:
        return (ox + x * glyph_scale, oy + y * glyph_scale)

    cyan = (56, 189, 248, 255)
    stroke_w = max(2, round(2.1 * glyph_scale))

    # 1. Hollow capsule: x=9..15, y=2..13, rx=3
    cap_tl = pt(9.0, 2.0)
    cap_br = pt(15.0, 13.0)
    draw.rounded_rectangle(
        (cap_tl[0], cap_tl[1], cap_br[0], cap_br[1]),
        radius=3.0 * glyph_scale,
        outline=cyan,
        width=stroke_w,
    )

    # 2. Semicircular U-arc: center=(12, 10), radius=7 -> bbox x=5..19, y=3..17, angles 0..180
    arc_tl = pt(5.0, 3.0)
    arc_br = pt(19.0, 17.0)
    draw.arc((arc_tl[0], arc_tl[1], arc_br[0], arc_br[1]), start=0, end=180, fill=cyan, width=stroke_w)
    # Pillow draws arc strokes inward from the bbox edges, so stroke centerline sits at +/- (stroke_w/2 - 0.5)
    cap_r = stroke_w / 2.0
    inset = cap_r - 0.5
    left_tip = pt(5.0, 10.0)
    right_tip = pt(19.0, 10.0)
    for ax, ay in ((left_tip[0] + inset, left_tip[1]), (right_tip[0] - inset, right_tip[1])):
        draw.ellipse((ax - cap_r, ay - cap_r, ax + cap_r, ay + cap_r), fill=cyan)

    # 3. Vertical stem: (12, 17) -> (12, 22)
    _draw_round_cap_line(draw, pt(12.0, 17.0), pt(12.0, 22.0), stroke_w, cyan)

    # 4. Horizontal base: (8, 22) -> (16, 22)
    _draw_round_cap_line(draw, pt(8.0, 22.0), pt(16.0, 22.0), stroke_w, cyan)

    return img.resize((size, size), Image.Resampling.LANCZOS)


def ensure_icon_files() -> tuple[Path, Path]:
    """Generate and save multi-resolution vozstudio.ico and 256x256 icon.png."""
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    icon_256 = render_app_icon(256)
    icon_256.save(PNG_PATH, format="PNG")
    icon_256.save(ICO_PATH, format="ICO", sizes=ICO_SIZES)
    return ICO_PATH, PNG_PATH
