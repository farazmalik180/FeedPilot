"""Programmatic SaaS-style infographic & carousel slide renderer built with Pillow.

Produces crisp, typography-safe Canva/Figma-grade editorial diagrams (`4:5` 1080x1350
or `1:1` 1080x1080) with connected workflow node hubs, bold multi-weight headlines,
4-column feature grids, vector icons, and slide-2 step breakdowns.
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import textwrap
from typing import Literal, Optional
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pydantic import BaseModel, Field

ASPECT_PIXEL_SIZES: dict[str, tuple[int, int]] = {
    "4:5": (1080, 1350),
    "1:1": (1080, 1080),
}

THEME_PALETTES: dict[str, dict[str, tuple[int, int, int]]] = {
    "magenta": {
        "accent": (230, 38, 102),
        "accent_soft": (253, 226, 236),
        "accent_mid": (244, 114, 182),
        "ink": (17, 24, 39),
        "muted": (71, 85, 105),
        "bg_inner": (251, 252, 254),
        "bg_outer": (232, 236, 243),
        "divider": (203, 213, 225),
    },
    "indigo": {
        "accent": (79, 70, 229),
        "accent_soft": (224, 231, 255),
        "accent_mid": (129, 140, 248),
        "ink": (15, 23, 42),
        "muted": (71, 85, 105),
        "bg_inner": (250, 251, 255),
        "bg_outer": (231, 235, 246),
        "divider": (203, 213, 225),
    },
    "emerald": {
        "accent": (5, 150, 105),
        "accent_soft": (209, 250, 229),
        "accent_mid": (52, 211, 153),
        "ink": (15, 23, 42),
        "muted": (71, 85, 105),
        "bg_inner": (249, 253, 251),
        "bg_outer": (229, 240, 236),
        "divider": (203, 213, 225),
    },
}


class InfographicNode(BaseModel):
    """Connected app/tool satellite node around the central hub."""

    label: str = Field(..., min_length=2, max_length=16)
    icon: Literal["mail", "chat", "sheet", "brain", "webhook", "code", "database", "cloud"] = "webhook"


class InfographicFeature(BaseModel):
    """Bottom 4-column feature highlight item."""

    icon: Literal["bolt", "puzzle", "brain", "rocket", "shield", "link", "code", "chart"] = "bolt"
    label: str = Field(..., min_length=2, max_length=26)


class InfographicStep(BaseModel):
    """Single step row for Carousel Slide 2 workflow breakdown."""

    title: str = Field(..., min_length=3, max_length=34)
    detail: str = Field(..., min_length=6, max_length=95)


class InfographicSpec(BaseModel):
    """Structured blueprint for a designer-grade SaaS infographic post or carousel."""

    hub_label: str = Field(..., min_length=2, max_length=22)
    nodes: list[InfographicNode] = Field(..., min_length=4, max_length=5)
    headline_top: str = Field(..., min_length=2, max_length=28)
    headline_accent: str = Field(..., min_length=2, max_length=26)
    subtitle: str = Field(..., min_length=8, max_length=120)
    features: list[InfographicFeature] = Field(..., min_length=4, max_length=4)
    cta_pill: str = Field(default="Save for Later", min_length=3, max_length=32)
    accent_theme: Literal["magenta", "indigo", "emerald"] = "magenta"
    steps_title: str = Field(default="How It Works Step-by-Step", min_length=4, max_length=40)
    steps: list[InfographicStep] = Field(default_factory=list)


@lru_cache(maxsize=32)
def _load_ui_font(size: int, bold: bool = True) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = (
        ("arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf")
        if bold
        else ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf")
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fit_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_w: int,
    start_size: int,
    min_size: int = 18,
    bold: bool = True,
) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    sz = start_size
    font = _load_ui_font(sz, bold=bold)
    while sz > min_size:
        font = _load_ui_font(sz, bold=bold)
        tw = draw.textbbox((0, 0), text, font=font)[2]
        if tw <= max_w:
            return font
        sz -= max(2, int(round(sz * 0.08)))
    return _load_ui_font(min_size, bold=bold)


def _draw_soft_card(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int] = (255, 255, 255),
    outline: Optional[tuple[int, int, int]] = None,
    outline_w: int = 2,
    shadow_alpha: int = 38,
) -> None:
    """Composite a crisp white rounded card with a soft diffused drop shadow."""
    x0, y0, x1, y1 = box
    pad = 22
    sw, sh = (x1 - x0) + pad * 2, (y1 - y0) + pad * 2
    shadow = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        (pad, pad + 6, sw - pad, sh - pad + 6),
        radius=radius,
        fill=(15, 23, 42, shadow_alpha),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=9))
    canvas.alpha_composite(shadow, dest=(x0 - pad, y0 - pad))

    cdraw = ImageDraw.Draw(canvas)
    cdraw.rounded_rectangle(
        box,
        radius=radius,
        fill=(*fill, 255),
        outline=(*outline, 255) if outline else None,
        width=outline_w if outline else 0,
    )


def _draw_node_vector_icon(
    draw: ImageDraw.ImageDraw,
    icon_name: str,
    cx: int,
    cy: int,
    r: int,
    accent: tuple[int, int, int],
) -> None:
    """Render clean recognizable vector app/tech icons inside a square tile."""
    if icon_name == "mail":
        bw, bh = int(r * 1.45), int(r * 1.05)
        x0, y0, x1, y1 = cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2
        draw.rounded_rectangle((x0, y0, x1, y1), radius=6, fill=(255, 255, 255), outline=(220, 38, 38), width=4)
        draw.line((x0 + 4, y0 + 5, cx, cy + 4, x1 - 4, y0 + 5), fill=(234, 67, 53), width=5)
        draw.line((x0 + 2, y0 + 5, x0 + 2, y1 - 3), fill=(52, 168, 83), width=4)
        draw.line((x1 - 2, y0 + 5, x1 - 2, y1 - 3), fill=(66, 133, 244), width=4)
    elif icon_name == "chat":
        rr = int(r * 0.78)
        draw.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=(34, 197, 94))
        ir = int(r * 0.44)
        draw.ellipse((cx - ir, cy - ir, cx + ir, cy + ir), fill=(255, 255, 255))
        draw.polygon([(cx - ir, cy + ir // 2), (cx - rr, cy + rr), (cx - ir // 3, cy + ir)], fill=(34, 197, 94))
        draw.arc((cx - ir // 2, cy - ir // 2, cx + ir // 2, cy + ir // 2), 20, 210, fill=(34, 197, 94), width=4)
    elif icon_name == "sheet":
        bw, bh = int(r * 1.05), int(r * 1.32)
        x0, y0, x1, y1 = cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2
        draw.rounded_rectangle((x0, y0, x1, y1), radius=7, fill=(16, 185, 129))
        gx0, gy0, gx1, gy1 = x0 + 9, y0 + int(bh * 0.34), x1 - 9, y1 - 10
        draw.rectangle((gx0, gy0, gx1, gy1), outline=(255, 255, 255), width=3)
        draw.line((gx0, (gy0 + gy1) // 2, gx1, (gy0 + gy1) // 2), fill=(255, 255, 255), width=2)
        draw.line(((gx0 + gx1) // 2, gy0, (gx0 + gx1) // 2, gy1), fill=(255, 255, 255), width=2)
    elif icon_name == "brain":
        col = (30, 41, 59)
        for ang in range(0, 360, 60):
            rad = math.radians(ang)
            px = cx + int(r * 0.44 * math.cos(rad))
            py = cy + int(r * 0.44 * math.sin(rad))
            sr = max(6, int(r * 0.28))
            draw.ellipse((px - sr, py - sr, px + sr, py + sr), outline=col, width=3)
        draw.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), fill=accent)
    elif icon_name == "code":
        col = (37, 99, 235)
        d = int(r * 0.55)
        draw.line((cx - d // 3, cy - d // 2, cx - d, cy, cx - d // 3, cy + d // 2), fill=col, width=5)
        draw.line((cx + d // 3, cy - d // 2, cx + d, cy, cx + d // 3, cy + d // 2), fill=col, width=5)
    elif icon_name == "database":
        bw, bh = int(r * 1.1), int(r * 1.2)
        col = (99, 102, 241)
        for dy in (-bh // 3, 0, bh // 3):
            draw.ellipse((cx - bw // 2, cy + dy - 10, cx + bw // 2, cy + dy + 10), outline=col, width=4)
    elif icon_name == "cloud":
        col = (14, 165, 233)
        draw.ellipse((cx - int(r * 0.7), cy - 8, cx - 2, cy + int(r * 0.55)), fill=col)
        draw.ellipse((cx - int(r * 0.35), cy - int(r * 0.55), cx + int(r * 0.45), cy + int(r * 0.4)), fill=col)
        draw.ellipse((cx, cy - 4, cx + int(r * 0.75), cy + int(r * 0.55)), fill=col)
    else:  # webhook / node network
        pts = [(cx, cy - int(r * 0.58)), (cx - int(r * 0.55), cy + int(r * 0.42)), (cx + int(r * 0.55), cy + int(r * 0.42))]
        draw.line((pts[0], pts[1], pts[2], pts[0]), fill=accent, width=4)
        for px, py in pts:
            draw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=(255, 255, 255), outline=accent, width=4)


def _draw_feature_icon(
    draw: ImageDraw.ImageDraw,
    icon_name: str,
    cx: int,
    cy: int,
    r: int,
    accent: tuple[int, int, int],
) -> None:
    """Render minimalist line icon above each of the 4 bottom feature labels."""
    w = 3
    if icon_name == "bolt":
        pts = [(cx + 4, cy - r), (cx - r // 2, cy + 2), (cx + 2, cy + 2), (cx - 4, cy + r), (cx + r // 2, cy - 2), (cx - 2, cy - 2)]
        draw.polygon(pts, outline=accent, width=w)
    elif icon_name == "puzzle":
        s = int(r * 0.65)
        draw.rounded_rectangle((cx - s, cy - s, cx + s, cy + s), radius=5, outline=accent, width=w)
        draw.ellipse((cx - 7, cy - s - 7, cx + 7, cy - s + 7), fill=(250, 251, 254), outline=accent, width=w)
        draw.ellipse((cx + s - 7, cy - 7, cx + s + 7, cy + 7), fill=(250, 251, 254), outline=accent, width=w)
    elif icon_name == "brain":
        draw.arc((cx - r, cy - r, cx + 2, cy + r), 90, 270, fill=accent, width=w)
        draw.arc((cx - 2, cy - r, cx + r, cy + r), 270, 90, fill=accent, width=w)
        draw.line((cx, cy - r + 4, cx, cy + r - 4), fill=accent, width=2)
    elif icon_name == "rocket":
        draw.polygon([(cx, cy - r), (cx + r // 2, cy + r // 3), (cx, cy + r // 6), (cx - r // 2, cy + r // 3)], outline=accent, width=w)
        draw.ellipse((cx - 5, cy - r // 3 - 5, cx + 5, cy - r // 3 + 5), outline=accent, width=2)
    elif icon_name == "shield":
        draw.polygon([(cx, cy - r), (cx + int(r * 0.75), cy - r // 2), (cx + int(r * 0.6), cy + r // 2), (cx, cy + r), (cx - int(r * 0.6), cy + r // 2), (cx - int(r * 0.75), cy - r // 2)], outline=accent, width=w)
    elif icon_name == "link":
        draw.rounded_rectangle((cx - r, cy - 8, cx + 2, cy + 8), radius=8, outline=accent, width=w)
        draw.rounded_rectangle((cx - 2, cy - 8, cx + r, cy + 8), radius=8, outline=accent, width=w)
    elif icon_name == "chart":
        draw.rectangle((cx - r, cy, cx - r // 3, cy + r), outline=accent, width=w)
        draw.rectangle((cx - r // 6, cy - r // 2, cx + r // 3, cy + r), outline=accent, width=w)
        draw.rectangle((cx + r // 2, cy - r, cx + r, cy + r), outline=accent, width=w)
    else:  # code
        draw.line((cx - 6, cy - r // 2, cx - r, cy, cx - 6, cy + r // 2), fill=accent, width=w)
        draw.line((cx + 6, cy - r // 2, cx + r, cy, cx + 6, cy + r // 2), fill=accent, width=w)


def _create_base_backdrop(w: int, h: int, pal: dict[str, tuple[int, int, int]]) -> Image.Image:
    """Create bright modern SaaS studio background with soft radial gradient, corner arcs, and dot grids."""
    img = Image.new("RGBA", (w, h), (*pal["bg_outer"], 255))
    draw = ImageDraw.Draw(img)

    # Radial bright center vignette
    cx, cy = w // 2, int(h * 0.48)
    for i in range(16):
        t = 1.0 - (i / 15.0)
        rx = int(w * 0.78 * t)
        ry = int(h * 0.72 * t)
        c = tuple(
            int(pal["bg_outer"][k] + (pal["bg_inner"][k] - pal["bg_outer"][k]) * (1.0 - t))
            for k in range(3)
        )
        draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(*c, 255))

    # Decorative geometric corner arcs matching Canva/Figma SaaS cards
    r_tl = int(w * 0.16)
    draw.ellipse((-r_tl // 2, -r_tl // 2, int(r_tl * 1.15), int(r_tl * 1.15)), fill=(*pal["accent"], 240))
    draw.ellipse((-r_tl, -r_tl, int(r_tl * 1.75), int(r_tl * 1.75)), outline=(*pal["accent_mid"], 160), width=3)

    r_br = int(w * 0.18)
    draw.ellipse((w - int(r_br * 1.05), h - int(r_br * 0.95), w + r_br, h + r_br), fill=(*pal["accent"], 240))
    draw.ellipse((w - int(r_br * 1.75), h - int(r_br * 1.75), w + r_br, h + r_br), outline=(*pal["accent_mid"], 150), width=3)

    # Dot matrices (top-right & bottom-left)
    dot_col = (148, 163, 184, 180)
    for r_i in range(4):
        for c_i in range(4):
            dx = w - int(w * 0.16) + c_i * 22
            dy = int(h * 0.045) + r_i * 22
            draw.ellipse((dx - 4, dy - 4, dx + 4, dy + 4), fill=dot_col)

            dx2 = int(w * 0.045) + c_i * 22
            dy2 = h - int(h * 0.13) + r_i * 22
            draw.ellipse((dx2 - 4, dy2 - 4, dx2 + 4, dy2 + 4), fill=dot_col)

    return img


def render_infographic_post(
    spec: InfographicSpec,
    output_path: str,
    aspect_ratio: str = "4:5",
    watermark_text: Optional[str] = None,
) -> str:
    """Render Slide 1 hero SaaS infographic JPEG and return saved file path."""
    w, h = ASPECT_PIXEL_SIZES.get(aspect_ratio, (1080, 1350))
    s = h / 1350.0
    pal = THEME_PALETTES.get(spec.accent_theme, THEME_PALETTES["magenta"])
    canvas = _create_base_backdrop(w, h, pal)
    draw = ImageDraw.Draw(canvas)

    # 1. Central Hub Node
    hub_cx, hub_cy = w // 2, int(round(320 * s))
    hub_w, hub_h = int(round(345 * s)), int(round(112 * s))
    hub_box = (hub_cx - hub_w // 2, hub_cy - hub_h // 2, hub_cx + hub_w // 2, hub_cy + hub_h // 2)

    # 5 Satellite node positions cleanly surrounding hub
    sat_positions = [
        (w // 2, int(round(115 * s))),                    # Top Center
        (int(round(188 * s)), int(round(192 * s))),       # Top Left
        (int(round(188 * s)), int(round(396 * s))),       # Mid Left
        (w - int(round(188 * s)), int(round(192 * s))),   # Top Right
        (w - int(round(188 * s)), int(round(396 * s))),   # Mid Right
    ]
    tile_sz = int(round(120 * s))

    # Connector lines + endpoint pins drawn behind cards
    for idx, node in enumerate(spec.nodes[:5]):
        sx, sy = sat_positions[idx]
        if idx == 0:
            p_start = (sx, sy + tile_sz // 2)
            p_end = (hub_cx, hub_box[1])
            draw.line((p_start, p_end), fill=(*pal["accent"], 220), width=3)
        else:
            side_x = hub_box[0] if sx < hub_cx else hub_box[2]
            offset_y = -18 if idx in (1, 3) else 22
            p_end = (side_x, hub_cy + offset_y)
            p_start = (sx + tile_sz // 2 if sx < hub_cx else sx - tile_sz // 2, sy)
            mid_x = int((p_start[0] + p_end[0]) * 0.5)
            draw.line((p_start, (mid_x, p_start[1]), (mid_x, p_end[1]), p_end), fill=(*pal["accent"], 210), width=3)
        draw.ellipse((p_end[0] - 6, p_end[1] - 6, p_end[0] + 6, p_end[1] + 6), fill=(*pal["accent"], 255))

    # Draw Central Hub floating white card
    _draw_soft_card(canvas, hub_box, radius=24, outline=(226, 232, 240), outline_w=2)
    draw = ImageDraw.Draw(canvas)
    # Hub node chain icon on left side of hub box
    hi_x = hub_box[0] + int(round(56 * s))
    draw.line((hi_x - 22, hub_cy, hi_x, hub_cy, hi_x + 20, hub_cy - 16), fill=(*pal["accent"], 255), width=4)
    draw.line((hi_x, hub_cy, hi_x + 20, hub_cy + 16), fill=(*pal["accent"], 255), width=4)
    for nx, ny in ((hi_x - 22, hub_cy), (hi_x, hub_cy), (hi_x + 20, hub_cy - 16), (hi_x + 20, hub_cy + 16)):
        draw.ellipse((nx - 7, ny - 7, nx + 7, ny + 7), fill=(255, 255, 255, 255), outline=(*pal["accent"], 255), width=4)
    hub_font = _fit_font(draw, spec.hub_label, max_w=hub_w - int(round(115 * s)), start_size=int(round(42 * s)), min_size=20, bold=True)
    draw.text((hi_x + int(round(44 * s)), hub_cy), spec.hub_label, font=hub_font, fill=(*pal["ink"], 255), anchor="lm")

    # Draw surrounding Satellite Tool cards
    for idx, node in enumerate(spec.nodes[:5]):
        sx, sy = sat_positions[idx]
        tbox = (sx - tile_sz // 2, sy - tile_sz // 2, sx + tile_sz // 2, sy + tile_sz // 2)
        _draw_soft_card(canvas, tbox, radius=24, outline=(226, 232, 240), outline_w=2)
        draw = ImageDraw.Draw(canvas)
        _draw_node_vector_icon(draw, node.icon, sx, sy - int(round(12 * s)), int(round(27 * s)), pal["accent"])
        lbl_txt = node.label[:14]
        lbl_font = _fit_font(draw, lbl_txt, max_w=tile_sz - 18, start_size=max(13, int(round(19 * s))), min_size=12, bold=True)
        draw.text((sx, sy + int(round(39 * s))), lbl_txt, font=lbl_font, fill=(*pal["muted"], 255), anchor="mm")

    # 2. Bold Two-Tone Hero Typography
    hero_top_y = int(round(560 * s))
    top_font = _fit_font(draw, spec.headline_top, max_w=w - 140, start_size=int(round(82 * s)), min_size=34, bold=True)
    draw.text((w // 2, hero_top_y), spec.headline_top, font=top_font, fill=(*pal["ink"], 255), anchor="mm")

    hero_acc_y = int(round(680 * s))
    acc_font = _fit_font(draw, spec.headline_accent, max_w=w - 120, start_size=int(round(130 * s)), min_size=46, bold=True)
    draw.text((w // 2, hero_acc_y), spec.headline_accent, font=acc_font, fill=(*pal["accent"], 255), anchor="mm")

    # 3. Clean Subtitle block
    sub_font = _load_ui_font(max(18, int(round(31 * s))), bold=False)
    sub_lines = textwrap.wrap(spec.subtitle.strip(), width=44)[:2]
    sy = int(round(792 * s))
    for sln in sub_lines:
        draw.text((w // 2, sy), sln, font=sub_font, fill=(*pal["muted"], 255), anchor="mm")
        sy += int(round(42 * s))

    # 4. Horizontal Rule + Pink Center Dot + 4-Column Feature Breakdown
    rule_y = int(round(905 * s))
    draw.line((110, rule_y, w - 110, rule_y), fill=(*pal["divider"], 255), width=2)
    draw.ellipse((w // 2 - 8, rule_y - 8, w // 2 + 8, rule_y + 8), fill=(*pal["accent"], 255))

    col_left = 80
    col_w = (w - 2 * col_left) // 4
    feat_top = int(round(965 * s))
    feat_font = _load_ui_font(max(14, int(round(24 * s))), bold=True)
    for idx, feat in enumerate(spec.features[:4]):
        fx = col_left + idx * col_w + col_w // 2
        if idx > 0:
            vx = col_left + idx * col_w
            draw.line((vx, feat_top - 22, vx, feat_top + int(round(135 * s))), fill=(*pal["divider"], 220), width=2)
        _draw_feature_icon(draw, feat.icon, fx, feat_top + int(round(22 * s)), int(round(26 * s)), pal["accent"])
        flines = textwrap.wrap(feat.label, width=13)[:2]
        fy = feat_top + int(round(82 * s))
        for fl in flines:
            draw.text((fx, fy), fl, font=feat_font, fill=(*pal["ink"], 255), anchor="mm")
            fy += int(round(30 * s))

    # 5. Bottom Pill CTA & Clean Handle Watermark
    pill_y = int(round(1215 * s))
    pill_font = _load_ui_font(max(16, int(round(27 * s))), bold=True)
    raw_pill = spec.cta_pill.strip()
    has_arrow = raw_pill.endswith(("->", "→"))
    pill_text = raw_pill[:-2].strip() if has_arrow else raw_pill
    text_w = draw.textbbox((0, 0), pill_text, font=pill_font)[2]
    arrow_pad = 38 if has_arrow else 0
    pw = max(310, text_w + arrow_pad + 96)
    ph = int(round(68 * s))
    pbox = (w // 2 - pw // 2, pill_y - ph // 2, w // 2 + pw // 2, pill_y + ph // 2)
    _draw_soft_card(canvas, pbox, radius=ph // 2, fill=(255, 255, 255), outline=pal["accent"], outline_w=2, shadow_alpha=24)
    draw = ImageDraw.Draw(canvas)
    tx_center = w // 2 - (16 if has_arrow else 0)
    draw.text((tx_center, pill_y), pill_text, font=pill_font, fill=(*pal["ink"], 255), anchor="mm")
    if has_arrow:
        ax0 = tx_center + text_w // 2 + 16
        ax1 = ax0 + 24
        draw.line((ax0, pill_y, ax1, pill_y), fill=(*pal["ink"], 255), width=3)
        draw.line((ax1 - 9, pill_y - 8, ax1, pill_y, ax1 - 9, pill_y + 8), fill=(*pal["ink"], 255), width=3)

    if watermark_text and watermark_text.strip():
        wm_font = _load_ui_font(max(13, int(round(21 * s))), bold=True)
        draw.text((w // 2, h - int(round(44 * s))), watermark_text.strip(), font=wm_font, fill=(*pal["muted"], 210), anchor="mm")

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(dest, format="JPEG", quality=96)
    return str(dest)


def render_infographic_carousel_slide2(
    spec: InfographicSpec,
    output_path: str,
    aspect_ratio: str = "4:5",
    watermark_text: Optional[str] = None,
) -> str:
    """Render Slide 2 workflow breakdown infographic JPEG matching Slide 1 style."""
    w, h = ASPECT_PIXEL_SIZES.get(aspect_ratio, (1080, 1350))
    s = h / 1350.0
    pal = THEME_PALETTES.get(spec.accent_theme, THEME_PALETTES["magenta"])
    canvas = _create_base_backdrop(w, h, pal)
    draw = ImageDraw.Draw(canvas)

    title_font = _fit_font(draw, spec.steps_title, max_w=w - 400, start_size=int(round(52 * s)), min_size=26, bold=True)
    draw.text((w // 2, int(round(135 * s))), spec.steps_title, font=title_font, fill=(*pal["ink"], 255), anchor="mm")
    draw.line((220, int(round(192 * s)), w - 220, int(round(192 * s))), fill=(*pal["accent"], 255), width=4)

    steps = spec.steps[:4] or [
        InfographicStep(title="1. Trigger Event", detail="Starts automatically from a webhook, schedule, or incoming message."),
        InfographicStep(title="2. Connect & Transform", detail="Routes structured JSON data across APIs, sheets, and tools."),
        InfographicStep(title="3. AI Reasoning Step", detail="Calls an LLM to summarize, classify, or draft actions."),
        InfographicStep(title="4. Automated Delivery", detail="Pushes final verified outputs to your workspace or team."),
    ]

    top_y = int(round(240 * s))
    step_h = int(round(195 * s))
    gap_y = int(round(42 * s))
    st_title_f = _load_ui_font(max(18, int(round(33 * s))), bold=True)
    st_desc_f = _load_ui_font(max(14, int(round(25 * s))), bold=False)
    num_f = _load_ui_font(max(16, int(round(30 * s))), bold=True)

    for idx, st_item in enumerate(steps):
        y0 = top_y + idx * (step_h + gap_y)
        y1 = y0 + step_h
        card_box = (92, y0, w - 92, y1)
        _draw_soft_card(canvas, card_box, radius=26, outline=(226, 232, 240), outline_w=2)
        draw = ImageDraw.Draw(canvas)

        bcx, bcy = 166, (y0 + y1) // 2
        br = int(round(34 * s))
        draw.ellipse((bcx - br, bcy - br, bcx + br, bcy + br), fill=(*pal["accent"], 255))
        draw.text((bcx, bcy), str(idx + 1), font=num_f, fill=(255, 255, 255, 255), anchor="mm")

        tx = 228
        draw.text((tx, y0 + int(round(42 * s))), st_item.title, font=st_title_f, fill=(*pal["ink"], 255))
        dlines = textwrap.wrap(st_item.detail, width=42)[:2]
        dy = y0 + int(round(94 * s))
        for dl in dlines:
            draw.text((tx, dy), dl, font=st_desc_f, fill=(*pal["muted"], 255))
            dy += int(round(36 * s))

        if idx < len(steps) - 1:
            ax, ay0, ay1 = w // 2, y1 + 4, y1 + gap_y - 6
            draw.line((ax, ay0, ax, ay1), fill=(*pal["accent"], 255), width=3)
            draw.polygon([(ax - 9, ay1 - 10), (ax + 9, ay1 - 10), (ax, ay1)], fill=(*pal["accent"], 255))

    if watermark_text and watermark_text.strip():
        wm_font = _load_ui_font(max(13, int(round(22 * s))), bold=True)
        draw.text((w // 2, h - int(round(52 * s))), watermark_text.strip(), font=wm_font, fill=(*pal["muted"], 210), anchor="mm")

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(dest, format="JPEG", quality=96)
    return str(dest)
