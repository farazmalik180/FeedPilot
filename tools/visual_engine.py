"""Pure Pillow image processing operations for Instagram posts."""

from __future__ import annotations

from pathlib import Path
import textwrap
from typing import Optional
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1, 1),
    "4:5": (4, 5),
    "9:16": (9, 16),
}


def _output_path(input_path: str, suffix: str, output_dir: Optional[str] = None) -> Path:
    src = Path(input_path)
    target_dir = Path(output_dir) if output_dir else src.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / f"{src.stem}_{suffix}.jpg"


def _save_rgb_jpeg(img: Image.Image, dest: Path, quality: int = 92) -> str:
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(dest, format="JPEG", quality=quality, optimize=True)
    return str(dest)


def crop_to_aspect_ratio(
    input_path: str, ratio: str = "4:5", output_dir: Optional[str] = None
) -> str:
    """Center-crop an image to 1:1, 4:5, or 9:16 aspect ratio."""
    if ratio not in ASPECT_RATIOS:
        raise ValueError(f"Unsupported aspect ratio '{ratio}'. Must be one of {list(ASPECT_RATIOS)}")
    rw, rh = ASPECT_RATIOS[ratio]
    target_ratio = rw / rh

    with Image.open(input_path) as img:
        w, h = img.size
        current_ratio = w / h
        if current_ratio > target_ratio:
            new_w = int(round(h * target_ratio))
            left = (w - new_w) // 2
            box = (left, 0, left + new_w, h)
        else:
            new_h = int(round(w / target_ratio))
            top = (h - new_h) // 2
            box = (0, top, w, top + new_h)
        cropped = img.crop(box)
        dest = _output_path(input_path, f"crop_{ratio.replace(':', 'x')}", output_dir)
        return _save_rgb_jpeg(cropped, dest)


def resize_image(
    input_path: str,
    width: int = 1080,
    height: Optional[int] = None,
    output_dir: Optional[str] = None,
) -> str:
    """Resize image preserving aspect ratio when height is omitted."""
    with Image.open(input_path) as img:
        orig_w, orig_h = img.size
        target_h = height if height is not None else max(1, int(round(orig_h * (width / orig_w))))
        resized = img.resize((width, target_h), Image.Resampling.LANCZOS)
        dest = _output_path(input_path, f"resized_{width}x{target_h}", output_dir)
        return _save_rgb_jpeg(resized, dest)


def adjust_brightness_contrast(
    input_path: str,
    brightness: float = 1.0,
    contrast: float = 1.0,
    output_dir: Optional[str] = None,
) -> str:
    """Adjust image brightness and contrast using Pillow ImageEnhance."""
    with Image.open(input_path) as img:
        working = img.convert("RGB")
        if brightness != 1.0:
            working = ImageEnhance.Brightness(working).enhance(brightness)
        if contrast != 1.0:
            working = ImageEnhance.Contrast(working).enhance(contrast)
        dest = _output_path(input_path, "enhanced", output_dir)
        return _save_rgb_jpeg(working, dest)


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in ("arial.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def add_text_overlay(
    input_path: str,
    text: str,
    position: str = "bottom",
    output_dir: Optional[str] = None,
) -> str:
    """Add a readable caption banner overlay on the image."""
    if not text.strip():
        return input_path
    with Image.open(input_path) as img:
        base = img.convert("RGBA")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        w, h = base.size
        font_size = max(20, w // 22)
        font = _load_font(font_size)

        bbox = draw.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        pad_x = max(16, w // 30)
        pad_y = max(12, h // 45)
        bar_h = text_h + pad_y * 2

        if position == "top":
            bar_box = (0, 0, w, bar_h)
            text_xy = (max(pad_x, (w - text_w) // 2), pad_y)
        elif position == "center":
            top = (h - bar_h) // 2
            bar_box = (0, top, w, top + bar_h)
            text_xy = (max(pad_x, (w - text_w) // 2), top + pad_y)
        else:
            bar_box = (0, h - bar_h, w, h)
            text_xy = (max(pad_x, (w - text_w) // 2), h - bar_h + pad_y)

        draw.rectangle(bar_box, fill=(15, 23, 42, 175))
        draw.text(text_xy, text, font=font, fill=(255, 255, 255, 245))
        combined = Image.alpha_composite(base, overlay)
        dest = _output_path(input_path, "overlay", output_dir)
        return _save_rgb_jpeg(combined, dest)


def add_watermark(
    input_path: str,
    watermark_text: str,
    opacity: int = 160,
    output_dir: Optional[str] = None,
) -> str:
    """Stamp a subtle bottom-right text watermark onto the image."""
    if not watermark_text.strip():
        return input_path
    with Image.open(input_path) as img:
        base = img.convert("RGBA")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        w, h = base.size
        font = _load_font(max(16, w // 32))
        bbox = draw.textbbox((0, 0), watermark_text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        margin = max(14, w // 40)
        x = max(margin, w - tw - margin)
        y = max(margin, h - th - margin)
        draw.text((x + 1, y + 1), watermark_text, font=font, fill=(0, 0, 0, min(255, opacity)))
        draw.text((x, y), watermark_text, font=font, fill=(255, 255, 255, min(255, opacity)))
        combined = Image.alpha_composite(base, overlay)
        dest = _output_path(input_path, "watermarked", output_dir)
        return _save_rgb_jpeg(combined, dest)


def create_sample_image(
    dest_path: str,
    title: str = "FeedPilot Studio",
    subtitle: str = "FeedPilot Studio Asset",
    size: tuple[int, int] = (1200, 1200),
    bg_color: tuple[int, int, int] = (15, 23, 42),
    background_only: bool = False,
) -> str:
    """Create a clean atmospheric JPEG (and safe-framed text card unless `background_only=True`)."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=bg_color)
    draw = ImageDraw.Draw(img)
    w, h = size

    # Layered dark-indigo editorial atmosphere so fallback visuals look crisp at any crop
    for step in range(8):
        r_frac = 1.0 - step * 0.11
        rx = int(w * 0.45 * r_frac)
        ry = int(h * 0.35 * r_frac)
        cx, cy = w // 2, int(h * 0.42)
        shade = (
            min(255, bg_color[0] + 4 + step * 5),
            min(255, bg_color[1] + 8 + step * 7),
            min(255, bg_color[2] + 22 + step * 11),
        )
        draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=shade)

    grid_step = max(80, min(w, h) // 8)
    for gx in range(grid_step, w, grid_step):
        draw.line((gx, 0, gx, h), fill=(30, 41, 68), width=1)
    for gy in range(grid_step, h, grid_step):
        draw.line((0, gy, w, gy), fill=(30, 41, 68), width=1)

    if not background_only:
        # Keep card strictly inside central 64% horizontal zone so even 9:16 crop of 1:1 never clips text
        safe_margin_x = max(72, int(w * 0.18))
        max_text_w = max(120, w - 2 * safe_margin_x - 48)
        draw.rounded_rectangle(
            (safe_margin_x, int(h * 0.24), w - safe_margin_x, int(h * 0.76)),
            radius=28,
            fill=(15, 23, 42),
            outline=(99, 102, 241),
            width=4,
        )

        # Dynamically shrink font until wrapped lines fit inside max_text_w with zero overflow
        t_size = max(24, min(w, h) // 20)
        title_str = title.strip() or "FeedPilot Studio"
        lines: list[str] = []
        title_font = _load_font(t_size)
        for cand_size in range(t_size, 17, -4):
            title_font = _load_font(cand_size)
            avg_char = max(8, cand_size * 0.56)
            wrap_cols = max(12, int(max_text_w / avg_char))
            lines = textwrap.wrap(title_str, width=wrap_cols)[:4]
            widest = max((draw.textbbox((0, 0), ln, font=title_font)[2] for ln in lines), default=0)
            if widest <= max_text_w:
                t_size = cand_size
                break

        sub_size = max(15, int(t_size * 0.58))
        sub_font = _load_font(sub_size)
        sub_lines = textwrap.wrap(subtitle.strip(), width=max(16, int(max_text_w / max(7, sub_size * 0.52))))[:2] if subtitle else []
        line_h = int(t_size * 1.28)
        sub_lh = int(sub_size * 1.32)
        total_h = len(lines) * line_h + len(sub_lines) * sub_lh + 20
        y = max(int(h * 0.27), (h - total_h) // 2)
        text_x = safe_margin_x + 24
        for ln in lines:
            draw.text((text_x, y), ln, font=title_font, fill=(248, 250, 252))
            y += line_h
        y += 14
        for sln in sub_lines:
            draw.text((text_x, y), sln, font=sub_font, fill=(148, 163, 184))
            y += sub_lh

    img.save(dest, format="JPEG", quality=94)
    return str(dest)
