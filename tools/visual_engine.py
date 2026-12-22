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
    bg_color: tuple[int, int, int] = (30, 41, 59),
) -> str:
    """Create a clean word-wrapped synthetic JPEG for dry-run demos and fallback cards."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=bg_color)
    draw = ImageDraw.Draw(img)
    w, h = size
    # Draw subtle accent frame and centered text card
    draw.rectangle((60, 60, w - 60, h - 60), outline=(99, 102, 241), width=6)
    lines = textwrap.wrap(title.strip() or "FeedPilot Studio", width=24)[:3]
    title_font = _load_font(max(26, w // 22))
    sub_font = _load_font(max(18, w // 32))
    line_h = max(36, w // 18)
    card_h = max(240, len(lines) * line_h + 130)
    card_top = max(100, (h - card_h) // 2)
    draw.rectangle((96, card_top, w - 96, card_top + card_h), fill=(15, 23, 42))
    y = card_top + 42
    for ln in lines:
        draw.text((136, y), ln, font=title_font, fill=(248, 250, 252))
        y += line_h
    draw.text((136, y + 16), subtitle, font=sub_font, fill=(148, 163, 184))
    img.save(dest, format="JPEG", quality=92)
    return str(dest)
