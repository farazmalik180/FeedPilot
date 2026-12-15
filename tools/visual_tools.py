"""CrewAI tool wrappers around Pillow visual processing functions."""

from typing import Optional
from crewai.tools import tool

from config import get_settings
from tools.visual_engine import (
    add_text_overlay,
    add_watermark,
    adjust_brightness_contrast,
    crop_to_aspect_ratio,
    resize_image,
)


@tool("crop_image_aspect_ratio")
def crop_image_tool(image_path: str, aspect_ratio: str = "4:5") -> str:
    """Center-crop an image to Instagram aspect ratio '1:1', '4:5', or '9:16'. Returns output path."""
    out_dir = get_settings().local_media_dir
    return crop_to_aspect_ratio(image_path, ratio=aspect_ratio, output_dir=out_dir)


@tool("resize_image_for_instagram")
def resize_image_tool(image_path: str, width: int = 1080) -> str:
    """Resize an image to target width (default 1080px) preserving aspect ratio. Returns output path."""
    out_dir = get_settings().local_media_dir
    return resize_image(image_path, width=width, output_dir=out_dir)


@tool("adjust_brightness_and_contrast")
def adjust_brightness_contrast_tool(
    image_path: str, brightness: float = 1.0, contrast: float = 1.05
) -> str:
    """Adjust brightness and contrast (1.0 is neutral). Returns output path."""
    out_dir = get_settings().local_media_dir
    return adjust_brightness_contrast(
        image_path, brightness=brightness, contrast=contrast, output_dir=out_dir
    )


@tool("add_text_overlay_banner")
def add_text_overlay_tool(
    image_path: str, text: str, position: str = "bottom"
) -> str:
    """Overlay readable text banner at 'top', 'center', or 'bottom'. Returns output path."""
    out_dir = get_settings().local_media_dir
    return add_text_overlay(image_path, text=text, position=position, output_dir=out_dir)


@tool("add_text_watermark")
def add_watermark_tool(
    image_path: str, watermark_text: str, opacity: int = 160
) -> str:
    """Stamp a subtle bottom-right watermark onto the image. Returns output path."""
    out_dir = get_settings().local_media_dir
    return add_watermark(
        image_path, watermark_text=watermark_text, opacity=opacity, output_dir=out_dir
    )


VISUAL_EDITOR_TOOLS = [
    crop_image_tool,
    resize_image_tool,
    adjust_brightness_contrast_tool,
    add_text_overlay_tool,
    add_watermark_tool,
]
