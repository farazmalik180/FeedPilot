"""Programmatic 9:16 MP4 Reel animator for multi-scene AI visuals.

Combines AI-generated artwork scenes with smooth Ken Burns zoom/pan motion,
crossfade transitions, animated kinetic typography cards, a top progress bar,
and an `@handle` watermark into an Instagram Reels-compliant H.264 + AAC `.mp4`.
"""

from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path
from typing import Optional
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REEL_WIDTH = 720
REEL_HEIGHT = 1280
REEL_FPS = 24


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in ("arial.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fit_cover(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Scale and center-crop `img` to cover `(target_w, target_h)` cleanly."""
    src = img.convert("RGB")
    sw, sh = src.size
    scale = max(target_w / sw, target_h / sh)
    nw, nh = max(target_w, int(round(sw * scale))), max(target_h, int(round(sh * scale)))
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    left = (nw - target_w) // 2
    top = (nh - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


def _ken_burns_frame(
    base_large: Image.Image,
    progress: float,
    pan_dir: int,
    out_w: int,
    out_h: int,
) -> Image.Image:
    """Sample a smooth zoomed/panned crop from a pre-upscaled `base_large` image."""
    lw, lh = base_large.size
    # Zoom in gradually from showing 100% of large buffer down to ~88%
    zoom_span = 1.0 - 0.12 * progress
    cw = max(out_w, int(round(lw * zoom_span)))
    ch = max(out_h, int(round(lh * zoom_span)))
    max_x = max(0, lw - cw)
    max_y = max(0, lh - ch)
    if pan_dir >= 0:
        x0 = int(round(max_x * (0.2 + 0.6 * progress)))
    else:
        x0 = int(round(max_x * (0.8 - 0.6 * progress)))
    y0 = int(round(max_y * 0.5))
    cropped = base_large.crop((x0, y0, x0 + cw, y0 + ch))
    return cropped.resize((out_w, out_h), Image.Resampling.BILINEAR)


def _draw_scene_overlay(
    frame_rgb: Image.Image,
    badge: str,
    headline: str,
    global_progress: float,
    scene_progress: float,
    watermark_text: Optional[str] = None,
) -> np.ndarray:
    """Composite frosted caption panel, animated slide-up text, progress bar, and watermark."""
    w, h = frame_rgb.size
    base = frame_rgb.convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top progress bar
    bar_h = 8
    draw.rectangle((0, 0, w, bar_h), fill=(15, 23, 42, 160))
    fill_w = max(4, int(round(w * min(1.0, max(0.0, global_progress)))))
    draw.rectangle((0, 0, fill_w, bar_h), fill=(99, 102, 241, 240))

    # Bottom gradient card with gentle slide-up entry
    entry = min(1.0, scene_progress / 0.22) if scene_progress < 0.22 else 1.0
    slide_offset = int(round((1.0 - entry) * 32))
    alpha_scale = entry

    lines = textwrap.wrap((headline or "AI Agents in Action").strip(), width=24)[:3]
    title_font = _load_font(42)
    badge_font = _load_font(22)
    line_h = 52
    panel_h = 110 + len(lines) * line_h
    panel_top = h - panel_h - 90 + slide_offset

    draw.rounded_rectangle(
        (36, panel_top, w - 36, panel_top + panel_h),
        radius=24,
        fill=(15, 23, 42, int(205 * alpha_scale)),
        outline=(99, 102, 241, int(200 * alpha_scale)),
        width=2,
    )
    draw.text(
        (68, panel_top + 26),
        badge,
        font=badge_font,
        fill=(129, 140, 248, int(245 * alpha_scale)),
    )
    y = panel_top + 66
    for ln in lines:
        draw.text(
            (68, y),
            ln,
            font=title_font,
            fill=(248, 250, 252, int(250 * alpha_scale)),
        )
        y += line_h

    if watermark_text and watermark_text.strip():
        wm_font = _load_font(22)
        draw.text(
            (w - 220, h - 52),
            watermark_text.strip(),
            font=wm_font,
            fill=(248, 250, 252, 175),
        )

    composited = Image.alpha_composite(base, overlay).convert("RGB")
    return np.asarray(composited, dtype=np.uint8)


def create_animated_reel(
    scene_paths: list[str],
    scene_captions: list[str],
    output_path: str,
    watermark_text: Optional[str] = None,
    seconds_per_scene: float = 3.0,
    fps: int = REEL_FPS,
    width: int = REEL_WIDTH,
    height: int = REEL_HEIGHT,
) -> str:
    """Render an animated 9:16 H.264 + AAC `.mp4` Reel from scene images and return path."""
    if not scene_paths:
        raise ValueError("scene_paths must contain at least one image path")

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Upscale scenes once to ~1.15x target size for crisp Ken Burns zoom/pan crops
    large_w = int(round(width * 1.15))
    large_h = int(round(height * 1.15))
    large_scenes: list[Image.Image] = []
    for sp in scene_paths:
        with Image.open(sp) as im:
            large_scenes.append(_fit_cover(im, large_w, large_h))

    frames_per_scene = max(6, int(round(seconds_per_scene * fps)))
    fade_frames = min(8, frames_per_scene // 4)
    total_scenes = len(large_scenes)
    total_frames = total_scenes * frames_per_scene

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=channel_layout=stereo:sample_rate=48000",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(dest),
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    try:
        frame_idx = 0
        for s_idx, large_img in enumerate(large_scenes):
            headline = (
                scene_captions[s_idx]
                if s_idx < len(scene_captions)
                else f"Scene {s_idx + 1}"
            )
            badge = f"0{s_idx + 1} / 0{total_scenes}  |  AI AGENTS"
            pan_dir = 1 if s_idx % 2 == 0 else -1
            next_large = large_scenes[s_idx + 1] if s_idx + 1 < total_scenes else None

            for f in range(frames_per_scene):
                s_prog = f / max(1, frames_per_scene - 1)
                g_prog = frame_idx / max(1, total_frames - 1)
                base_frame = _ken_burns_frame(large_img, s_prog, pan_dir, width, height)

                # Smooth crossfade into the opening of the next scene
                if next_large is not None and f >= frames_per_scene - fade_frames:
                    blend_alpha = (f - (frames_per_scene - fade_frames) + 1) / float(fade_frames + 1)
                    next_frame = _ken_burns_frame(next_large, 0.0, -pan_dir, width, height)
                    base_frame = Image.blend(base_frame, next_frame, min(1.0, max(0.0, blend_alpha)))

                arr = _draw_scene_overlay(
                    base_frame,
                    badge=badge,
                    headline=headline,
                    global_progress=g_prog,
                    scene_progress=s_prog,
                    watermark_text=watermark_text,
                )
                proc.stdin.write(arr.tobytes())
                frame_idx += 1
        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait(timeout=120)
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (exit {rc}): {stderr_bytes.decode(errors='ignore')[:400]}")
    except Exception:
        proc.kill()
        raise

    return str(dest)
