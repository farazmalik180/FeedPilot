"""Programmatic 9:16 MP4 Reel animator with AI voiceover and ambient synth audio.

Combines AI-generated artwork scenes with smooth Ken Burns zoom/pan motion,
crossfade transitions, animated kinetic typography cards, a top progress bar,
an `@handle` watermark, free neural voiceover (`edge-tts`), and a gentle
copyright-free ambient synth chord bed into an Instagram Reels-compliant
H.264 + AAC `.mp4`.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import re
import subprocess
import tempfile
import textwrap
import wave
from pathlib import Path
from typing import Optional
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REEL_WIDTH = 720
REEL_HEIGHT = 1280
REEL_FPS = 15
AUDIO_SAMPLE_RATE = 48000

VOICE_BY_LANGUAGE: dict[str, str] = {
    "English": "en-US-AndrewNeural",
    "Spanish": "es-ES-AlvaroNeural",
    "French": "fr-FR-HenriNeural",
    "Arabic": "ar-SA-HamedNeural",
    "Urdu": "ur-PK-AsadNeural",
    "Hindi": "hi-IN-MadhurNeural",
    "Portuguese": "pt-BR-AntonioNeural",
    "German": "de-DE-ConradNeural",
    "Japanese": "ja-JP-KeitaNeural",
}


@lru_cache(maxsize=16)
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


def _build_scene_card(
    width: int,
    height: int,
    badge: str,
    headline: str,
    subtitle: str = "",
    watermark_text: Optional[str] = None,
) -> Image.Image:
    """Pre-render the frosted educational caption panel + watermark as an RGBA overlay."""
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    title_lines = textwrap.wrap((headline or "AI Agents in Action").strip(), width=26)[:2]
    sub_lines = textwrap.wrap((subtitle or "").strip(), width=42)[:3] if subtitle else []

    badge_font = _load_font(20)
    title_font = _load_font(38)
    sub_font = _load_font(23)

    title_lh = 48
    sub_lh = 31
    panel_h = 84 + len(title_lines) * title_lh + (len(sub_lines) * sub_lh + 12 if sub_lines else 0)
    panel_top = max(80, height - panel_h - 86)

    draw.rounded_rectangle(
        (34, panel_top, width - 34, panel_top + panel_h),
        radius=24,
        fill=(15, 23, 42, 212),
        outline=(99, 102, 241, 205),
        width=2,
    )
    draw.text(
        (64, panel_top + 24),
        badge,
        font=badge_font,
        fill=(129, 140, 248, 248),
    )
    y = panel_top + 58
    for ln in title_lines:
        draw.text((64, y), ln, font=title_font, fill=(248, 250, 252, 252))
        y += title_lh
    if sub_lines:
        y += 8
        for sln in sub_lines:
            draw.text((64, y), sln, font=sub_font, fill=(203, 213, 225, 242))
            y += sub_lh

    if watermark_text and watermark_text.strip():
        wm_font = _load_font(21)
        draw.text(
            (width - 210, height - 48),
            watermark_text.strip(),
            font=wm_font,
            fill=(248, 250, 252, 180),
        )
    return overlay


def _apply_progress_bar(arr: np.ndarray, global_progress: float) -> np.ndarray:
    """Stamp top progress indicator bar quickly in-place using NumPy slicing."""
    h, w, _ = arr.shape
    bar_h = min(8, h)
    fill_w = max(4, min(w, int(round(w * min(1.0, max(0.0, global_progress))))))
    arr[:bar_h, :w] = np.array([15, 23, 42], dtype=np.uint8)
    arr[:bar_h, :fill_w] = np.array([99, 102, 241], dtype=np.uint8)
    return arr


def _precompute_card_band(card: Image.Image) -> tuple[int, np.ndarray, np.ndarray]:
    """Extract only the non-empty bottom row band of `card` for fast NumPy alpha compositing."""
    rgba = np.asarray(card, dtype=np.uint8)
    alpha = rgba[:, :, 3]
    non_empty = np.where(alpha.max(axis=1) > 0)[0]
    y0 = int(non_empty[0]) if len(non_empty) else rgba.shape[0]
    band = rgba[y0:, :, :]
    a_f = (band[:, :, 3:4].astype(np.float32)) / 255.0
    inv_a = 1.0 - a_f
    premult = band[:, :, :3].astype(np.float32) * a_f
    return y0, inv_a, premult


def _draw_scene_overlay(
    frame_rgb: Image.Image,
    badge: str,
    headline: str,
    global_progress: float,
    scene_progress: float,
    watermark_text: Optional[str] = None,
    subtitle: str = "",
    cached_card: Optional[Image.Image] = None,
    cached_band: Optional[tuple[int, np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """Composite frosted caption panel, subtle slide-up entrance, progress bar, and watermark."""
    w, h = frame_rgb.size
    card = cached_card or _build_scene_card(w, h, badge, headline, subtitle, watermark_text)

    if scene_progress < 0.08:
        entry = scene_progress / 0.08
        slide_offset = int(round((1.0 - entry) * 28))
        alpha_card = card.copy()
        r, g, b, a = alpha_card.split()
        alpha_card.putalpha(a.point(lambda px: int(px * entry)))
        base = frame_rgb.convert("RGBA")
        base.alpha_composite(alpha_card, dest=(0, slide_offset))
        arr = np.asarray(base.convert("RGB"), dtype=np.uint8).copy()
    else:
        y0, inv_a, premult = cached_band or _precompute_card_band(card)
        arr = np.asarray(frame_rgb, dtype=np.uint8).copy()
        if y0 < arr.shape[0]:
            band_f = arr[y0:, :, :].astype(np.float32) * inv_a + premult
            arr[y0:, :, :] = np.clip(band_f, 0, 255).astype(np.uint8)

    return _apply_progress_bar(arr, global_progress)


def generate_ambient_synth_wav(duration_sec: float, dest_wav: str) -> str:
    """Synthesize a smooth warm ambient synth chord bed (48kHz stereo WAV)."""
    n_samples = max(AUDIO_SAMPLE_RATE // 2, int(round(duration_sec * AUDIO_SAMPLE_RATE)))
    t = np.linspace(0.0, n_samples / AUDIO_SAMPLE_RATE, n_samples, endpoint=False, dtype=np.float32)

    # Warm futuristic progression: C minor -> Ab major -> Eb major -> Bb major
    chords = [
        (130.81, 196.00, 261.63, 311.13),  # Cm7
        (103.83, 155.56, 207.65, 261.63),  # Abmaj
        (155.56, 233.08, 311.13, 392.00),  # Eb
        (116.54, 174.61, 233.08, 293.66),  # Bb
    ]
    # Repeat 4-chord progression (~4s per chord = 16s loop) so 60s Reels stay musical
    chord_samples = max(1, int(4.0 * AUDIO_SAMPLE_RATE))
    seg_len = min(chord_samples, max(1, n_samples // len(chords)))
    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)

    idx = 0
    cursor = 0
    while cursor < n_samples:
        freqs = chords[idx % len(chords)]
        start = cursor
        end = min(n_samples, cursor + seg_len)
        seg_t = t[start:end]
        pad = np.zeros(end - start, dtype=np.float32)
        for fi, f in enumerate(freqs):
            pad += (0.28 / (1 + fi * 0.4)) * np.sin(2.0 * np.pi * f * seg_t)
        pulse = 0.72 + 0.28 * np.sin(2.0 * np.pi * 1.66 * seg_t)
        pad *= pulse
        fade = min(len(pad) // 4, int(0.18 * AUDIO_SAMPLE_RATE))
        if fade > 0:
            env = np.ones(len(pad), dtype=np.float32)
            env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
            pad *= env
        left[start:end] = pad
        right[start:end] = pad * 0.96
        cursor = end
        idx += 1

    # Overall fade-in / fade-out and safe headroom
    global_fade = min(n_samples // 5, int(0.4 * AUDIO_SAMPLE_RATE))
    if global_fade > 0:
        left[:global_fade] *= np.linspace(0.0, 1.0, global_fade, dtype=np.float32)
        right[:global_fade] *= np.linspace(0.0, 1.0, global_fade, dtype=np.float32)
        left[-global_fade:] *= np.linspace(1.0, 0.0, global_fade, dtype=np.float32)
        right[-global_fade:] *= np.linspace(1.0, 0.0, global_fade, dtype=np.float32)

    stereo = np.stack([left, right], axis=1)
    pcm = np.clip(stereo * 9500.0, -32767, 32767).astype(np.int16)

    dest = Path(dest_wav)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(AUDIO_SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return str(dest)


def _probe_audio_duration(audio_path: str, ffmpeg_exe: str) -> Optional[float]:
    try:
        res = subprocess.run(
            [ffmpeg_exe, "-i", audio_path],
            capture_output=True,
            text=True,
            timeout=10,
        )
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", res.stderr or "")
        if m:
            hrs, mins, secs = int(m.group(1)), int(m.group(2)), float(m.group(3))
            return hrs * 3600 + mins * 60 + secs
    except Exception:
        pass
    return None


def _synthesize_voiceover(
    narration_text: str,
    language: str,
    dest_mp3: str,
) -> Optional[str]:
    """Generate a natural neural voiceover MP3 via free Edge TTS, safe inside any event loop."""
    if not narration_text.strip():
        return None
    voice = VOICE_BY_LANGUAGE.get(language, "en-US-AndrewNeural")

    async def _save() -> None:
        import edge_tts

        comm = edge_tts.Communicate(narration_text.strip(), voice)
        await comm.save(dest_mp3)

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(lambda: asyncio.run(_save())).result(timeout=45)
        p = Path(dest_mp3)
        if p.exists() and p.stat().st_size > 500:
            return str(p)
    except Exception:
        pass
    return None


def create_animated_reel(
    scene_paths: list[str],
    scene_captions: list[str],
    output_path: str,
    watermark_text: Optional[str] = None,
    seconds_per_scene: float = 9.0,
    fps: int = REEL_FPS,
    width: int = REEL_WIDTH,
    height: int = REEL_HEIGHT,
    narration_text: Optional[str] = None,
    language: str = "English",
    enable_tts: bool = True,
    scene_subtitles: Optional[list[str]] = None,
    scene_badges: Optional[list[str]] = None,
) -> str:
    """Render an animated 9:16 H.264 + AAC `.mp4` Reel with voiceover + ambient audio."""
    if not scene_paths:
        raise ValueError("scene_paths must contain at least one image path")

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        vo_path: Optional[str] = None
        if enable_tts and narration_text:
            vo_path = _synthesize_voiceover(
                narration_text, language, str(tmp / "voiceover.mp3")
            )
            if vo_path:
                vo_dur = _probe_audio_duration(vo_path, ffmpeg_exe)
                if vo_dur and vo_dur > 1.0:
                    needed_per_scene = (vo_dur + 1.2) / float(len(scene_paths))
                    seconds_per_scene = min(16.0, max(seconds_per_scene, needed_per_scene))

        frames_per_scene = max(6, int(round(seconds_per_scene * fps)))
        fade_frames = min(8, frames_per_scene // 4)
        total_scenes = len(scene_paths)
        total_frames = total_scenes * frames_per_scene
        actual_video_dur = total_frames / float(max(1, fps))
        ambient_wav = generate_ambient_synth_wav(
            max(seconds_per_scene * total_scenes, actual_video_dur) + 0.8,
            str(tmp / "ambient.wav"),
        )

        # Upscale scenes once to ~1.15x target size for crisp Ken Burns zoom/pan crops
        large_w = int(round(width * 1.15))
        large_h = int(round(height * 1.15))
        large_scenes: list[Image.Image] = []
        for sp in scene_paths:
            with Image.open(sp) as im:
                large_scenes.append(_fit_cover(im, large_w, large_h))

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
            "-i",
            ambient_wav,
        ]
        if vo_path:
            cmd.extend(
                [
                    "-i",
                    vo_path,
                    "-filter_complex",
                    "[1:a]volume=0.22[bg];[2:a]volume=1.0[vo];[vo][bg]amix=inputs=2:duration=longest:dropout_transition=2[aout]",
                    "-map",
                    "0:v",
                    "-map",
                    "[aout]",
                ]
            )
        else:
            cmd.extend(
                [
                    "-filter_complex",
                    "[1:a]volume=0.35[aout]",
                    "-map",
                    "0:v",
                    "-map",
                    "[aout]",
                ]
            )

        cmd.extend(
            [
                "-nostats",
                "-loglevel",
                "warning",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "veryfast",
                "-crf",
                "24",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                "-shortest",
                str(dest),
            ]
        )

        err_path = tmp / "ffmpeg.log"
        with open(err_path, "wb") as err_fh:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=err_fh,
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
                    subtitle = (
                        scene_subtitles[s_idx]
                        if scene_subtitles and s_idx < len(scene_subtitles)
                        else ""
                    )
                    badge = (
                        scene_badges[s_idx]
                        if scene_badges and s_idx < len(scene_badges)
                        else f"0{s_idx + 1} / 0{total_scenes}  |  AI AGENTS"
                    )
                    cached_card = _build_scene_card(
                        width,
                        height,
                        badge=badge,
                        headline=headline,
                        subtitle=subtitle,
                        watermark_text=watermark_text,
                    )
                    cached_band = _precompute_card_band(cached_card)
                    pan_dir = 1 if s_idx % 2 == 0 else -1
                    next_large = large_scenes[s_idx + 1] if s_idx + 1 < total_scenes else None

                    for f in range(frames_per_scene):
                        s_prog = f / max(1, frames_per_scene - 1)
                        g_prog = frame_idx / max(1, total_frames - 1)
                        base_frame = _ken_burns_frame(large_img, s_prog, pan_dir, width, height)

                        if next_large is not None and f >= frames_per_scene - fade_frames:
                            blend_alpha = (f - (frames_per_scene - fade_frames) + 1) / float(
                                fade_frames + 1
                            )
                            next_frame = _ken_burns_frame(next_large, 0.0, -pan_dir, width, height)
                            base_frame = Image.blend(
                                base_frame, next_frame, min(1.0, max(0.0, blend_alpha))
                            )

                        arr = _draw_scene_overlay(
                            base_frame,
                            badge=badge,
                            headline=headline,
                            global_progress=g_prog,
                            scene_progress=s_prog,
                            watermark_text=watermark_text,
                            subtitle=subtitle,
                            cached_card=cached_card,
                            cached_band=cached_band,
                        )
                        proc.stdin.write(arr.tobytes())
                        frame_idx += 1
                proc.stdin.close()
                rc = proc.wait(timeout=120)
                if rc != 0:
                    err_txt = err_path.read_text(errors="ignore")[:400]
                    raise RuntimeError(f"ffmpeg failed (exit {rc}): {err_txt}")
            except Exception as exc:
                proc.kill()
                err_txt = err_path.read_text(errors="ignore")[:400] if err_path.exists() else ""
                if err_txt and not isinstance(exc, RuntimeError):
                    raise RuntimeError(f"ffmpeg stream error ({exc}): {err_txt}") from exc
                raise

    return str(dest)
