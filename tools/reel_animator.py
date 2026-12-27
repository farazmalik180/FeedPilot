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

REEL_WIDTH = 1080
REEL_HEIGHT = 1920
REEL_FPS = 24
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
    """Pre-render subtle bottom gradient vignette + frosted caption panel + watermark."""
    s = max(0.30, width / 1080.0)
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Smooth bottom cinema vignette gradient (y = 56% -> 100%) so white text pops sharply
    vig_start = int(height * 0.56)
    vig_span = max(1, height - vig_start)
    for y_row in range(vig_start, height, max(1, int(round(4 * s)))):
        ratio = (y_row - vig_start) / float(vig_span)
        alpha_v = int(min(175, 175 * (ratio ** 1.35)))
        step = max(1, int(round(4 * s)))
        draw.rectangle((0, y_row, width, min(height, y_row + step)), fill=(8, 12, 24, alpha_v))

    title_lines = textwrap.wrap((headline or "AI Agents in Action").strip(), width=24)[:2]
    sub_lines = textwrap.wrap((subtitle or "").strip(), width=40)[:3] if subtitle else []

    badge_font = _load_font(max(11, int(round(27 * s))))
    title_font = _load_font(max(16, int(round(52 * s))))
    sub_font = _load_font(max(11, int(round(32 * s))))

    title_lh = max(20, int(round(64 * s)))
    sub_lh = max(15, int(round(43 * s)))
    pad_x = max(14, int(round(48 * s)))
    inner_x = max(24, int(round(88 * s)))
    top_pad = max(28, int(round(98 * s)))
    panel_h = (
        top_pad
        + len(title_lines) * title_lh
        + (len(sub_lines) * sub_lh + max(8, int(round(22 * s))) if sub_lines else 0)
    )
    bottom_margin = max(36, int(round(126 * s)))
    panel_top = max(int(round(90 * s)), height - panel_h - bottom_margin)

    draw.rounded_rectangle(
        (pad_x, panel_top, width - pad_x, panel_top + panel_h),
        radius=max(10, int(round(32 * s))),
        fill=(15, 23, 42, 214),
        outline=(99, 102, 241, 220),
        width=max(1, int(round(3 * s))),
    )
    draw.text(
        (inner_x, panel_top + max(10, int(round(32 * s)))),
        badge,
        font=badge_font,
        fill=(129, 140, 248, 252),
    )
    y = panel_top + max(24, int(round(76 * s)))
    for ln in title_lines:
        draw.text((inner_x, y), ln, font=title_font, fill=(248, 250, 252, 255))
        y += title_lh
    if sub_lines:
        y += max(4, int(round(12 * s)))
        for sln in sub_lines:
            draw.text((inner_x, y), sln, font=sub_font, fill=(226, 232, 240, 248))
            y += sub_lh

    if watermark_text and watermark_text.strip():
        wm_font = _load_font(max(11, int(round(29 * s))))
        draw.text(
            (max(pad_x, width - int(round(300 * s))), height - max(22, int(round(70 * s)))),
            watermark_text.strip(),
            font=wm_font,
            fill=(248, 250, 252, 200),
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
                    needed_per_scene = (vo_dur + 1.4) / float(len(scene_paths))
                    seconds_per_scene = min(16.0, max(seconds_per_scene, needed_per_scene))

        total_scenes = len(scene_paths)
        fade_sec = round(min(0.45, seconds_per_scene * 0.15), 3) if total_scenes > 1 else 0.0
        target_total = seconds_per_scene * total_scenes
        raw_clip_dur = (target_total + (total_scenes - 1) * fade_sec) / float(total_scenes)
        frames_per_scene = max(6, int(round(raw_clip_dur * fps)))
        clip_dur = frames_per_scene / float(max(1, fps))
        if total_scenes > 1 and clip_dur <= fade_sec + 0.05:
            fade_sec = round(clip_dur * 0.2, 3)

        actual_video_dur = max(
            0.5, total_scenes * clip_dur - max(0, total_scenes - 1) * fade_sec
        )
        ambient_wav = generate_ambient_synth_wav(
            actual_video_dur + 0.8,
            str(tmp / "ambient.wav"),
        )

        # Prepare LANCZOS-upscaled scenes + crisp RGBA card PNGs once per scene (all motion rendered in C)
        large_w = int(round(width * 1.35))
        large_h = int(round(height * 1.35))
        ffmpeg_inputs: list[str] = []
        filter_parts: list[str] = []

        for s_idx, sp in enumerate(scene_paths):
            scene_jpg = tmp / f"scene_{s_idx}.jpg"
            with Image.open(sp) as im:
                _fit_cover(im, large_w, large_h).save(scene_jpg, format="JPEG", quality=96)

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
            card_png = tmp / f"card_{s_idx}.png"
            _build_scene_card(
                width,
                height,
                badge=badge,
                headline=headline,
                subtitle=subtitle,
                watermark_text=watermark_text,
            ).save(card_png, format="PNG")

            ffmpeg_inputs.extend(
                [
                    "-i",
                    str(scene_jpg),
                    "-loop",
                    "1",
                    "-t",
                    f"{clip_dur:.3f}",
                    "-i",
                    str(card_png),
                ]
            )

            v_in = 2 * s_idx
            c_in = 2 * s_idx + 1
            denom = max(1, frames_per_scene - 1)
            if s_idx % 2 == 0:
                z_expr = f"1.0+0.10*on/{denom}"
                x_expr = f"(iw-iw/zoom)*on/{denom}"
            else:
                z_expr = f"1.10-0.10*on/{denom}"
                x_expr = f"(iw-iw/zoom)*(1-on/{denom})"
            filter_parts.append(
                f"[{v_in}:v]format=rgb24,zoompan=z='{z_expr}':x='{x_expr}':y='(ih-ih/zoom)*0.5'"
                f":d={frames_per_scene}:s={width}x{height}:fps={fps},setpts=PTS-STARTPTS[zp{s_idx}]"
            )
            filter_parts.append(
                f"[zp{s_idx}][{c_in}:v]overlay=0:0:shortest=1,format=yuv420p[sc{s_idx}]"
            )

        if total_scenes == 1:
            vxf_label = "[sc0]"
        else:
            cur_label = "[sc0]"
            for s_idx in range(1, total_scenes):
                offset = round(s_idx * (clip_dur - fade_sec), 3)
                nxt_label = "[vxf]" if s_idx == total_scenes - 1 else f"[xf{s_idx}]"
                filter_parts.append(
                    f"{cur_label}[sc{s_idx}]xfade=transition=fade:duration={fade_sec:.3f}:offset={offset:.3f}{nxt_label}"
                )
                cur_label = nxt_label
            vxf_label = "[vxf]"

        bar_h = max(4, int(round(8 * max(0.35, width / 1080.0))))
        filter_parts.append(
            f"{vxf_label}drawbox=x=0:y=0:w=iw:h={bar_h}:color=#0f172a@0.70:t=fill,"
            f"drawbox=x=0:y=0:w='iw*min(1,t/{actual_video_dur:.3f})':h={bar_h}:color=#6366f1@0.95:t=fill,"
            "format=yuv420p[vout]"
        )

        a_bg_idx = 2 * total_scenes
        ffmpeg_inputs.extend(["-i", ambient_wav])
        if vo_path:
            a_vo_idx = a_bg_idx + 1
            ffmpeg_inputs.extend(["-i", vo_path])
            filter_parts.append(
                f"[{a_bg_idx}:a]aresample=48000,volume=0.18[bg];"
                f"[{a_vo_idx}:a]aresample=48000,pan=stereo|c0=c0|c1=c0,loudnorm=I=-15:TP=-1.5:LRA=11[vo];"
                "[vo][bg]amix=inputs=2:duration=longest:dropout_transition=2,aresample=48000[aout]"
            )
        else:
            filter_parts.append(f"[{a_bg_idx}:a]aresample=48000,volume=0.35[aout]")

        cmd = [
            ffmpeg_exe,
            "-y",
            "-nostats",
            "-loglevel",
            "warning",
            *ffmpeg_inputs,
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-level",
            "4.1",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            "-shortest",
            str(dest),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed (exit {res.returncode}): {(res.stderr or '')[:500]}"
            )

    return str(dest)
