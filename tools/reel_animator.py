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

    bar_h = 8
    draw.rectangle((0, 0, w, bar_h), fill=(15, 23, 42, 160))
    fill_w = max(4, int(round(w * min(1.0, max(0.0, global_progress)))))
    draw.rectangle((0, 0, fill_w, bar_h), fill=(99, 102, 241, 240))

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
    seg_len = max(1, n_samples // len(chords))
    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)

    for idx, freqs in enumerate(chords):
        start = idx * seg_len
        end = n_samples if idx == len(chords) - 1 else min(n_samples, (idx + 1) * seg_len)
        seg_t = t[start:end]
        pad = np.zeros(end - start, dtype=np.float32)
        for fi, f in enumerate(freqs):
            pad += (0.28 / (1 + fi * 0.4)) * np.sin(2.0 * np.pi * f * seg_t)
        # Gentle rhythmic shimmer pulse (~100 BPM quarter-note swell)
        pulse = 0.72 + 0.28 * np.sin(2.0 * np.pi * 1.66 * seg_t)
        pad *= pulse
        # Smooth crossfade envelope on each chord segment
        fade = min(len(pad) // 4, int(0.18 * AUDIO_SAMPLE_RATE))
        if fade > 0:
            env = np.ones(len(pad), dtype=np.float32)
            env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
            pad *= env
        left[start:end] = pad
        right[start:end] = pad * 0.96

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
            pool.submit(lambda: asyncio.run(_save())).result(timeout=25)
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
    seconds_per_scene: float = 2.8,
    fps: int = REEL_FPS,
    width: int = REEL_WIDTH,
    height: int = REEL_HEIGHT,
    narration_text: Optional[str] = None,
    language: str = "English",
    enable_tts: bool = True,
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
                    needed_per_scene = (vo_dur + 0.8) / float(len(scene_paths))
                    seconds_per_scene = min(6.0, max(seconds_per_scene, needed_per_scene))

        total_duration = seconds_per_scene * len(scene_paths)
        ambient_wav = generate_ambient_synth_wav(total_duration + 0.5, str(tmp / "ambient.wav"))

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
        )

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
                    )
                    proc.stdin.write(arr.tobytes())
                    frame_idx += 1
            proc.stdin.close()
            stderr_bytes = proc.stderr.read() if proc.stderr else b""
            rc = proc.wait(timeout=120)
            if rc != 0:
                raise RuntimeError(
                    f"ffmpeg failed (exit {rc}): {stderr_bytes.decode(errors='ignore')[:400]}"
                )
        except Exception:
            proc.kill()
            raise

    return str(dest)
