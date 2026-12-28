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
import json
import re
import subprocess
import tempfile
import textwrap
import wave
from pathlib import Path
from typing import Any, Optional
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


def _fit_wrapped_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    base_font_size: int,
    max_width: int,
    max_lines: int = 2,
    min_font_size: int = 11,
) -> tuple[ImageFont.ImageFont | ImageFont.FreeTypeFont, int, list[str]]:
    """Shrink font & wrap text dynamically so lines never overflow `max_width`."""
    content = (text or "").strip()
    size = base_font_size
    chosen_font = _load_font(size)
    lines: list[str] = [content]
    while size >= min_font_size:
        chosen_font = _load_font(size)
        cols = max(10, int(max_width / max(6.0, size * 0.56)))
        lines = textwrap.wrap(content, width=cols)[:max_lines] or [""]
        widest = max((draw.textbbox((0, 0), ln, font=chosen_font)[2] for ln in lines), default=0)
        if widest <= max_width:
            break
        size -= max(1, int(round(size * 0.12)))
    return chosen_font, size, lines


def _build_scene_card(
    width: int,
    height: int,
    badge: str,
    headline: str,
    subtitle: str = "",
    watermark_text: Optional[str] = None,
    compact_mode: bool = False,
) -> Image.Image:
    """Pre-render subtle cinema vignette gradients, safe-margined chapter overlay, and watermark."""
    s = max(0.30, width / 1080.0)
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Bottom vignette gradient for high-contrast subtitles
    vig_start = int(height * 0.58)
    vig_span = max(1, height - vig_start)
    step = max(1, int(round(4 * s)))
    for y_row in range(vig_start, height, step):
        ratio = (y_row - vig_start) / float(vig_span)
        alpha_v = int(min(185, 185 * (ratio ** 1.35)))
        draw.rectangle((0, y_row, width, min(height, y_row + step)), fill=(8, 12, 24, alpha_v))

    badge_font = _load_font(max(11, int(round(25 * s))))
    pad_x = max(20, int(round(80 * s)))
    card_inner_pad = max(12, int(round(32 * s)))
    inner_x = pad_x + card_inner_pad
    max_text_w = max(80, width - 2 * inner_x)

    if compact_mode:
        # Top scrim so documentary chapter badge stays crisp while subtitles own the lower third
        top_lim = int(height * 0.24)
        for y_row in range(0, top_lim, step):
            ratio = 1.0 - (y_row / float(max(1, top_lim)))
            alpha_t = int(min(150, 150 * (ratio ** 1.4)))
            draw.rectangle((0, y_row, width, min(top_lim, y_row + step)), fill=(8, 12, 24, alpha_t))

        title_font, title_px, title_lines = _fit_wrapped_lines(
            draw,
            headline or "AI Agents",
            base_font_size=max(14, int(round(42 * s))),
            max_width=max_text_w,
            max_lines=2,
            min_font_size=max(11, int(round(22 * s))),
        )
        title_lh = max(16, int(round(title_px * 1.24)))
        panel_top = max(20, int(round(72 * s)))
        panel_h = max(32, int(round(68 * s))) + len(title_lines) * title_lh
        draw.rounded_rectangle(
            (pad_x, panel_top, width - pad_x, panel_top + panel_h),
            radius=max(8, int(round(24 * s))),
            fill=(15, 23, 42, 192),
            outline=(99, 102, 241, 200),
            width=max(1, int(round(2 * s))),
        )
        draw.text(
            (inner_x, panel_top + max(8, int(round(20 * s)))),
            badge,
            font=badge_font,
            fill=(129, 140, 248, 252),
        )
        if watermark_text and watermark_text.strip():
            wm_font = _load_font(max(10, int(round(23 * s))))
            wm_str = watermark_text.strip()
            wm_w = draw.textbbox((0, 0), wm_str, font=wm_font)[2]
            draw.text(
                (width - pad_x - card_inner_pad - wm_w, panel_top + max(8, int(round(20 * s)))),
                wm_str,
                font=wm_font,
                fill=(226, 232, 240, 215),
            )
        y = panel_top + max(20, int(round(54 * s)))
        for ln in title_lines:
            draw.text((inner_x, y), ln, font=title_font, fill=(248, 250, 252, 255))
            y += title_lh
    else:
        title_font, title_px, title_lines = _fit_wrapped_lines(
            draw,
            headline or "AI Agents in Action",
            base_font_size=max(15, int(round(48 * s))),
            max_width=max_text_w,
            max_lines=2,
            min_font_size=max(12, int(round(26 * s))),
        )
        sub_lines: list[str] = []
        sub_font = _load_font(max(11, int(round(30 * s))))
        sub_px = max(11, int(round(30 * s)))
        if subtitle and subtitle.strip():
            sub_font, sub_px, sub_lines = _fit_wrapped_lines(
                draw,
                subtitle,
                base_font_size=max(11, int(round(30 * s))),
                max_width=max_text_w,
                max_lines=3,
                min_font_size=max(10, int(round(20 * s))),
            )

        title_lh = max(18, int(round(title_px * 1.24)))
        sub_lh = max(14, int(round(sub_px * 1.32)))
        top_pad = max(26, int(round(92 * s)))
        panel_h = (
            top_pad
            + len(title_lines) * title_lh
            + (len(sub_lines) * sub_lh + max(8, int(round(20 * s))) if sub_lines else 0)
        )
        bottom_margin = max(40, int(round(145 * s)))
        panel_top = max(int(round(90 * s)), height - panel_h - bottom_margin)

        draw.rounded_rectangle(
            (pad_x, panel_top, width - pad_x, panel_top + panel_h),
            radius=max(10, int(round(28 * s))),
            fill=(15, 23, 42, 214),
            outline=(99, 102, 241, 220),
            width=max(1, int(round(3 * s))),
        )
        draw.text(
            (inner_x, panel_top + max(10, int(round(28 * s)))),
            badge,
            font=badge_font,
            fill=(129, 140, 248, 252),
        )
        if watermark_text and watermark_text.strip():
            wm_font = _load_font(max(10, int(round(23 * s))))
            wm_str = watermark_text.strip()
            wm_w = draw.textbbox((0, 0), wm_str, font=wm_font)[2]
            draw.text(
                (width - pad_x - card_inner_pad - wm_w, panel_top + max(10, int(round(28 * s)))),
                wm_str,
                font=wm_font,
                fill=(226, 232, 240, 215),
            )
        y = panel_top + max(24, int(round(72 * s)))
        for ln in title_lines:
            draw.text((inner_x, y), ln, font=title_font, fill=(248, 250, 252, 255))
            y += title_lh
        if sub_lines:
            y += max(4, int(round(10 * s)))
            for sln in sub_lines:
                draw.text((inner_x, y), sln, font=sub_font, fill=(226, 232, 240, 248))
                y += sub_lh

    return overlay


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


def _ass_ts(seconds: float) -> str:
    """Format seconds into ASS timestamp H:MM:SS.cs."""
    cs_total = max(0, int(round(seconds * 100.0)))
    hrs, rem = divmod(cs_total, 360000)
    mins, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def _ass_escape(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")").strip()


def _estimate_word_timings(narration_text: str, total_dur: float) -> list[dict[str, Any]]:
    """Fallback proportional word timings when WordBoundary JSON isn't present."""
    words = [w.strip() for w in narration_text.split() if w.strip()]
    if not words:
        return []
    usable = max(0.5, total_dur - 0.3)
    weights = [max(2, len(w)) for w in words]
    wsum = float(sum(weights))
    cursor = 0.08
    out: list[dict[str, Any]] = []
    for word, wt in zip(words, weights):
        dur = usable * (wt / wsum)
        out.append({"start": cursor, "end": cursor + dur, "text": word})
        cursor += dur
    return out


def _build_ass_subtitles(
    word_events: list[dict[str, Any]],
    dest_ass: str,
    width: int,
    height: int,
) -> str:
    """Build bold kinetic ASS subtitles inside Instagram's safe horizontal & vertical zone."""
    s = max(0.30, width / 1080.0)
    font_size = max(16, int(round(56 * s)))
    outline_px = max(2, int(round(5 * s)))
    margin_lr = max(36, int(round(128 * s)))
    margin_v = max(65, int(round(280 * s)))

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Kinetic,Arial,{font_size},&H00FFFFFF,&H0047D3FF,&H00120B07,&H90080C18,"
        f"-1,0,0,0,100,100,0,0,1,{outline_px},2,2,{margin_lr},{margin_lr},{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for ev in word_events:
        tok = _ass_escape(str(ev.get("text", "")))
        if not tok:
            continue
        item = {"start": float(ev["start"]), "end": float(ev["end"]), "text": tok}
        if cur:
            gap = item["start"] - cur[-1]["end"]
            cur_chars = sum(len(x["text"]) + 1 for x in cur)
            if len(cur) >= 3 or (cur_chars + len(tok) > 18) or gap > 0.35:
                chunks.append(cur)
                cur = []
        cur.append(item)
    if cur:
        chunks.append(cur)

    lines: list[str] = [header]
    prev_end = 0.0
    for grp in chunks:
        for active_idx, tok_ev in enumerate(grp):
            t0 = max(prev_end, tok_ev["start"])
            if active_idx + 1 < len(grp):
                t1 = max(t0 + 0.04, grp[active_idx + 1]["start"])
            else:
                t1 = max(t0 + 0.08, tok_ev["end"])
            prev_end = t1
            parts = []
            for j, w in enumerate(grp):
                if j == active_idx:
                    parts.append(r"{\c&H0047D3FF&}" + w["text"] + r"{\c&H00FFFFFF&}")
                else:
                    parts.append(w["text"])
            lines.append(
                f"Dialogue: 0,{_ass_ts(t0)},{_ass_ts(t1)},Kinetic,,0,0,0,,{' '.join(parts)}\n"
            )

    out_path = Path(dest_ass)
    out_path.write_text("".join(lines), encoding="utf-8")
    return str(out_path)


def _synthesize_voiceover(
    narration_text: str,
    language: str,
    dest_mp3: str,
) -> Optional[str]:
    """Generate natural Edge TTS MP3 plus WordBoundary timing sidecar for kinetic captions."""
    if not narration_text.strip():
        return None
    voice = VOICE_BY_LANGUAGE.get(language, "en-US-AndrewNeural")

    async def _save() -> list[dict[str, Any]]:
        import edge_tts

        comm = edge_tts.Communicate(narration_text.strip(), voice, boundary="WordBoundary")
        timings: list[dict[str, Any]] = []
        with open(dest_mp3, "wb") as audio_fh:
            async for chunk in comm.stream():
                ctype = chunk.get("type")
                if ctype == "audio" and chunk.get("data"):
                    audio_fh.write(chunk["data"])
                elif ctype == "WordBoundary":
                    start_s = float(chunk.get("offset", 0)) / 10_000_000.0
                    dur_s = float(chunk.get("duration", 0)) / 10_000_000.0
                    txt = str(chunk.get("text", "")).strip()
                    if txt:
                        timings.append(
                            {"start": start_s, "end": start_s + max(0.05, dur_s), "text": txt}
                        )
        return timings

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            timings = pool.submit(lambda: asyncio.run(_save())).result(timeout=45)
        p = Path(dest_mp3)
        if p.exists() and p.stat().st_size > 500:
            if timings:
                Path(f"{dest_mp3}.words.json").write_text(
                    json.dumps(timings), encoding="utf-8"
                )
            return str(p)
    except Exception:
        pass
    return None


def create_animated_reel(
    scene_paths: list[str],
    scene_captions: list[str],
    output_path: str,
    watermark_text: Optional[str] = None,
    seconds_per_scene: float = 6.8,
    fps: int = REEL_FPS,
    width: int = REEL_WIDTH,
    height: int = REEL_HEIGHT,
    narration_text: Optional[str] = None,
    language: str = "English",
    enable_tts: bool = True,
    scene_subtitles: Optional[list[str]] = None,
    scene_badges: Optional[list[str]] = None,
) -> str:
    """Render an animated 9:16 H.264 + AAC `.mp4` Reel with voice-synced kinetic captions."""
    if not scene_paths:
        raise ValueError("scene_paths must contain at least one image path")

    dest = Path(output_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        vo_path: Optional[str] = None
        vo_dur: Optional[float] = None
        if enable_tts and narration_text:
            vo_path = _synthesize_voiceover(
                narration_text, language, str(tmp / "voiceover.mp3")
            )
            if vo_path:
                vo_dur = _probe_audio_duration(vo_path, ffmpeg_exe)
                if vo_dur and vo_dur > 1.0:
                    needed_per_scene = (vo_dur + 1.2) / float(len(scene_paths))
                    seconds_per_scene = min(14.0, max(seconds_per_scene, needed_per_scene))

        total_scenes = len(scene_paths)
        fade_sec = round(min(0.40, seconds_per_scene * 0.14), 3) if total_scenes > 1 else 0.0
        target_total = seconds_per_scene * total_scenes
        raw_clip_dur = (target_total + (total_scenes - 1) * fade_sec) / float(total_scenes)
        frames_per_scene = max(6, int(round(raw_clip_dur * fps)))
        clip_dur = frames_per_scene / float(max(1, fps))
        if total_scenes > 1 and clip_dur <= fade_sec + 0.05:
            fade_sec = round(clip_dur * 0.2, 3)

        actual_video_dur = max(
            0.5, total_scenes * clip_dur - max(0, total_scenes - 1) * fade_sec
        )
        generate_ambient_synth_wav(
            actual_video_dur + 0.8,
            str(tmp / "ambient.wav"),
        )

        # Build voice-synced ASS kinetic captions whenever narration is present
        has_kinetic_captions = bool(narration_text and narration_text.strip())
        if has_kinetic_captions:
            words_sidecar = Path(f"{vo_path}.words.json") if vo_path else None
            word_events: list[dict[str, Any]] = []
            if words_sidecar and words_sidecar.exists():
                try:
                    word_events = json.loads(words_sidecar.read_text(encoding="utf-8"))
                except Exception:
                    word_events = []
            if not word_events:
                word_events = _estimate_word_timings(
                    narration_text or "", vo_dur or actual_video_dur
                )
            if word_events:
                _build_ass_subtitles(
                    word_events, str(tmp / "captions.ass"), width, height
                )
            else:
                has_kinetic_captions = False

        # Prepare LANCZOS-upscaled scenes + crisp chapter card PNGs (all motion rendered in C)
        large_w = int(round(width * 1.18))
        large_h = int(round(height * 1.18))
        ffmpeg_inputs: list[str] = []
        filter_parts: list[str] = []

        transitions = ("fade", "smoothleft", "dissolve", "smoothright")
        for s_idx, sp in enumerate(scene_paths):
            scene_jpg_name = f"scene_{s_idx}.jpg"
            with Image.open(sp) as im:
                _fit_cover(im, large_w, large_h).save(
                    tmp / scene_jpg_name, format="JPEG", quality=96
                )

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
            card_png_name = f"card_{s_idx}.png"
            _build_scene_card(
                width,
                height,
                badge=badge,
                headline=headline,
                subtitle=subtitle,
                watermark_text=watermark_text,
                compact_mode=has_kinetic_captions,
            ).save(tmp / card_png_name, format="PNG")

            ffmpeg_inputs.extend(
                [
                    "-i",
                    scene_jpg_name,
                    "-loop",
                    "1",
                    "-t",
                    f"{clip_dur:.3f}",
                    "-i",
                    card_png_name,
                ]
            )

            v_in = 2 * s_idx
            c_in = 2 * s_idx + 1
            denom = max(1, frames_per_scene - 1)
            mode = s_idx % 4
            if mode == 0:
                z_expr = f"1.0+0.09*on/{denom}"
                x_expr = f"(iw-iw/zoom)*on/{denom}"
                y_expr = "(ih-ih/zoom)*0.5"
            elif mode == 1:
                z_expr = f"1.09-0.09*on/{denom}"
                x_expr = "(iw-iw/zoom)*0.5"
                y_expr = f"(ih-ih/zoom)*on/{denom}"
            elif mode == 2:
                z_expr = f"1.0+0.09*on/{denom}"
                x_expr = f"(iw-iw/zoom)*(1-on/{denom})"
                y_expr = "(ih-ih/zoom)*0.5"
            else:
                z_expr = f"1.09-0.09*on/{denom}"
                x_expr = "(iw-iw/zoom)*0.5"
                y_expr = f"(ih-ih/zoom)*(1-on/{denom})"

            filter_parts.append(
                f"[{v_in}:v]format=rgb24,zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}'"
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
                tr = transitions[(s_idx - 1) % len(transitions)]
                filter_parts.append(
                    f"{cur_label}[sc{s_idx}]xfade=transition={tr}:duration={fade_sec:.3f}:offset={offset:.3f}{nxt_label}"
                )
                cur_label = nxt_label
            vxf_label = "[vxf]"

        bar_h = max(4, int(round(8 * max(0.35, width / 1080.0))))
        ass_stage = ",ass=captions.ass" if has_kinetic_captions else ""
        filter_parts.append(
            f"{vxf_label}drawbox=x=0:y=0:w=iw:h={bar_h}:color=#0f172a@0.70:t=fill,"
            f"drawbox=x=0:y=0:w='iw*min(1,t/{actual_video_dur:.3f})':h={bar_h}:color=#6366f1@0.95:t=fill"
            f"{ass_stage},format=yuv420p[vout]"
        )

        a_bg_idx = 2 * total_scenes
        ffmpeg_inputs.extend(["-i", "ambient.wav"])
        if vo_path:
            a_vo_idx = a_bg_idx + 1
            ffmpeg_inputs.extend(["-i", Path(vo_path).name])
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
            "superfast",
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
        res = subprocess.run(cmd, cwd=str(tmp), capture_output=True, text=True, timeout=300)
        if res.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed (exit {res.returncode}): {(res.stderr or '')[:500]}"
            )

    return str(dest)
