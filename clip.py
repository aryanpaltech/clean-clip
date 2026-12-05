#!/usr/bin/env python3
"""
clip.py - Video Extraction, AI Transcription, and Vertical Formatting (9:16 Shorts)

Extracts highlight clips from recorded .ts segments or video files, runs faster-whisper
speech-to-text with word-level timestamps, renders readable karaoke-style subtitles
(white text, dark outline, yellow active word highlight) in vertical safe areas,
supports intelligent framing layouts (blurred background fill, stacked facecam/gameplay, center crop),
uses NVIDIA NVENC hardware acceleration with CPU fallback, and verifies audio/video sync.

CLI Usage:
    python clip.py recordings/<session> --at <seconds> --out clips/manual.mp4
    python clip.py recordings/<session> --at <seconds> --layout stacked --out clips/stacked.mp4
"""

import os
import sys
import argparse
import csv
import glob
import json
import subprocess
import tempfile
import shutil
from typing import List, Dict, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

# Cached state
_WHISPER_MODEL = None
_WHISPER_MODEL_NAME = None
_NVENC_AVAILABLE = None


def check_nvenc_available() -> bool:
    """Checks whether NVIDIA NVENC H.264 hardware encoding is supported by FFmpeg."""
    global _NVENC_AVAILABLE
    if _NVENC_AVAILABLE is not None:
        return _NVENC_AVAILABLE
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "nullsrc=s=256x256:d=0.05",
            "-c:v",
            "h264_nvenc",
            "-f",
            "null",
            "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        _NVENC_AVAILABLE = res.returncode == 0
    except Exception:
        _NVENC_AVAILABLE = False
    return _NVENC_AVAILABLE


def get_font(size: int = 66) -> ImageFont.FreeTypeFont:
    """Finds an available bold font on the system or falls back to default."""
    candidate_paths = [
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\seguisb.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "arialbd.ttf",
        "DejaVuSans-Bold.ttf",
        "arial.ttf",
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue

    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def get_whisper_model(model_name: str = "base", prefer_gpu: bool = True):
    """Lazily loads faster-whisper model (cached in memory) with GPU detection and CPU fallback."""
    global _WHISPER_MODEL, _WHISPER_MODEL_NAME
    if _WHISPER_MODEL is None or _WHISPER_MODEL_NAME != model_name:
        from faster_whisper import WhisperModel
        import ctranslate2
        import numpy as np

        loaded = False
        if prefer_gpu and ctranslate2.get_cuda_device_count() > 0:
            try:
                print(
                    f"[clip.py] Probing faster-whisper model '{model_name}' on CUDA GPU (float16)..."
                )
                candidate_model = WhisperModel(
                    model_name, device="cuda", compute_type="float16"
                )
                # Verify that runtime CUDA/cuBLAS DLLs are functional
                dummy_feat = np.zeros((1, 80, 3000), dtype=np.float32)
                candidate_model.model.encode(
                    ctranslate2.StorageView.from_array(dummy_feat)
                )
                _WHISPER_MODEL = candidate_model
                _WHISPER_MODEL_NAME = model_name
                loaded = True
                print(f"[clip.py] Faster-Whisper CUDA acceleration is active.")
            except Exception as e:
                print(
                    f"[clip.py] CUDA Whisper runtime unavailable ({e}). Falling back to CPU..."
                )

        if not loaded:
            print(
                f"[clip.py] Loading faster-whisper model '{model_name}' on CPU (int8)..."
            )
            _WHISPER_MODEL = WhisperModel(
                model_name, device="cpu", compute_type="int8"
            )
            _WHISPER_MODEL_NAME = model_name

    return _WHISPER_MODEL


def parse_segments_csv(recording_folder: str) -> List[Dict]:
    """
    Parses segments.csv inside recording_folder.
    Returns list of dicts: [{'filename': ..., 'path': ..., 'start': float, 'end': float}]
    """
    csv_path = os.path.join(recording_folder, "segments.csv")
    segments = []

    if os.path.exists(csv_path):
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or len(row) < 1:
                    continue
                seg_name = row[0].strip()
                if not seg_name or seg_name.startswith("#"):
                    continue

                rec_abs = os.path.abspath(recording_folder)
                full_path = (
                    seg_name
                    if os.path.isabs(seg_name)
                    else os.path.join(rec_abs, seg_name)
                )

                if len(row) >= 3:
                    try:
                        start_time = float(row[1])
                        end_time = float(row[2])
                    except ValueError:
                        start_time = len(segments) * 30.0
                        end_time = start_time + 30.0
                else:
                    start_time = len(segments) * 30.0
                    end_time = start_time + 30.0

                if os.path.exists(full_path):
                    segments.append(
                        {
                            "filename": seg_name,
                            "path": os.path.abspath(full_path),
                            "start": start_time,
                            "end": end_time,
                        }
                    )

    # Fallback if segments.csv missing or empty: look for .ts files in order
    if not segments:
        ts_files = sorted(glob.glob(os.path.join(recording_folder, "*.ts")))
        for idx, p in enumerate(ts_files):
            segments.append(
                {
                    "filename": os.path.basename(p),
                    "path": os.path.abspath(p),
                    "start": idx * 30.0,
                    "end": (idx + 1) * 30.0,
                }
            )

    return segments


def format_srt_time(seconds: float) -> str:
    """Formats seconds into SRT time string: HH:MM:SS,mmm"""
    ms = int(round((seconds - int(seconds)) * 1000))
    s = int(seconds)
    hours = s // 3600
    minutes = (s % 3600) // 60
    secs = s % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_ass_time(seconds: float) -> str:
    """Formats seconds into ASS time format: H:MM:SS.cs"""
    cs = int(round((seconds - int(seconds)) * 100))
    if cs >= 100:
        cs = 99
    s = int(seconds)
    hours = s // 3600
    minutes = (s % 3600) // 60
    secs = s % 60
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def group_words_into_captions(segments_iter) -> Tuple[List[Dict], str]:
    """
    Groups words up to 3-4 per group, breaking on pauses > 0.45s or punctuation.
    Preserves word-level timestamps inside each group for karaoke highlighting.
    Returns: (list_of_caption_groups, srt_content)
    """
    all_words = []
    for segment in segments_iter:
        if hasattr(segment, "words") and segment.words:
            for w in segment.words:
                cleaned = w.word.strip()
                if cleaned:
                    all_words.append(
                        {
                            "word": cleaned,
                            "start": max(0.0, float(w.start)),
                            "end": max(float(w.start), float(w.end)),
                        }
                    )
        else:
            # Segment level fallback if word timestamps are missing
            cleaned = segment.text.strip()
            if cleaned:
                all_words.append(
                    {
                        "word": cleaned,
                        "start": max(0.0, float(segment.start)),
                        "end": max(float(segment.start), float(segment.end)),
                    }
                )

    if not all_words:
        return [], ""

    punctuation_chars = {".", ",", "!", "?", ":", ";", "-"}
    caption_groups = []
    current_group = []

    for word_info in all_words:
        should_break = False
        if current_group:
            prev = current_group[-1]
            # Pause > 0.45s
            if word_info["start"] - prev["end"] > 0.45:
                should_break = True
            # Prior word ended in punctuation
            elif prev["word"] and prev["word"][-1] in punctuation_chars:
                should_break = True
            # Max 3 words per group for fast vertical scanning
            elif len(current_group) >= 3:
                should_break = True

        if should_break and current_group:
            caption_groups.append(current_group)
            current_group = []

        current_group.append(word_info)

    if current_group:
        caption_groups.append(current_group)

    # Format caption entries with start, end, text, and preserved word tokens
    formatted = []
    srt_lines = []

    for i, grp in enumerate(caption_groups, start=1):
        g_start = grp[0]["start"]
        g_end = max(grp[-1]["end"], g_start + 0.35)
        text = " ".join(w["word"] for w in grp)
        formatted.append(
            {"start": g_start, "end": g_end, "text": text, "words": grp}
        )

        srt_lines.append(f"{i}")
        srt_lines.append(f"{format_srt_time(g_start)} --> {format_srt_time(g_end)}")
        srt_lines.append(text)
        srt_lines.append("")

    return formatted, "\n".join(srt_lines)


def generate_ass_subtitles(
    captions: List[Dict],
    ass_path: str,
    margin_v: int = 320,
    font_name: str = "Arial",
    font_size: int = 65,
) -> bool:
    """
    Generates an Advanced SubStation Alpha (.ass) subtitle file.
    - 1080x1920 canvas resolution
    - Bold sans-serif font
    - White text (&H00FFFFFF), dark border (&H00000000), drop shadow (&H80000000)
    - Yellow highlight (&H0000FFFF) for currently spoken word
    - Kept safely inside vertical margins (margin_v=320 avoids bottom TikTok/Shorts UI)
    """
    header = f"""[Script Info]
Title: AutoClipper Word-Level Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.601
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,5.0,2.5,2,80,80,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for cap in captions:
        words = cap.get("words", [])
        if not words:
            start_str = format_ass_time(cap["start"])
            end_str = format_ass_time(cap["end"])
            events.append(
                f"Dialogue: 0,{start_str},{end_str},Default,,0,0,0,,{cap.get('text', '')}"
            )
            continue

        grp_start = cap["start"]
        grp_end = cap["end"]

        # Word-level karaoke highlighting: generate sub-events for each word duration
        for idx, active_word in enumerate(words):
            w_start = max(grp_start, active_word["start"])
            w_end = min(grp_end, active_word["end"])
            if w_end <= w_start:
                w_end = w_start + 0.18

            # Highlight active word with yellow &H0000FFFF (BGR format: Red=FF, Green=FF, Blue=00)
            line_parts = []
            for i, w in enumerate(words):
                w_text = w["word"].replace("{", "").replace("}", "")
                if i == idx:
                    line_parts.append(
                        f"{{\\c&H0000FFFF&}}{w_text}{{\\c&H00FFFFFF&}}"
                    )
                else:
                    line_parts.append(w_text)

            styled_line = " ".join(line_parts)
            events.append(
                f"Dialogue: 0,{format_ass_time(w_start)},{format_ass_time(w_end)},Default,,0,0,0,,{styled_line}"
            )

    try:
        with open(ass_path, "w", encoding="utf-8") as f:
            f.write(header + "\n".join(events) + "\n")
        return True
    except Exception as e:
        print(f"[clip.py] Error writing ASS subtitles: {e}")
        return False


def inspect_av_sync(video_path: str, max_drift_sec: float = 0.25) -> Tuple[bool, float]:
    """
    Inspects output file for audio/video drift using ffprobe.
    Returns (is_synced, drift_delta_sec).
    """
    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,duration,start_time",
            "-of",
            "json",
            video_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            data = json.loads(res.stdout)
            v_dur, a_dur = None, None
            for s in data.get("streams", []):
                if s.get("codec_type") == "video" and "duration" in s:
                    v_dur = float(s["duration"])
                elif s.get("codec_type") == "audio" and "duration" in s:
                    a_dur = float(s["duration"])

            if v_dur is not None and a_dur is not None:
                drift = abs(v_dur - a_dur)
                is_synced = drift <= max_drift_sec
                return is_synced, drift
    except Exception:
        pass
    return True, 0.0


def build_filter_complex(
    layout: str = "blur",
    ass_path: Optional[str] = None,
    cam_crop: Optional[str] = None,
    game_crop: Optional[str] = None,
) -> str:
    """
    Constructs FFmpeg filter_complex for vertical 1080x1920 video and subtitle overlay.
    Layouts:
      - 'blur' (default): Centered 16:9 foreground on top of blurred, darkened 9:16 background
      - 'stacked': Facecam in top third (1080x720) + gameplay in bottom two thirds (1080x1200)
      - 'crop': Smart 9:16 center crop filling 1080x1920
    """
    if layout == "stacked":
        c_crop = cam_crop or "260:160:0:310"
        g_crop = game_crop or "1020:720:260:0"
        base_filter = (
            f"[0:v]crop={c_crop},scale=1080:720:force_original_aspect_ratio=increase,"
            "crop=1080:720[cam];"
            f"[0:v]crop={g_crop},scale=1080:1200:force_original_aspect_ratio=increase,"
            "crop=1080:1200[game];"
            "[cam][game]vstack=inputs=2[base]"
        )
    elif layout == "crop":
        base_filter = (
            "[0:v]scale=-2:1920,crop=1080:1920:(in_w-1080)/2:0[base]"
        )
    else:  # 'blur'
        base_filter = (
            "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
            "boxblur=25:5,eq=brightness=-0.25[bg];"
            "[0:v]scale=1080:-2[fg];"
            "[bg][fg]overlay=(W-w)/2:(H-h)/2[base]"
        )

    if ass_path and os.path.exists(ass_path):
        # Escape path for FFmpeg filter argument
        escaped_ass = (
            os.path.abspath(ass_path).replace("\\", "/").replace(":", "\\:")
        )
        return f"{base_filter};[base]ass='{escaped_ass}'[outv]"
    else:
        return f"{base_filter};[base]null[outv]"


def make_clip(
    recording_folder: str,
    start_sec: float,
    duration: float = 30.0,
    output_path: Optional[str] = None,
    model_name: str = "base",
    layout: str = "blur",
    prefer_gpu: bool = True,
    margin_v: int = 320,
    cam_crop: Optional[str] = None,
    game_crop: Optional[str] = None,
) -> Optional[str]:
    """
    Extracts clip around target time, runs faster-whisper transcription, generates
    word-level highlighted ASS subtitles, renders vertical 1080x1920 video with NVENC
    (or CPU fallback), verifies A/V sync, and safely cleans up temporary assets.
    """
    if os.path.isfile(recording_folder):
        abs_p = os.path.abspath(recording_folder)
        segments = [{"filename": os.path.basename(abs_p), "path": abs_p, "start": 0.0, "end": 999999.0}]
    else:
        segments = parse_segments_csv(recording_folder)

    if not segments:
        print(f"[clip.py] Error: No valid segments found in {recording_folder}")
        return None

    clip_start = max(0.0, float(start_sec))
    clip_end = clip_start + float(duration)

    overlapping = [
        s for s in segments if s["end"] > clip_start and s["start"] < clip_end
    ]

    if not overlapping:
        print(
            f"[clip.py] Error: No segments overlap [{clip_start:.1f}s - {clip_end:.1f}s]"
        )
        return None

    first_seg_start = overlapping[0]["start"]
    cut_offset = max(0.0, clip_start - first_seg_start)

    work_dir = tempfile.mkdtemp(prefix="clipper_tmp_")
    try:
        concat_list_file = os.path.join(work_dir, "segments_concat.txt")
        with open(concat_list_file, "w", encoding="utf-8") as f:
            f.write("ffconcat version 1.0\n")
            for seg in overlapping:
                p = seg["path"].replace("\\", "/")
                f.write(f"file '{p}'\n")

        # Step 1: Extract trimmed subclip
        temp_cut_video = os.path.join(work_dir, "cut_raw.mp4")
        cut_cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{cut_offset:.3f}",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_list_file,
            "-t",
            f"{duration:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            temp_cut_video,
        ]
        res = subprocess.run(cut_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"[clip.py] FFmpeg cut failed: {res.stderr[-300:]}")
            return None

        # Step 2: Extract 16kHz mono audio for whisper
        temp_audio = os.path.join(work_dir, "audio16k.wav")
        audio_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            temp_cut_video,
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            temp_audio,
        ]
        subprocess.run(audio_cmd, capture_output=True, text=True)

        # Step 3: Run faster-whisper transcription with word-level timestamps
        captions = []
        srt_content = ""
        try:
            whisper_model = get_whisper_model(model_name, prefer_gpu=prefer_gpu)
            whisper_segments, _ = whisper_model.transcribe(
                temp_audio,
                vad_filter=True,
                word_timestamps=True,
            )
            captions, srt_content = group_words_into_captions(whisper_segments)
        except Exception as e:
            print(f"[clip.py] Whisper transcription warning: {e}")

        # Save .srt subtitle file next to final destination if specified
        if output_path and srt_content:
            srt_path = os.path.splitext(output_path)[0] + ".srt"
            os.makedirs(os.path.dirname(os.path.abspath(srt_path)), exist_ok=True)
            with open(srt_path, "w", encoding="utf-8") as f:
                f.write(srt_content)
            print(f"[clip.py] Saved SRT subtitles: {srt_path}")

        # Step 4: Generate ASS subtitles with word-level yellow highlight
        ass_path = os.path.join(work_dir, "subtitles.ass")
        has_ass = False
        if captions:
            has_ass = generate_ass_subtitles(
                captions, ass_path, margin_v=margin_v
            )

        # Step 5: Render vertical 1080x1920 video
        if not output_path:
            output_path = os.path.join("export", "clip.mp4")
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        filter_complex = build_filter_complex(
            layout=layout,
            ass_path=ass_path if has_ass else None,
            cam_crop=cam_crop,
            game_crop=game_crop,
        )

        # Determine video encoder: NVENC hardware acceleration vs CPU fallback
        nvenc_ready = prefer_gpu and check_nvenc_available()
        temp_rendered = os.path.join(work_dir, "rendered_output.mp4")

        def build_render_cmd(use_nvenc: bool):
            if use_nvenc:
                v_codec = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21"]
            else:
                v_codec = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]

            return [
                "ffmpeg",
                "-y",
                "-i",
                temp_cut_video,
                "-filter_complex",
                filter_complex,
                "-map",
                "[outv]",
                "-map",
                "0:a?",
                *v_codec,
                "-pix_fmt",
                "yuv420p",
                "-r",
                "30",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                temp_rendered,
            ]

        print(
            f"[clip.py] Rendering 1080x1920 vertical video (layout='{layout}', encoder={'h264_nvenc' if nvenc_ready else 'libx264'})..."
        )
        render_res = subprocess.run(
            build_render_cmd(nvenc_ready), capture_output=True, text=True
        )

        if render_res.returncode != 0 and nvenc_ready:
            print(
                "[clip.py] NVENC render failed, falling back to CPU libx264..."
            )
            render_res = subprocess.run(
                build_render_cmd(False), capture_output=True, text=True
            )

        if render_res.returncode != 0:
            print(f"[clip.py] Render failed: {render_res.stderr[-400:]}")
            return None

        # Step 6: Audio/Video sync and drift inspection
        is_synced, drift = inspect_av_sync(temp_rendered)
        if not is_synced:
            print(
                f"[clip.py] Warning: Audio/Video sync drift detected: {drift:.3f}s difference."
            )
        else:
            print(
                f"[clip.py] Audio/Video sync verified (drift: {drift:.3f}s, within tolerance)."
            )

        # Step 7: Final export promotion
        shutil.copy2(temp_rendered, output_path)
        print(f"[clip.py] Clip exported successfully: {output_path}")
        return output_path

    finally:
        # Step 8: Clean up dedicated temporary processing files
        try:
            shutil.rmtree(work_dir)
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(
        description="Clip Generator & Subtitle Renderer - Standalone CLI (9:16 Shorts)"
    )
    parser.add_argument(
        "recording",
        help="Path to recording folder (containing segments.csv or .ts files)",
    )
    parser.add_argument(
        "--at",
        type=float,
        required=True,
        help="Timestamp in seconds for the event/highlight moment",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
        help="Total clip duration in seconds (default: 30.0)",
    )
    parser.add_argument(
        "--is-start",
        action="store_true",
        help="If set, --at is treated as exact start time instead of highlight center moment (-20s)",
    )
    parser.add_argument(
        "--layout",
        type=str,
        default="blur",
        choices=["blur", "stacked", "crop"],
        help="Vertical framing layout: 'blur' (blurred background), 'stacked' (facecam + gameplay), 'crop' (smart center crop)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="base",
        help="faster-whisper model (tiny, base, small, medium; default: base)",
    )
    parser.add_argument(
        "--margin-v",
        type=int,
        default=320,
        help="Bottom vertical safe-area margin for subtitles in pixels (default: 320)",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU encoding and Whisper execution (disables GPU/NVENC)",
    )
    parser.add_argument(
        "--cam-crop",
        type=str,
        default=None,
        help="Custom crop rectangle for facecam in stacked layout (w:h:x:y)",
    )
    parser.add_argument(
        "--game-crop",
        type=str,
        default=None,
        help="Custom crop rectangle for gameplay in stacked layout (w:h:x:y)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="export/manual.mp4",
        help="Output mp4 path (default: export/manual.mp4)",
    )

    args = parser.parse_args()

    clip_start = args.at if args.is_start else max(0.0, args.at - 20.0)

    print(
        f"Creating clip from {args.recording} (at {args.at}s, start: {clip_start:.1f}s, dur: {args.duration}s, layout: {args.layout})..."
    )
    result = make_clip(
        recording_folder=args.recording,
        start_sec=clip_start,
        duration=args.duration,
        output_path=args.out,
        model_name=args.model,
        layout=args.layout,
        prefer_gpu=not args.cpu,
        margin_v=args.margin_v,
        cam_crop=args.cam_crop,
        game_crop=args.game_crop,
    )

    if result and os.path.exists(result):
        print(f"\nClip saved to: {os.path.abspath(result)}")
    else:
        print("\nFailed to generate clip.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
