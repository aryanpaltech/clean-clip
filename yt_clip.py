#!/usr/bin/env python3
"""
yt_clip.py - Automated YouTube VOD Highlight Clipper (9:16 Vertical Shorts)

Downloads a YouTube video (or reads a local video file), analyzes audio energy spikes
and speech timestamps with faster-whisper, selects the top N non-overlapping highlight
moments aligned to sentence boundaries, and renders vertical 1080x1920 clips with
karaoke subtitles via clip.py.

CLI Usage:
    python yt_clip.py "https://youtu.be/Sz1Dx4h2ldg" --num-clips 10
    python yt_clip.py "https://youtu.be/Sz1Dx4h2ldg" --layout stacked --cam-crop "404:340:32:24" --game-crop "972:1080:474:0"
    python yt_clip.py recordings/yt_Sz1Dx4h2ldg/source.mp4 --num-clips 5 --dry-run
"""

import argparse
import json
import os
import re
import subprocess
import sys
import wave
from typing import Dict, List, Optional, Tuple

import numpy as np

from clip import get_whisper_model, make_clip


def extract_youtube_id(url: str) -> str:
    """Extracts the 11-character YouTube video ID from standard/short URLs."""
    m = re.search(r"(?:v=|live/|youtu\.be/|shorts/)([\w-]{11})", url)
    if m:
        return m.group(1)
    cleaned = url.rstrip("/").split("/")[-1].split("?")[0]
    return re.sub(r"[^\w-]", "_", cleaned) or "video"


def download_youtube_video(url: str, out_dir: str, force: bool = False) -> str:
    """Downloads a YouTube video at up to 1080p MP4 using yt-dlp."""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "source.mp4")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0 and not force:
        print(f"[yt_clip.py] Using existing download: {out_path}")
        return out_path

    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "-f",
        "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
        "--merge-output-format",
        "mp4",
        "-o",
        out_path,
        url,
    ]
    print(f"[yt_clip.py] Downloading {url} -> {out_path} ...")
    res = subprocess.run(cmd)
    if res.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError(f"yt-dlp failed to download {url}")
    return out_path


def get_video_duration(video_path: str) -> float:
    """Returns video duration in seconds via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        video_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    return float(data["format"]["duration"])


def extract_audio_and_energy(
    video_path: str, cache_dir: str, bin_sec: int = 2
) -> Tuple[str, List[Dict]]:
    """Extracts 16kHz mono WAV and computes RMS audio energy bins."""
    os.makedirs(cache_dir, exist_ok=True)
    wav_path = os.path.join(cache_dir, "audio16k.wav")
    energy_path = os.path.join(cache_dir, "energy.json")

    if not os.path.exists(wav_path):
        print(f"[yt_clip.py] Extracting 16kHz mono audio for analysis...")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                video_path,
                "-vn",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                wav_path,
            ],
            check=True,
            capture_output=True,
        )

    if os.path.exists(energy_path):
        with open(energy_path, "r", encoding="utf-8") as f:
            return wav_path, json.load(f)

    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    win = sr * bin_sec
    n_bins = len(samples) // win
    if n_bins == 0:
        return wav_path, []

    rms = np.sqrt(
        np.mean(samples[: n_bins * win].reshape(n_bins, win) ** 2, axis=1)
    )
    energy = [{"t": i * bin_sec, "rms": float(r)} for i, r in enumerate(rms)]
    with open(energy_path, "w", encoding="utf-8") as f:
        json.dump(energy, f)
    return wav_path, energy


def transcribe_video(
    wav_path: str,
    cache_dir: str,
    model_name: str = "base",
    prefer_gpu: bool = True,
) -> List[Dict]:
    """Runs faster-whisper on full audio and caches segment timestamps."""
    transcript_path = os.path.join(cache_dir, "transcript.json")
    if os.path.exists(transcript_path):
        with open(transcript_path, "r", encoding="utf-8") as f:
            return json.load(f)

    model = get_whisper_model(model_name, prefer_gpu=prefer_gpu)
    segments_iter, _ = model.transcribe(
        wav_path, vad_filter=True, word_timestamps=False
    )
    segments = [
        {"start": float(s.start), "end": float(s.end), "text": s.text.strip()}
        for s in segments_iter
        if s.text.strip()
    ]
    with open(transcript_path, "w", encoding="utf-8") as f:
        json.dump(segments, f, indent=2)
    return segments


def _snap_window_to_transcript(
    center_t: float,
    target_dur: float,
    total_dur: float,
    segments: List[Dict],
    min_start: float,
) -> Tuple[float, float, str]:
    """Aligns a highlight window around center_t to nearby sentence boundaries."""
    raw_start = max(min_start, center_t - target_dur * 0.45)
    raw_end = min(total_dur, raw_start + target_dur)

    if segments:
        # Snap start to the earliest segment overlapping [raw_start - 3s, raw_start + 4s]
        start_candidates = [
            s["start"]
            for s in segments
            if s["start"] >= min_start and abs(s["start"] - raw_start) <= 4.0
        ]
        if start_candidates:
            raw_start = min(start_candidates)

        # Snap end to a segment end near raw_start + target_dur
        ideal_end = min(total_dur, raw_start + target_dur)
        end_candidates = [
            s["end"]
            for s in segments
            if s["end"] > raw_start + 20.0 and abs(s["end"] - ideal_end) <= 6.0
        ]
        if end_candidates:
            raw_end = max(end_candidates)

    dur = max(20.0, min(55.0, raw_end - raw_start))
    if raw_start + dur > total_dur:
        raw_start = max(min_start, total_dur - dur)

    snippet = " ".join(
        s["text"]
        for s in segments
        if s["end"] > raw_start and s["start"] < raw_start + dur
    )
    return round(raw_start, 1), round(dur, 1), snippet[:140]


def select_highlights(
    energy: List[Dict],
    segments: List[Dict],
    total_dur: float,
    num_clips: int = 10,
    target_dur: float = 36.0,
    skip_intro: float = 25.0,
    min_gap: float = 15.0,
) -> List[Dict]:
    """
    Scores candidate windows across the video using audio energy surges and
    speech density, returning `num_clips` non-overlapping highlights sorted chronologically.
    """
    if not energy:
        step = max(target_dur + min_gap, (total_dur - skip_intro) / max(1, num_clips))
        return [
            {
                "start": round(skip_intro + i * step, 1),
                "duration": target_dur,
                "score": 1.0,
                "preview": "",
            }
            for i in range(num_clips)
            if skip_intro + i * step + 15.0 < total_dur
        ]

    rms_vals = np.array([b["rms"] for b in energy], dtype=np.float32)
    mean_rms = float(np.mean(rms_vals))
    std_rms = float(np.std(rms_vals)) or 1e-6

    # Score every 10-second sliding window (5 bins of 2s)
    candidates = []
    win_bins = 5
    for i in range(0, max(1, len(energy) - win_bins + 1)):
        t0 = float(energy[i]["t"])
        if t0 < skip_intro or t0 + 15.0 > total_dur:
            continue
        slice_rms = rms_vals[i : i + win_bins]
        avg_z = (float(np.mean(slice_rms)) - mean_rms) / std_rms
        peak_z = (float(np.max(slice_rms)) - mean_rms) / std_rms

        # Count transcript words / exclamation intensity in the 30s surrounding window
        w_start, w_end = max(skip_intro, t0 - 10.0), min(total_dur, t0 + 25.0)
        words_in_win = sum(
            len(s["text"].split())
            for s in segments
            if s["end"] > w_start and s["start"] < w_end
        )
        exclaim_bonus = sum(
            s["text"].count("!") + s["text"].count("?")
            for s in segments
            if s["end"] > w_start and s["start"] < w_end
        ) * 0.15
        speech_score = min(words_in_win / 60.0, 1.5) + exclaim_bonus

        score = 0.55 * peak_z + 0.45 * avg_z + 0.35 * speech_score
        candidates.append((score, t0 + 5.0))

    candidates.sort(reverse=True, key=lambda x: x[0])

    chosen: List[Dict] = []
    for score, center_t in candidates:
        if len(chosen) >= num_clips:
            break
        start, dur, preview = _snap_window_to_transcript(
            center_t, target_dur, total_dur, segments, skip_intro
        )
        end = start + dur

        overlaps = any(
            not (end + min_gap <= c["start"] or start >= c["end"] + min_gap)
            for c in chosen
        )
        if overlaps:
            continue

        chosen.append(
            {
                "start": start,
                "end": round(end, 1),
                "duration": dur,
                "score": round(float(score), 3),
                "preview": preview,
            }
        )

    chosen.sort(key=lambda c: c["start"])
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated YouTube VOD Highlight Clipper (9:16 Vertical Shorts)"
    )
    parser.add_argument(
        "target",
        help="YouTube video URL/ID or path to local video file",
    )
    parser.add_argument(
        "--num-clips",
        type=int,
        default=10,
        help="Number of highlight clips to generate (default: 10)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=36.0,
        help="Target duration per clip in seconds (default: 36.0)",
    )
    parser.add_argument(
        "--skip-intro",
        type=float,
        default=25.0,
        help="Skip first N seconds when selecting highlights (default: 25.0)",
    )
    parser.add_argument(
        "--layout",
        type=str,
        default="blur",
        choices=["blur", "stacked", "crop"],
        help="Vertical framing layout (default: blur)",
    )
    parser.add_argument(
        "--cam-crop",
        type=str,
        default=None,
        help="Facecam crop rectangle for stacked layout (w:h:x:y)",
    )
    parser.add_argument(
        "--game-crop",
        type=str,
        default=None,
        help="Gameplay crop rectangle for stacked layout (w:h:x:y)",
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
        help="Bottom vertical subtitle safe margin in pixels (default: 320)",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU execution (disables CUDA/NVENC)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory (default: export/<video_id>)",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download YouTube video even if cached locally",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze and print selected highlight timestamps without rendering MP4s",
    )

    args = parser.parse_args()
    prefer_gpu = not args.cpu

    if os.path.isfile(args.target):
        video_path = os.path.abspath(args.target)
        video_id = os.path.splitext(os.path.basename(video_path))[0]
        if video_id == "source":
            video_id = os.path.basename(os.path.dirname(video_path))
        work_cache = os.path.dirname(video_path)
    else:
        video_id = extract_youtube_id(args.target)
        work_cache = os.path.join("recordings", f"yt_{video_id}")
        video_path = download_youtube_video(
            args.target, work_cache, force=args.force_download
        )

    out_dir = args.out_dir or os.path.join("export", video_id)
    os.makedirs(out_dir, exist_ok=True)

    total_dur = get_video_duration(video_path)
    wav_path, energy = extract_audio_and_energy(video_path, work_cache)
    segments = transcribe_video(
        wav_path, work_cache, model_name=args.model, prefer_gpu=prefer_gpu
    )

    highlights = select_highlights(
        energy=energy,
        segments=segments,
        total_dur=total_dur,
        num_clips=args.num_clips,
        target_dur=args.duration,
        skip_intro=args.skip_intro,
    )

    print(f"\n[yt_clip.py] Selected {len(highlights)} highlights from {video_path} ({total_dur:.1f}s):")
    for idx, h in enumerate(highlights, start=1):
        print(
            f"  #{idx:02d}: {h['start']:6.1f}s - {h['end']:6.1f}s ({h['duration']:4.1f}s) "
            f"[score={h['score']:.2f}] {h['preview']}"
        )

    if args.dry_run:
        return

    for idx, h in enumerate(highlights, start=1):
        out_path = os.path.join(out_dir, f"clip_{idx:02d}.mp4")
        print(f"\n[yt_clip.py] Rendering clip {idx}/{len(highlights)} -> {out_path}")
        make_clip(
            recording_folder=video_path,
            start_sec=h["start"],
            duration=h["duration"],
            output_path=out_path,
            model_name=args.model,
            layout=args.layout,
            prefer_gpu=prefer_gpu,
            margin_v=args.margin_v,
            cam_crop=args.cam_crop,
            game_crop=args.game_crop,
        )


if __name__ == "__main__":
    main()
