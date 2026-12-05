# Clean Clip — Automated Stream & YouTube Vertical Auto-Clipper

A 100% free, local-first automated clipper written in plain Python for Twitch live streams, YouTube live streams, and YouTube VODs.
**No paid cloud services or API keys required.**

---

## Features

- **YouTube VOD Auto-Clipper (`yt_clip.py`)**: Downloads any YouTube video via `yt-dlp`, scores 2-second RMS audio energy peaks + `faster-whisper` speech density, aligns clips to sentence boundaries, and exports `N` non-overlapping 9:16 vertical highlights.
- **Zero-Key Live Polling & Recording (`watch.py`)**: Continuously polls Twitch or YouTube Live via Streamlink and records live streams in lightweight 30-second `.ts` chunks with low-latency mode enabled.
- **Anonymous Chat Spike Detection (`spikes.py`)**: Connects anonymously to Twitch IRC (`irc.chat.twitch.tv:6667`) or YouTube Live chat, aggregates chat velocity in clock-aligned 10-second buckets, and identifies chat surges using rolling statistical standard deviation.
- **Automated Video-Chat Synchronization**: Tracks FFmpeg's `out_time_us` against wall-clock time so chat timestamps remain frame-synced with video even across ad breaks.
- **Whisper AI Karaoke Subtitles (`clip.py`)**: Transcribes speech locally using `faster-whisper` (`base` model with word-level timestamps) and burns readable ASS word-highlighted subtitles (white text, dark outline, yellow active word) plus companion `.srt` files.
- **Vertical 1080×1920 Framing & NVENC**: Supports `blur` (blurred darkened background + centered 16:9), `stacked` (facecam top + gameplay bottom with custom `--cam-crop`/`--game-crop`), and `crop` (9:16 center crop), using NVIDIA `h264_nvenc` with automatic `libx264` CPU fallback.
- **Low Overnight Disk Usage**: Automatically purges raw `.ts` chunks older than `--keep-minutes` (default 15 minutes) while locking chunks needed by queued clips.

---

## Quickstart

### 1. Prerequisites
- **Python 3.9+** (Windows, macOS, or Linux)
- **FFmpeg** installed and accessible in your system PATH.
  - Windows: `winget install ffmpeg`
  - macOS: `brew install ffmpeg`
  - Ubuntu/Debian: `sudo apt install ffmpeg`

### 2. Environment Setup
Clone or place all files in your folder, create a virtual environment, and install dependencies:

```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## YouTube VOD Auto-Clipping (`yt_clip.py`)

Generate `N` vertical 1080×1920 highlight clips automatically from any YouTube video URL or local MP4:

```powershell
# Auto-pick and render 10 vertical clips with blurred background:
python yt_clip.py "https://youtu.be/Sz1Dx4h2ldg" --num-clips 10

# Stacked facecam + gameplay layout with custom crop rectangles:
python yt_clip.py "https://youtu.be/Sz1Dx4h2ldg" --num-clips 10 --layout stacked --cam-crop "404:340:32:24" --game-crop "972:1080:474:0"

# Preview selected highlight timestamps without rendering MP4s:
python yt_clip.py "https://youtu.be/Sz1Dx4h2ldg" --num-clips 10 --dry-run
```

---

## Overnight Streaming Commands

### Twitch Streamer Overnight
To watch a Twitch streamer overnight:
```powershell
python watch.py <channel>
```
Example:
```powershell
python watch.py summit1g --k 2.5 --min-count 20 --keep-minutes 15 --quality "720p60,720p,best"
```

### YouTube Live Streamer Overnight (Zero API Key)
You can directly pass any YouTube live stream URL or video ID:
```powershell
python watch.py "https://www.youtube.com/live/qSyo5d-dVzA" --k 2.5 --min-count 150 --keep-minutes 15 --quality "720p60,720p,best"
```
*(Tip: YouTube live streams with thousands of active viewers often hit 100–300 messages per 10-second bucket; use `--min-count 100` to `--min-count 200` to capture true high-energy spikes).*

The script will:
1. Poll `twitch.tv/<channel>` every 60 seconds until they go live.
2. Automatically start recording when the stream goes live.
3. Track chat activity in real-time.
4. Auto-generate clips in `clips/` whenever an engagement spike occurs.
5. Automatically clean up older raw footage to keep disk usage low.
6. Return to polling if the stream ends or restarts.

---

### Running Multiple Streamers Overnight
You can monitor multiple channels concurrently by opening separate PowerShell / Terminal tabs:

```powershell
# Terminal 1:
python watch.py streamer1 --k 2.2 --min-count 12

# Terminal 2:
python watch.py streamer2 --k 2.5 --min-count 25

# Terminal 3:
python watch.py streamer3 --k 3.0 --min-count 40
```

Each session writes to its own isolated subfolders:
- Recordings: `recordings/<channel>-<timestamp>/`
- Chat logs: `chat/<channel>-<timestamp>.csv`
- Clips: `clips/<channel>-<timestamp>-<HHMMSS>-<N>msgs.mp4`
- Logs: `logs/<channel>.log`

---

## Tuning `--k` and `--min-count`

The auto-clipper flags a 10-second bucket as a spike when:
$$\text{messages} > \text{mean} + K \times \text{std\_dev} \quad\text{AND}\quad \text{messages} \ge \text{min\_count}$$

Here are tested settings based on channel size:

| Streamer Size | Average Viewers | Recommended `--k` | Recommended `--min-count` | Notes |
|---|---|---|---|---|
| **Small** | 50 – 500 | `2.0` | `8 – 12` | Catches sudden hype moments even with modest chat speed |
| **Medium** | 1,000 – 5,000 | `2.5` | `15 – 25` | Ideal default; filters regular chat chatter |
| **Large / Esports** | 10,000 – 50,000+ | `3.0 – 3.5` | `40 – 80` | Higher threshold ignores continuous hype spam, captures big plays |

### Testing & Tuning on Recorded Chat
You can test and tune parameters against any recorded chat CSV without needing to re-record:

```powershell
python spikes.py chat/streamer-20261118_230000.csv --k 2.0 --min-count 10
```

---

## Manual Clipping

If you already have a recording session in `recordings/<session>`, you can manually extract a clip at any timestamp:

```powershell
# Extracts 30s centered around the 180s mark (extracts from 160s to 190s):
python clip.py recordings/streamer-20261118_230000 --at 180 --out clips/manual_highlight.mp4

# To specify an exact start time:
python clip.py recordings/streamer-20261118_230000 --at 160 --is-start --duration 30 --out clips/exact.mp4
```

---

## CLI Options Reference

### `watch.py`
| Argument | Default | Description |
|---|---|---|
| `channel` | *(required)* | Twitch channel name |
| `--k` | `2.5` | Standard deviation multiplier for spike threshold |
| `--min-count` | `15` | Minimum messages in a 10s bucket to trigger a spike |
| `--baseline-min` | `5` | Minimum floor threshold |
| `--warmup-buckets`| `12` | Buckets (10s each, 2 mins total) before spike detection triggers |
| `--quality` | `"720p60,720p,best"` | Streamlink stream quality fallback list |
| `--model` | `"base"` | `faster-whisper` model (`tiny`, `base`, `small`) |
| `--keep-minutes` | `15` | Retain rolling raw .ts segments for N minutes |
| `--minutes` | `0` | Minutes to record (0 = until stream goes offline) |
| `--poll` | `60` | Polling interval in seconds while offline |
| `--once` | `False` | Check stream once and exit if offline |

---

## Project Structure

```
clean-clip/
├── .venv/               # Isolated virtual environment (gitignored)
├── chat/                # CSV logs of 10s bucket chat velocity (gitignored)
├── clips/               # Live-clipped vertical MP4s + .srt files (gitignored)
├── export/              # VOD/manual exported vertical MP4s + .srt files (gitignored)
├── logs/                # Session and summary logs (gitignored)
├── recordings/          # Rolling .ts segments & downloaded sources (gitignored)
├── clip.py              # Subclip extraction, Whisper STT, ASS karaoke & vertical rendering
├── spikes.py            # Spike detection algorithm & standalone analyzer
├── watch.py             # Live stream monitor, chat listener, recorder & coordinator
├── yt_clip.py           # YouTube VOD downloader, audio/speech scorer & batch clipper
├── requirements.txt     # Locked project dependencies
└── README.md            # Documentation
```
