#!/usr/bin/env python3
"""
watch.py - Live Stream Auto-Clipper Main Monitor (Twitch & YouTube)

Monitors Twitch channels or YouTube live streams, records live streams to segmented TS chunks
via Streamlink and FFmpeg, tracks live chat in 10-second buckets, detects engagement spikes,
and dispatches background clip jobs with faster-whisper subtitles and vertical 1080x1920 formatting.

Usage:
    python watch.py <channel_or_url> [options]
    python watch.py summit1g
    python watch.py https://www.youtube.com/live/qSyo5d-dVzA
"""

import os
import sys
import time
import socket
import random
import re
import argparse
import csv
import queue
import threading
import subprocess
from datetime import datetime
from typing import Optional, Dict, List, Tuple

from streamlink import Streamlink
from spikes import SpikeDetector
from clip import make_clip


def parse_stream_target(target: str) -> Tuple[str, str, str, str]:
    """
    Parses channel name or URL into (platform, identifier, full_stream_url, video_or_channel_id).
    Returns platform ('twitch' or 'youtube'), clean identifier (for files/logs), stream URL, and raw ID.
    """
    target = target.strip()
    if "youtube.com" in target or "youtu.be" in target:
        m = re.search(r"(?:live/|v=|youtu\.be/)([\w-]{11})", target)
        if m:
            video_id = m.group(1)
        else:
            video_id = target.split("/")[-1].split("?")[0]
        return "youtube", f"yt_{video_id}", f"https://www.youtube.com/watch?v={video_id}", video_id
    else:
        channel = (
            target.lower()
            .replace("https://", "")
            .replace("http://", "")
            .replace("www.twitch.tv/", "")
            .replace("twitch.tv/", "")
            .lstrip("#")
            .split("/")[0]
        )
        return "twitch", channel, f"https://www.twitch.tv/{channel}", channel


class Logger:
    def __init__(self, identifier: str):
        self.identifier = identifier
        self.log_dir = "logs"
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_file = os.path.join(self.log_dir, f"{identifier}.log")

    def log(self, message: str, level: str = "INFO"):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted = f"[{timestamp}] [{level}] {message}"
        print(formatted, flush=True)
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(formatted + "\n")
        except Exception:
            pass


class TimeSyncTracker:
    """
    Maintains synchronization between wall-clock epoch time and FFmpeg recorded video time (out_time_us).
    Handles ad-breaks and dropped frames.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.last_video_sec: float = 0.0
        self.last_wall_time: float = time.time()
        self.recording_started_epoch: float = time.time()

    def update(self, out_time_us: int):
        with self.lock:
            self.last_video_sec = max(0.0, out_time_us / 1_000_000.0)
            self.last_wall_time = time.time()

    def wall_epoch_to_video_sec(self, epoch: float) -> float:
        with self.lock:
            delta = self.last_wall_time - epoch
            est_video_sec = max(0.0, self.last_video_sec - delta)
            return est_video_sec

    def get_current_video_sec(self) -> float:
        with self.lock:
            return self.last_video_sec


class TwitchChatListener:
    """
    Connects anonymously to Twitch IRC via justinfan, counts PRIVMSG lines in
    clock-aligned 10-second buckets, and passes counts to spike detection.
    """

    def __init__(self, channel: str, message_callback, logger: Logger):
        self.channel = channel.lower().lstrip("#")
        self.message_callback = message_callback
        self.logger = logger
        self.running = False
        self.thread: Optional[threading.Thread] = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False

    def _run(self):
        while self.running:
            sock = None
            try:
                nick = f"justinfan{random.randint(10000, 99999)}"
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(10.0)
                self.logger.log(f"Connecting to Twitch IRC as {nick} for #{self.channel}...")
                sock.connect(("irc.chat.twitch.tv", 6667))

                sock.sendall(f"PASS oauth:none\r\nNICK {nick}\r\nJOIN #{self.channel}\r\n".encode("utf-8"))

                buffer = ""
                while self.running:
                    try:
                        data = sock.recv(4096)
                        if not data:
                            break
                        buffer += data.decode("utf-8", errors="ignore")
                        lines = buffer.split("\r\n")
                        buffer = lines.pop()

                        for line in lines:
                            if not line:
                                continue
                            if line.startswith("PING"):
                                sock.sendall(b"PONG :tmi.twitch.tv\r\n")
                            elif "PRIVMSG" in line and f"#{self.channel}" in line:
                                self.message_callback()
                    except socket.timeout:
                        try:
                            sock.sendall(b"PING :tmi.twitch.tv\r\n")
                        except Exception:
                            break
                    except Exception as e:
                        self.logger.log(f"Twitch IRC read error: {e}", "DEBUG")
                        break
            except Exception as e:
                self.logger.log(f"Twitch IRC connection error: {e}", "WARNING")
            finally:
                if sock:
                    try:
                        sock.close()
                    except Exception:
                        pass

            if self.running:
                time.sleep(3.0)


class YouTubeChatListener:
    """
    Connects to YouTube Live Chat via pytchat (no API key required),
    and counts incoming chat messages for spike detection.
    """

    def __init__(self, video_id: str, message_callback, logger: Logger):
        self.video_id = video_id
        self.message_callback = message_callback
        self.logger = logger
        self.running = False
        self.thread: Optional[threading.Thread] = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False

    def _run(self):
        try:
            import pytchat

            self.logger.log(f"Connecting to YouTube Live Chat for video ID: {self.video_id}...")
            chat = pytchat.create(video_id=self.video_id, interruptable=False)
            while self.running and chat.is_alive():
                for _ in chat.get().sync_items():
                    self.message_callback()
                time.sleep(1.0)
            if not chat.is_alive():
                self.logger.log("YouTube live chat stream is closed.", "INFO")
        except Exception as e:
            self.logger.log(f"YouTube chat listener error: {e}", "WARNING")


class SessionManager:
    def __init__(
        self,
        args,
        logger: Logger,
        platform: str,
        target_id: str,
        target_url: str,
        raw_id: str,
    ):
        self.args = args
        self.logger = logger
        self.platform = platform
        self.target_id = target_id
        self.target_url = target_url
        self.raw_id = raw_id

        self.time_tracker = TimeSyncTracker()
        self.clip_queue = queue.Queue()
        self.active_clip_ranges: List[Tuple[float, float]] = []
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

        # Directories
        self.date_time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_id = f"{self.target_id}-{self.date_time_str}"
        self.recordings_dir = os.path.join("recordings", self.session_id)
        self.chat_dir = "chat"
        self.clips_dir = "export"
        os.makedirs(self.recordings_dir, exist_ok=True)
        os.makedirs(self.chat_dir, exist_ok=True)
        os.makedirs(self.clips_dir, exist_ok=True)

        self.chat_csv_path = os.path.join(self.chat_dir, f"{self.session_id}.csv")
        self.segments_csv_path = os.path.join(self.recordings_dir, "segments.csv")

        # Spike detection
        self.detector = SpikeDetector(
            k=args.k,
            min_count=args.min_count,
            baseline_min=args.baseline_min,
            warmup_buckets=args.warmup_buckets,
        )

        # Chat bucket state
        self.current_bucket_epoch = int(time.time() // 10) * 10
        self.bucket_msg_count = 0
        self.total_msgs = 0
        self.clips_generated = 0

        # Cluster merging for real-time spikes
        self.pending_spike_cluster: List[Dict] = []
        self.cluster_last_spike_time: float = 0.0

        # Subprocesses
        self.streamlink_proc = None
        self.ffmpeg_proc = None

    def on_chat_message(self):
        with self.lock:
            self.bucket_msg_count += 1
            self.total_msgs += 1

    def _init_chat_csv(self):
        with open(self.chat_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "bucket_start",
                    "bucket_start_epoch",
                    "messages",
                    "baseline_mean",
                    "baseline_std",
                    "threshold",
                    "spike",
                ]
            )

    def _flush_bucket(self, epoch: int, count: int):
        bucket_start_str = datetime.fromtimestamp(epoch).strftime("%Y-%m-%d %H:%M:%S")
        is_spike, mean, std, threshold = self.detector.add_bucket(count)

        with open(self.chat_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    bucket_start_str,
                    f"{epoch:.1f}",
                    count,
                    f"{mean:.2f}",
                    f"{std:.2f}",
                    f"{threshold:.2f}",
                    1 if is_spike else 0,
                ]
            )

        if is_spike:
            self.logger.log(
                f"[SPIKE DETECTED] Time: {bucket_start_str} | Messages: {count} | "
                f"Threshold: {threshold:.1f} (Mean: {mean:.1f}, Std: {std:.1f})"
            )
            self._handle_spike(epoch, bucket_start_str, count)

    def _handle_spike(self, epoch: int, time_str: str, count: int):
        now = time.time()
        spike_info = {
            "epoch": epoch,
            "time_str": time_str,
            "count": count,
            "detected_at": now,
        }
        with self.lock:
            if not self.pending_spike_cluster:
                self.pending_spike_cluster = [spike_info]
                self.cluster_last_spike_time = now
            else:
                if now - self.cluster_last_spike_time <= 30.0:
                    self.pending_spike_cluster.append(spike_info)
                    self.cluster_last_spike_time = now
                else:
                    self._dispatch_cluster()
                    self.pending_spike_cluster = [spike_info]
                    self.cluster_last_spike_time = now

    def _check_pending_cluster_flush(self):
        with self.lock:
            if self.pending_spike_cluster:
                if time.time() - self.cluster_last_spike_time > 32.0:
                    self._dispatch_cluster()

    def _dispatch_cluster(self):
        if not self.pending_spike_cluster:
            return

        peak = max(self.pending_spike_cluster, key=lambda x: x["count"])
        peak_epoch = peak["epoch"]
        peak_count = peak["count"]
        cluster_len = len(self.pending_spike_cluster)
        self.pending_spike_cluster = []

        video_sec = self.time_tracker.wall_epoch_to_video_sec(peak_epoch)
        clip_start_sec = max(0.0, video_sec - 20.0)
        clip_duration = 30.0
        clip_end_sec = clip_start_sec + clip_duration

        time_tag = datetime.fromtimestamp(peak_epoch).strftime("%H%M%S")
        clip_filename = f"{self.target_id}-{self.date_time_str}-{time_tag}-{peak_count}msgs.mp4"
        clip_output_path = os.path.join(self.clips_dir, clip_filename)

        self.logger.log(
            f"[DISPATCH CLIP] Queuing peak moment ({peak_count} msgs across {cluster_len} buckets) "
            f"at video pos {video_sec:.1f}s -> {clip_filename}"
        )

        with self.lock:
            self.active_clip_ranges.append((clip_start_sec, clip_end_sec))

        self.clip_queue.put(
            {
                "recording_folder": self.recordings_dir,
                "start_sec": clip_start_sec,
                "duration": clip_duration,
                "output_path": clip_output_path,
                "model_name": self.args.model,
                "range": (clip_start_sec, clip_end_sec),
            }
        )

    def clip_worker(self):
        while not self.stop_event.is_set():
            try:
                task = self.clip_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            try:
                self.logger.log(f"[CLIP WORKER] Rendering {task['output_path']}...")
                res = make_clip(
                    recording_folder=task["recording_folder"],
                    start_sec=task["start_sec"],
                    duration=task["duration"],
                    output_path=task["output_path"],
                    model_name=task["model_name"],
                )
                if res and os.path.exists(res):
                    with self.lock:
                        self.clips_generated += 1
                    self.logger.log(f"[CLIP WORKER] Successfully rendered: {task['output_path']}")
                else:
                    self.logger.log(f"[CLIP WORKER] Failed to create {task['output_path']}", "WARNING")
            except Exception as e:
                self.logger.log(f"[CLIP WORKER] Exception: {e}", "ERROR")
            finally:
                with self.lock:
                    if task["range"] in self.active_clip_ranges:
                        self.active_clip_ranges.remove(task["range"])
                self.clip_queue.task_done()

    def cleanup_old_segments(self):
        keep_sec = self.args.keep_minutes * 60.0
        current_vid_sec = self.time_tracker.get_current_video_sec()
        cutoff_sec = current_vid_sec - keep_sec

        if cutoff_sec <= 0:
            return

        csv_path = self.segments_csv_path
        if not os.path.exists(csv_path):
            return

        with self.lock:
            locked_ranges = list(self.active_clip_ranges)

        try:
            with open(csv_path, "r", encoding="utf-8") as f:
                lines = f.readlines()

            for line in lines:
                parts = line.strip().split(",")
                if len(parts) >= 3:
                    seg_name = parts[0].strip()
                    try:
                        s_start = float(parts[1])
                        s_end = float(parts[2])
                    except ValueError:
                        continue

                    if s_end < cutoff_sec:
                        is_locked = any(
                            (s_end >= c_start and s_start <= c_end)
                            for c_start, c_end in locked_ranges
                        )
                        if not is_locked:
                            seg_path = (
                                seg_name
                                if os.path.isabs(seg_name)
                                else os.path.join(self.recordings_dir, seg_name)
                            )
                            if os.path.exists(seg_path):
                                try:
                                    os.remove(seg_path)
                                    self.logger.log(
                                        f"Deleted old segment: {os.path.basename(seg_path)}",
                                        "DEBUG",
                                    )
                                except Exception:
                                    pass
        except Exception as e:
            self.logger.log(f"Cleanup error: {e}", "DEBUG")

    def run_recording(self):
        self._init_chat_csv()

        worker_thread = threading.Thread(target=self.clip_worker, daemon=True)
        worker_thread.start()

        # Start platform-specific chat listener
        if self.platform == "youtube":
            chat_listener = YouTubeChatListener(
                video_id=self.raw_id,
                message_callback=self.on_chat_message,
                logger=self.logger,
            )
        else:
            chat_listener = TwitchChatListener(
                channel=self.raw_id,
                message_callback=self.on_chat_message,
                logger=self.logger,
            )
        chat_listener.start()

        # Build streamlink command based on platform
        streamlink_cmd = [
            sys.executable,
            "-m",
            "streamlink",
        ]
        if self.platform == "twitch":
            streamlink_cmd.append("--twitch-low-latency")

        streamlink_cmd.extend(["--stdout", self.target_url, self.args.quality])

        # FFmpeg segment muxer
        seg_pattern = os.path.join(self.recordings_dir, "seg_%05d.ts")
        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            "pipe:0",
            "-c",
            "copy",
            "-f",
            "segment",
            "-segment_time",
            "30",
            "-segment_list",
            self.segments_csv_path,
            "-segment_list_type",
            "csv",
            "-progress",
            "pipe:1",
            "-stats_period",
            "1",
            seg_pattern,
        ]

        self.logger.log(f"Starting stream recording for {self.target_id} ({self.platform.upper()})...")
        self.logger.log(f"Recordings folder: {self.recordings_dir}")
        self.logger.log(f"Chat log: {self.chat_csv_path}")

        try:
            self.streamlink_proc = subprocess.Popen(
                streamlink_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )

            self.ffmpeg_proc = subprocess.Popen(
                ffmpeg_cmd,
                stdin=self.streamlink_proc.stdout,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                universal_newlines=True,
                bufsize=1,
            )
            self.streamlink_proc.stdout.close()

            last_summary_time = time.time()
            start_wall_time = time.time()
            max_duration_sec = self.args.minutes * 60.0 if self.args.minutes > 0 else 0

            def read_progress():
                for line in self.ffmpeg_proc.stdout:
                    line = line.strip()
                    if line.startswith("out_time_us="):
                        try:
                            us = int(line.split("=")[1])
                            self.time_tracker.update(us)
                        except ValueError:
                            pass

            progress_thread = threading.Thread(target=read_progress, daemon=True)
            progress_thread.start()

            while not self.stop_event.is_set():
                time.sleep(1.0)
                now = time.time()

                if self.ffmpeg_proc.poll() is not None:
                    self.logger.log("FFmpeg process terminated.")
                    break
                if self.streamlink_proc.poll() is not None and self.streamlink_proc.returncode != 0:
                    self.logger.log("Streamlink process terminated.")
                    break

                if max_duration_sec > 0 and (now - start_wall_time) >= max_duration_sec:
                    self.logger.log(f"Reached specified limit of {self.args.minutes} minutes.")
                    break

                current_epoch_aligned = int(now // 10) * 10
                if current_epoch_aligned > self.current_bucket_epoch:
                    with self.lock:
                        count = self.bucket_msg_count
                        self.bucket_msg_count = 0
                        epoch_to_flush = self.current_bucket_epoch
                        self.current_bucket_epoch = current_epoch_aligned

                    self._flush_bucket(epoch_to_flush, count)

                self._check_pending_cluster_flush()

                if now - last_summary_time >= 60.0:
                    last_summary_time = now
                    rec_sec = self.time_tracker.get_current_video_sec()
                    m = int(rec_sec // 60)
                    s = int(rec_sec % 60)
                    q_size = self.clip_queue.qsize()
                    self.logger.log(
                        f"[SUMMARY] Recorded: {m:02d}m {s:02d}s | Total Chat: {self.total_msgs} msgs | "
                        f"Clips Made: {self.clips_generated} | Clip Queue: {q_size}"
                    )
                    self.cleanup_old_segments()

        except KeyboardInterrupt:
            self.logger.log("Stopping recording on user interrupt...")
        finally:
            self.stop_event.set()
            chat_listener.stop()

            if self.streamlink_proc and self.streamlink_proc.poll() is None:
                try:
                    self.streamlink_proc.terminate()
                except Exception:
                    pass

            if self.ffmpeg_proc and self.ffmpeg_proc.poll() is None:
                try:
                    self.ffmpeg_proc.terminate()
                    self.ffmpeg_proc.wait(timeout=5)
                except Exception:
                    pass

            self._dispatch_cluster()

            if not self.clip_queue.empty():
                self.logger.log(f"Finishing {self.clip_queue.qsize()} pending clip tasks...")
                self.clip_queue.join()

            self.logger.log(f"Session finished. Total clips: {self.clips_generated}.")


def poll_channel(url: str, streamlink_session: Streamlink) -> bool:
    """Checks if the stream is live using Streamlink Python API."""
    try:
        streams = streamlink_session.streams(url)
        return bool(streams)
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Live Stream Auto-Clipper - Continuous Monitor (Twitch & YouTube)"
    )
    parser.add_argument("channel", help="Twitch channel name or YouTube live URL/video ID")
    parser.add_argument(
        "--k",
        type=float,
        default=2.5,
        help="Std dev multiplier for spike detection (default: 2.5)",
    )
    parser.add_argument(
        "--min-count",
        type=int,
        default=15,
        help="Minimum messages in 10s bucket for a spike (default: 15)",
    )
    parser.add_argument(
        "--baseline-min",
        type=int,
        default=5,
        help="Minimum baseline threshold floor (default: 5)",
    )
    parser.add_argument(
        "--warmup-buckets",
        type=int,
        default=12,
        help="Number of initial 10s buckets before spike detection triggers (default: 12)",
    )
    parser.add_argument(
        "--quality",
        type=str,
        default="720p60,720p,best",
        help="Stream quality priority list (default: 720p60,720p,best)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="base",
        help="faster-whisper model (tiny, base, small; default: base)",
    )
    parser.add_argument(
        "--keep-minutes",
        type=int,
        default=15,
        help="Keep rolling .ts chunks for N minutes (default: 15)",
    )
    parser.add_argument(
        "--minutes",
        type=int,
        default=0,
        help="Total minutes to record (0 = until stream goes offline; default: 0)",
    )
    parser.add_argument(
        "--poll",
        type=int,
        default=60,
        help="Polling interval in seconds when stream is offline (default: 60)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Check stream status once and exit if offline",
    )

    args = parser.parse_args()
    platform, target_id, target_url, raw_id = parse_stream_target(args.channel)
    logger = Logger(target_id)

    session = Streamlink()
    logger.log(f"Auto-Clipper initialized for {platform.upper()}: {target_id}")
    logger.log(f"Stream URL: {target_url}")
    logger.log(
        f"Settings: k={args.k}, min-count={args.min_count}, baseline-min={args.baseline_min}, "
        f"keep-minutes={args.keep_minutes}, model={args.model}, quality='{args.quality}'"
    )

    while True:
        logger.log(f"Checking if {target_url} is live...")
        is_live = poll_channel(target_url, session)

        if is_live:
            logger.log(f"Stream '{target_id}' is LIVE! Starting recording session...")
            manager = SessionManager(
                args, logger, platform, target_id, target_url, raw_id
            )
            manager.run_recording()
            logger.log(f"Stream '{target_id}' went offline.")
        else:
            logger.log(f"Stream '{target_id}' is currently OFFLINE.")

        if args.once:
            logger.log("--once specified. Exiting.")
            break

        logger.log(f"Sleeping for {args.poll} seconds before next check...")
        try:
            time.sleep(args.poll)
        except KeyboardInterrupt:
            logger.log("Exiting on user interrupt.")
            break


if __name__ == "__main__":
    main()
