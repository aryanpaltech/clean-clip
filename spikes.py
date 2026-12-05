#!/usr/bin/env python3
"""
spikes.py - Chat Spike Detection for Twitch Live Stream Auto-Clipper

Detects chat activity surges using rolling mean and standard deviation.
Merges spikes occurring within 30 seconds into a single highlight moment.

CLI Usage:
    python spikes.py chat/<file>.csv --k 2.0 --min-count 10
"""

import sys
import argparse
import csv
import math
from typing import List, Dict, Optional, Tuple


class SpikeDetector:
    def __init__(
        self,
        k: float = 2.5,
        min_count: int = 15,
        baseline_min: int = 5,
        warmup_buckets: int = 12,
        window_size: int = 30,
        merge_window_sec: float = 30.0,
    ):
        self.k = float(k)
        self.min_count = int(min_count)
        self.baseline_min = int(baseline_min)
        self.warmup_buckets = int(warmup_buckets)
        self.window_size = int(window_size)
        self.merge_window_sec = float(merge_window_sec)

        # History of counts: list of ints
        self.history: List[int] = []

    def calculate_stats(self) -> Tuple[float, float, float]:
        """
        Calculates (mean, std_dev, threshold) using previous up to `window_size` buckets.
        """
        if not self.history:
            return 0.0, 0.0, float(self.min_count)

        recent = self.history[-self.window_size :]
        n = len(recent)
        mean = sum(recent) / n

        if n > 1:
            variance = sum((x - mean) ** 2 for x in recent) / (n - 1)
            std_dev = math.sqrt(variance)
        else:
            std_dev = 0.0

        effective_std = max(std_dev, 0.0)
        threshold = max(mean + self.k * effective_std, float(self.baseline_min))
        return mean, std_dev, threshold

    def add_bucket(
        self,
        count: int,
    ) -> Tuple[bool, float, float, float]:
        """
        Adds a new bucket count and checks if it's a spike.
        A bucket is flagged as a spike when:
          - count > mean + K * std_dev of the previous 30 buckets
          - count >= min_count
          - at least warmup_buckets have already been recorded

        Returns: (is_spike, mean, std_dev, threshold)
        """
        mean, std_dev, threshold = self.calculate_stats()
        is_warm = len(self.history) >= self.warmup_buckets

        is_spike = False
        if is_warm and count >= self.min_count and count > threshold:
            is_spike = True

        self.history.append(count)
        return is_spike, mean, std_dev, threshold


def merge_spikes(
    spikes: List[Dict], merge_window_sec: float = 30.0
) -> List[Dict]:
    """
    Merges spikes within `merge_window_sec` into one moment,
    keeping the bucket with the highest message count.
    Each item in spikes is a dict with at least:
        {'bucket_start_epoch': float, 'messages': int, ...}
    """
    if not spikes:
        return []

    # Sort chronologically by bucket_start_epoch
    sorted_spikes = sorted(spikes, key=lambda x: x["bucket_start_epoch"])
    merged: List[Dict] = []
    current_cluster: List[Dict] = [sorted_spikes[0]]

    for item in sorted_spikes[1:]:
        prev_time = current_cluster[-1]["bucket_start_epoch"]
        curr_time = item["bucket_start_epoch"]

        if curr_time - prev_time <= merge_window_sec:
            current_cluster.append(item)
        else:
            # Pick the peak from current cluster
            peak = max(current_cluster, key=lambda x: x["messages"])
            peak_copy = dict(peak)
            peak_copy["cluster_size"] = len(current_cluster)
            peak_copy["cluster_start"] = current_cluster[0]["bucket_start_epoch"]
            peak_copy["cluster_end"] = current_cluster[-1]["bucket_start_epoch"]
            merged.append(peak_copy)
            current_cluster = [item]

    if current_cluster:
        peak = max(current_cluster, key=lambda x: x["messages"])
        peak_copy = dict(peak)
        peak_copy["cluster_size"] = len(current_cluster)
        peak_copy["cluster_start"] = current_cluster[0]["bucket_start_epoch"]
        peak_copy["cluster_end"] = current_cluster[-1]["bucket_start_epoch"]
        merged.append(peak_copy)

    return merged


def process_csv(
    csv_path: str,
    k: float = 2.5,
    min_count: int = 15,
    baseline_min: int = 5,
    warmup_buckets: int = 12,
    window_size: int = 30,
    merge_window_sec: float = 30.0,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Reads a chat CSV file, recalculates/evaluates spike metrics,
    and returns (all_spikes, merged_spikes).
    """
    detector = SpikeDetector(
        k=k,
        min_count=min_count,
        baseline_min=baseline_min,
        warmup_buckets=warmup_buckets,
        window_size=window_size,
        merge_window_sec=merge_window_sec,
    )

    all_spikes: List[Dict] = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                start_str = row.get("bucket_start", "")
                epoch = float(row.get("bucket_start_epoch", 0.0))
                msgs = int(row.get("messages", 0))
            except (ValueError, KeyError):
                continue

            is_spike, mean, std, threshold = detector.add_bucket(msgs)
            record = {
                "bucket_start": start_str,
                "bucket_start_epoch": epoch,
                "messages": msgs,
                "mean": mean,
                "std": std,
                "threshold": threshold,
                "spike": is_spike,
            }
            if is_spike:
                all_spikes.append(record)

    merged = merge_spikes(all_spikes, merge_window_sec=merge_window_sec)
    return all_spikes, merged


def main():
    parser = argparse.ArgumentParser(
        description="Twitch Chat Spike Detector - Standalone CLI"
    )
    parser.add_argument("csv_file", help="Path to chat CSV file")
    parser.add_argument("--k", type=float, default=2.5, help="Std dev multiplier (default: 2.5)")
    parser.add_argument(
        "--min-count",
        type=int,
        default=15,
        help="Minimum message count for a spike (default: 15)",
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
        help="Number of initial buckets to ignore (default: 12)",
    )
    parser.add_argument(
        "--merge-window",
        type=float,
        default=30.0,
        help="Window in seconds to merge spikes (default: 30.0)",
    )

    args = parser.parse_args()

    try:
        all_spikes, merged = process_csv(
            csv_path=args.csv_file,
            k=args.k,
            min_count=args.min_count,
            baseline_min=args.baseline_min,
            warmup_buckets=args.warmup_buckets,
            merge_window_sec=args.merge_window,
        )
    except FileNotFoundError:
        print(f"Error: File '{args.csv_file}' not found.", file=sys.stderr)
        sys.exit(1)

    print(f"\nAnalyzed: {args.csv_file}")
    print(f"Parameters: k={args.k}, min_count={args.min_count}, warmup_buckets={args.warmup_buckets}, merge_window={args.merge_window}s")
    print(f"Raw spikes detected: {len(all_spikes)}")
    print(f"Merged clip moments: {len(merged)}\n")

    if not merged:
        print("No spikes detected.")
        return

    print("--- MERGED HIGHLIGHT MOMENTS ---")
    for i, m in enumerate(merged, start=1):
        print(
            f"#{i:02d} | Time: {m['bucket_start']} (Epoch: {m['bucket_start_epoch']:.1f}) | "
            f"Peak Messages: {m['messages']} | Mean: {m['mean']:.1f} | Std: {m['std']:.1f} | "
            f"Threshold: {m['threshold']:.1f} | Clustered Buckets: {m.get('cluster_size', 1)}"
        )


if __name__ == "__main__":
    main()
