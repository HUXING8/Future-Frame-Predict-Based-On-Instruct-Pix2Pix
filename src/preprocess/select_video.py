#!/usr/bin/env python3
"""Utility to inspect video lengths per task and export filtered subsets."""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from tqdm import tqdm

try:
    from decord import VideoReader, cpu  # type: ignore

    _DECORD_AVAILABLE = True
except ImportError:  # pragma: no cover
    VideoReader = None  # type: ignore
    cpu = None  # type: ignore
    _DECORD_AVAILABLE = False


LOGGER = logging.getLogger(__name__)


@dataclass
class VideoSample:
    """Metadata for a single annotated video."""

    video_id: str
    task: str
    split: str
    label: str
    video_path: str
    original_record: dict  # Store the original JSON record


@dataclass
class VideoLengthRecord:
    video_id: str
    task: str
    split: str
    label: str
    video_path: str
    frame_count: int
    original_record: dict  # Store the original JSON record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze video lengths per task")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        help="Task name to analyze (e.g., move_object)",
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["train", "validation"],
        choices=["train", "validation"],
        help="Dataset splits to include",
    )
    parser.add_argument(
        "--classified_root",
        type=str,
        default="data/classified_data",
        help="Root folder containing classified annotations",
    )
    parser.add_argument(
        "--video_root",
        type=str,
        default="dataset/20bn-something-something-v2",
        help="Folder that stores *.webm video files",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/frame_select",
        help="Directory to store the filtered subset (JSONL files)",
    )
    parser.add_argument(
        "--target_length",
        type=int,
        default=None,
        help="Desired frame length. If omitted, the per-task median is used",
    )
    parser.add_argument(
        "--tolerance",
        type=int,
        default=5,
        help="Tolerance around the target length (inclusive)",
    )
    parser.add_argument(
        "--min_length",
        type=int,
        default=None,
        help="Explicit minimum frame count (overrides target_length - tolerance)",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=None,
        help="Explicit maximum frame count (overrides target_length + tolerance)",
    )
    parser.add_argument(
        "--limit_per_task",
        type=int,
        default=None,
        help="Optional cap for number of samples retained per task",
    )
    parser.add_argument(
        "--use_decord",
        action="store_true",
        help="Use decord for decoding (falls back to OpenCV if missing)",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="[%(levelname)s] %(message)s")

    # Convert single task to list for compatibility with load_samples
    tasks = [args.task]
    samples = load_samples(args.classified_root, args.video_root, tasks, args.splits)
    if not samples:
        LOGGER.error("No samples found for task '%s'", args.task)
        return

    frame_cache: Dict[str, int] = {}
    records: List[VideoLengthRecord] = []

    for sample in tqdm(samples, desc="Measuring frame counts"):
        frame_count = frame_cache.get(sample.video_path)
        if frame_count is None:
            frame_count = count_frames(sample.video_path, use_decord=args.use_decord)
            frame_cache[sample.video_path] = frame_count
        records.append(
            VideoLengthRecord(
                video_id=sample.video_id,
                task=sample.task,
                split=sample.split,
                label=sample.label,
                video_path=sample.video_path,
                frame_count=frame_count,
                original_record=sample.original_record,
            )
        )

    summarize_records(records)
    centers = compute_task_centers(records, args.target_length)
    filtered = filter_records(records, centers, args)
    
    # Write to output_dir/task.jsonl
    output_path = os.path.join(args.output_dir, f"{args.task}.jsonl")
    write_records(filtered, output_path, args.limit_per_task)

    LOGGER.info("Done. Filtered %d / %d videos for task '%s'", len(filtered), len(records), args.task)
    LOGGER.info("Saved subset to %s", output_path)


def load_samples(
    classified_root: str,
    video_root: str,
    tasks: Sequence[str],
    splits: Sequence[str],
) -> List[VideoSample]:
    samples: List[VideoSample] = []
    for split in splits:
        for task in tasks:
            jsonl_path = os.path.join(classified_root, split, f"{task}.jsonl")
            if not os.path.exists(jsonl_path):
                LOGGER.warning("Missing annotation file: %s", jsonl_path)
                continue
            with open(jsonl_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    video_id = str(record["id"])
                    label = str(record.get("label", ""))
                    video_path = os.path.join(video_root, f"{video_id}.webm")
                    if not os.path.exists(video_path):
                        LOGGER.warning("Video not found: %s", video_path)
                        continue
                    samples.append(
                        VideoSample(
                            video_id=video_id,
                            task=task,
                            split=split,
                            label=label,
                            video_path=video_path,
                            original_record=record,
                        )
                    )
    return samples


def count_frames(video_path: str, use_decord: bool = False) -> int:
    if use_decord and _DECORD_AVAILABLE:
        vr = VideoReader(video_path, ctx=cpu(0))
        length = len(vr)
        if length <= 0:
            raise RuntimeError(f"Unable to read frames via decord: {video_path}")
        return int(length)

    import cv2  # Local import to avoid mandatory dependency

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        frame_count = 0
        success = True
        while success:
            success, _ = cap.read()
            if success:
                frame_count += 1
    cap.release()
    if frame_count <= 0:
        raise RuntimeError(f"Could not determine frame count for {video_path}")
    return frame_count


def summarize_records(records: Sequence[VideoLengthRecord]) -> None:
    stats: Dict[Tuple[str, str], List[int]] = {}
    for rec in records:
        stats.setdefault((rec.task, rec.split), []).append(rec.frame_count)

    LOGGER.info("Collected frame counts for %d videos", len(records))
    for (task, split), counts in sorted(stats.items()):
        summary = describe_counts(counts)
        LOGGER.info(
            "[%s/%s] count=%d min=%d max=%d mean=%.1f median=%.1f",
            task,
            split,
            summary["count"],
            summary["min"],
            summary["max"],
            summary["mean"],
            summary["median"],
        )


def compute_task_centers(
    records: Sequence[VideoLengthRecord],
    explicit_target: Optional[int],
) -> Dict[str, float]:
    per_task: Dict[str, List[int]] = {}
    for rec in records:
        per_task.setdefault(rec.task, []).append(rec.frame_count)

    centers: Dict[str, float] = {}
    for task, counts in per_task.items():
        if explicit_target is not None:
            centers[task] = float(explicit_target)
        else:
            centers[task] = float(statistics.median(counts)) if counts else 0.0
        LOGGER.info(
            "Task %s: selected center %.1f frames",
            task,
            centers[task],
        )
    return centers


def describe_counts(counts: Sequence[int]) -> Dict[str, float]:
    return {
        "count": len(counts),
        "min": int(min(counts)),
        "max": int(max(counts)),
        "mean": float(statistics.mean(counts)) if counts else 0.0,
        "median": float(statistics.median(counts)) if counts else 0.0,
    }


def filter_records(
    records: Sequence[VideoLengthRecord],
    centers: Dict[str, float],
    args: argparse.Namespace,
) -> List[VideoLengthRecord]:
    per_task_total: Dict[str, int] = {}
    per_task_kept: Dict[str, int] = {}
    filtered: List[VideoLengthRecord] = []

    for rec in records:
        per_task_total[rec.task] = per_task_total.get(rec.task, 0) + 1
        center = centers.get(rec.task, 0.0)
        lower = args.min_length if args.min_length is not None else max(int(center - args.tolerance), 1)
        upper = args.max_length if args.max_length is not None else int(center + args.tolerance)
        if lower <= rec.frame_count <= upper:
            filtered.append(rec)
            per_task_kept[rec.task] = per_task_kept.get(rec.task, 0) + 1

    for task, total in per_task_total.items():
        kept = per_task_kept.get(task, 0)
        center = centers.get(task, 0.0)
        lower = args.min_length if args.min_length is not None else max(int(center - args.tolerance), 1)
        upper = args.max_length if args.max_length is not None else int(center + args.tolerance)
        LOGGER.info(
            "Task %s: center %.1f window=[%d,%d] kept %d/%d",
            task,
            center,
            lower,
            upper,
            kept,
            total,
        )

    LOGGER.info("Overall retained %d/%d samples", len(filtered), len(records))
    return filtered


def write_records(records: Sequence[VideoLengthRecord], output_path: str, limit_per_task: Optional[int]) -> None:
    if not records:
        LOGGER.warning("No records to write")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    counts_per_task: Dict[str, int] = {}
    written = 0
    with open(output_path, "w", encoding="utf-8") as handle:
        for rec in records:
            if limit_per_task is not None:
                seen = counts_per_task.get(rec.task, 0)
                if seen >= limit_per_task:
                    continue
                counts_per_task[rec.task] = seen + 1
            # Start with original record and add split field
            output_record = rec.original_record.copy()
            output_record["split"] = rec.split
            handle.write(json.dumps(output_record) + "\n")
            written += 1
    LOGGER.info("Written %d records to %s", written, output_path)


if __name__ == "__main__":
    main()
