#!/usr/bin/env python3
"""
Utility script to generate CSV input for depth precomputation.

Creates a CSV file with video paths and dataset names from a directory structure.
"""
import os
import argparse
import pandas as pd
from pathlib import Path
from tqdm import tqdm


def find_videos(directory, extensions=(".mp4", ".avi", ".mov", ".webm")):
    """Recursively find all video files in a directory.

    Args:
        directory (str): Root directory to search
        extensions (tuple): Video file extensions to look for

    Returns:
        list: List of video file paths
    """
    videos = []
    for ext in extensions:
        videos.extend(Path(directory).rglob(f"*{ext}"))
    return sorted([str(v) for v in videos])


def generate_csv_from_directory(root_dir, dataset_name, output_csv):
    """Generate CSV from directory structure.

    Recursive search for all videos in root_dir.

    Args:
        root_dir (str): Root directory containing videos
        dataset_name (str): Dataset name (e.g., 'ucf', 'ssv2', 'hmdb')
        output_csv (str): Output CSV file path
    """
    print(f"Searching for videos in {root_dir}...")
    videos = find_videos(root_dir)

    print(f"Found {len(videos)} videos")

    # Create dataframe
    data = {"video_path": videos, "dataset": [dataset_name] * len(videos)}
    df = pd.DataFrame(data)
    # Extract video_name from video_path (filename without extension)
    df["video_name"] = df["video_path"].apply(lambda x: Path(x).stem)

    # Save to CSV
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)

    print(f"✓ CSV saved to {output_csv}")
    print(f"  Total videos: {len(df)}")
    print(f"\nFirst few entries:")
    print(df.head())


def generate_csv_from_structure(root_dir, output_csv):
    """Generate CSV from hierarchical directory structure.

    Assumes structure like: root_dir/{dataset_name}/{videos}
    e.g., /data/videos/ucf/{video files}
          /data/videos/hmdb/{video files}

    Args:
        root_dir (str): Root directory containing dataset subdirectories
        output_csv (str): Output CSV file path
    """
    print(f"Searching for dataset directories in {root_dir}...")

    all_videos = []
    all_datasets = []

    # Iterate through subdirectories
    for dataset_dir in sorted(Path(root_dir).iterdir()):
        if not dataset_dir.is_dir():
            continue

        dataset_name = dataset_dir.name
        videos = find_videos(str(dataset_dir))

        print(f"  {dataset_name}: {len(videos)} videos")
        all_videos.extend(videos)
        all_datasets.extend([dataset_name] * len(videos))

    print(f"\nTotal videos: {len(all_videos)}")

    # Create dataframe
    data = {"video_path": all_videos, "dataset": all_datasets}
    df = pd.DataFrame(data)
    # Extract video_name from video_path (filename without extension)
    df["video_name"] = df["video_path"].apply(lambda x: Path(x).stem)

    # Save to CSV
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)

    print(f"✓ CSV saved to {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate CSV input for depth precomputation"
    )
    parser.add_argument(
        "--root-dir",
        type=str,
        required=True,
        help="Root directory containing videos",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Dataset name (e.g., 'ucf'). If not provided, use directory names.",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="./videos_manifest.csv",
        help="Output CSV file path (default: ./videos_manifest.csv)",
    )

    args = parser.parse_args()

    if args.dataset_name:
        # Single dataset mode
        generate_csv_from_directory(
            args.root_dir, args.dataset_name, args.output_csv
        )
    else:
        # Multi-dataset mode (directory structure)
        generate_csv_from_structure(args.root_dir, args.output_csv)
