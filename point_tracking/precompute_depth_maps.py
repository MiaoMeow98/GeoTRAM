#!/usr/bin/env python3
"""
Precompute depth maps and sampled depth features for videos.

This script:
- Loads videos from a CSV file
- Generates depth maps using Video-Depth-Anything
- Samples depth at tracked point coordinates
- Saves precomputed depths in pickle format
- Generates a CSV manifest file
"""
import sys
import os
import time
import argparse
import pickle
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from new_video_loader import load_video_pyvideo_reader
from depth_wrapper import DepthWrapper

os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"


def check_csv_format(csv_path):
    """Check if the CSV has required columns.

    Args:
        csv_path (str): Path to CSV file

    Raises:
        ValueError: If required columns are missing
    """
    df = pd.read_csv(csv_path)
    required_columns = ["video_path", "dataset"]
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found in CSV. Available columns: {list(df.columns)}"
            )
    return df


def precompute_depth_for_video(video_path, output_dir, depth_model, args):
    """Precompute raw depth maps for a single video.

    Only generates and saves raw depth maps [T, H, W].
    Depth feature sampling at tracked points happens at dataset load time.

    Args:
        video_path (str): Path to video file
        output_dir (str): Directory to save depth precomputations
        depth_model (DepthWrapper): Depth model
        args: Command-line arguments

    Returns:
        dict or None: Metadata about precomputed depths if successful, None otherwise
    """
    try:
        vid_name = Path(video_path).stem

        # Skip if already computed and not rerunning
        depth_pkl_path = os.path.join(output_dir, f"{vid_name}_depth.pkl")
        if os.path.exists(depth_pkl_path) and not args.rerun:
            return {
                "video": vid_name,
                "status": "skipped",
                "depth_pkl": depth_pkl_path,
            }

        # Load video
        video_loaded, video, _ = load_video_pyvideo_reader(
            video_path,
            return_tensor=False,
            use_float=True,
            sample_all_frames=True,
            fps=args.fps,
        )

        if not video_loaded:
            return {
                "video": vid_name,
                "status": "failed",
                "reason": "video_load_failed",
            }

        # video shape: (B, T, C, H, W) - remove batch dimension and rearrange to (T, H, W, C)
        video = video[0]  # Remove batch dimension: (B, T, C, H, W) -> (T, C, H, W)
        video = np.transpose(video, (0, 2, 3, 1))  # Rearrange: (T, C, H, W) -> (T, H, W, C)
        T, H, W, C = video.shape

        # Convert to uint8 for depth model
        if video.max() <= 1.0:
            video_uint8 = (video * 255).astype(np.uint8)
        else:
            video_uint8 = video.astype(np.uint8)

        # Generate raw depth maps [T, H, W] only
        if args.debug:
            print(f"Generating raw depth maps for {vid_name}...")
            start_time = time.time()

        depth_maps, _ = depth_model.generate_depth_map(
            video_uint8
        )  # [T, H, W]

        if args.debug:
            elapsed = time.time() - start_time
            print(f"  Depth maps generated in {elapsed:.2f}s")

        # Prepare output dict with only raw depth maps
        output_dict = {
            "depth_maps": torch.tensor(
                depth_maps, dtype=torch.float16
            ),  # [T, H, W]
        }

        # Save to pickle
        os.makedirs(output_dir, exist_ok=True)
        with open(depth_pkl_path, "wb") as f:
            pickle.dump(output_dict, f)

        metadata = {
            "video": vid_name,
            "status": "success",
            "depth_pkl": depth_pkl_path,
            "num_frames": T,
            "video_height": H,
            "video_width": W,
        }

        if args.debug:
            print(f"✓ Saved raw depth maps for {vid_name} [{T}x{H}x{W}]")

        return metadata

    except Exception as e:
        return {
            "video": vid_name if "vid_name" in locals() else "unknown",
            "status": "failed",
            "reason": str(e),
        }


def main(args):
    """Main precomputation function."""
    print(f"\n{'='*60}")
    print(f"DEPTH MAP PRECOMPUTATION")
    print(f"{'='*60}\n")

    # Load CSV
    print(f"Loading CSV from {args.input_csv}...")
    df = check_csv_format(args.input_csv)
    print(f"Found {len(df)} videos\n")

    # Initialize depth model
    print("Initializing depth model...")
    depth_config = {
        "encoder": args.encoder,
        "input_size": args.input_size,
        "max_res": args.max_res,
        "fp32": args.fp32,
        "is_metrics": args.metric_depth,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    depth_model = DepthWrapper(config_dict=depth_config, use_env=True)
    print(f"✓ Depth model initialized: {args.encoder}\n")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Process videos
    results = []
    for idx, row in (
        pbar := tqdm(df.iterrows(), total=len(df), desc="Processing videos")
    ):
        video_path = row["video_path"]

        pbar.update(1)

        # Precompute depth
        result = precompute_depth_for_video(
            video_path, args.output_dir, depth_model, args
        )
        results.append(result)

        # Update progress bar description
        if result["status"] == "success":
            pbar.set_description(f"Processing videos [✓ {idx+1}/{len(df)}]")
        elif result["status"] == "skipped":
            pbar.set_description(f"Processing videos [- {idx+1}/{len(df)}]")
        else:
            pbar.set_description(f"Processing videos [✗ {idx+1}/{len(df)}]")

    # Save results to CSV
    results_df = pd.DataFrame(results)
    output_csv = os.path.join(args.output_dir, "depth_precompute_manifest.csv")
    results_df.to_csv(output_csv, index=False)

    # Print summary
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"Total videos: {len(results_df)}")
    print(
        f"✓ Successful: {len(results_df[results_df['status'] == 'success'])}"
    )
    print(f"- Skipped: {len(results_df[results_df['status'] == 'skipped'])}")
    print(f"✗ Failed: {len(results_df[results_df['status'] == 'failed'])}")
    print(f"\nManifest saved: {output_csv}")
    print(f"Depth directory: {args.output_dir}\n")

    if len(results_df[results_df["status"] == "failed"]) > 0:
        print("Failed videos:")
        for _, row in results_df[results_df["status"] == "failed"].iterrows():
            print(f"  - {row['video']}: {row['reason']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Precompute depth maps for videos"
    )
    parser.add_argument(
        "--input-csv",
        type=str,
        required=True,
        help="Path to CSV file with video_path and dataset columns",
    )
    parser.add_argument(
        "--feat-dir",
        type=str,
        default=None,
        help="(Deprecated) Base directory where point tracking features are stored. Not used if not provided.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./depth_precompute",
        help="Directory to save precomputed depth data (default: ./depth_precompute)",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default="vitl",
        choices=["vits", "vitl", "vitb"],
        help="Video-Depth-Anything encoder size (default: vitl)",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=518,
        help="Input size for depth model (default: 518)",
    )
    parser.add_argument(
        "--max-res",
        type=int,
        default=1280,
        help="Maximum resolution for depth inference (default: 1280)",
    )
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Use FP32 precision instead of FP16",
    )
    parser.add_argument(
        "--metric-depth",
        action="store_true",
        help="Use metric depth (requires metric model)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="FPS for video loading (None = use video's native FPS)",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Recompute depths even if already precomputed",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug output",
    )

    args = parser.parse_args()
    main(args)
