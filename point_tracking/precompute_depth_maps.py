#!/usr/bin/env python3
import argparse
import os
import pickle
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from point_tracking.new_video_loader import load_video_pyvideo_reader
from trokens.models.depth_wrapper import DepthWrapper

os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"


def check_csv_format(csv_path):
    df = pd.read_csv(csv_path)
    required_columns = ["video_path", "dataset"]
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found in CSV. Available columns: {list(df.columns)}"
            )
    return df


def build_depth_model(args):
    depth_config = {
        "encoder": args.encoder,
        "input_size": args.input_size,
        "max_res": args.max_res,
        "fp32": args.fp32,
        "is_metrics": args.metric_depth,
        "device": args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu"),
    }
    return DepthWrapper(config_dict=depth_config)


def load_video_item(video_path, args):
    vid_name = Path(video_path).stem
    video_loaded, video, _ = load_video_pyvideo_reader(
        video_path,
        return_tensor=True,
        use_float=False,
        sample_all_frames=True,
        fps=args.fps,
    )

    if not video_loaded:
        return {
            "video": vid_name,
            "status": "failed",
            "reason": "video_load_failed",
        }

    video = video.squeeze(0).cpu()
    num_frames, _, height, width = video.shape
    return {
        "video": vid_name,
        "video_path": video_path,
        "tensor": video,
        "num_frames": num_frames,
        "video_height": height,
        "video_width": width,
    }


def save_depth_result(item, depth_maps, actual_fps, output_dir):
    depth_pkl_path = os.path.join(output_dir, f"{item['video']}_depth.pkl")
    output_dict = {"depth_maps": depth_maps.to(dtype=torch.float16).cpu()}

    with open(depth_pkl_path, "wb") as f:
        pickle.dump(output_dict, f)

    return {
        "video": item["video"],
        "status": "success",
        "depth_pkl": depth_pkl_path,
        "num_frames": item["num_frames"],
        "video_height": item["video_height"],
        "video_width": item["video_width"],
        "actual_fps": int(actual_fps),
    }


def process_batch(batch_items, depth_model, output_dir):
    if not batch_items:
        return []

    video_batch = torch.stack([item["tensor"] for item in batch_items], dim=0)
    depth_maps_batch, actual_fps_batch = depth_model.generate_depth_map_batch(video_batch)

    results = []
    for item, depth_maps, actual_fps in zip(
        batch_items, depth_maps_batch, actual_fps_batch.tolist()
    ):
        results.append(save_depth_result(item, depth_maps, actual_fps, output_dir))
    return results


def flush_batch(batch_items, results, depth_model, output_dir):
    if not batch_items:
        return []
    results.extend(process_batch(batch_items, depth_model, output_dir))
    return []


def main(args):
    df = check_csv_format(args.input_csv)
    depth_model = build_depth_model(args)
    os.makedirs(args.output_dir, exist_ok=True)

    results = []
    pending_batch = []
    pending_shape = None

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Precomputing depth"):
        video_path = row["video_path"]
        vid_name = Path(video_path).stem
        depth_pkl_path = os.path.join(args.output_dir, f"{vid_name}_depth.pkl")

        if os.path.exists(depth_pkl_path) and not args.rerun:
            results.append(
                {
                    "video": vid_name,
                    "status": "skipped",
                    "depth_pkl": depth_pkl_path,
                }
            )
            continue

        try:
            item = load_video_item(video_path, args)
        except Exception as exc:
            results.append(
                {
                    "video": vid_name,
                    "status": "failed",
                    "reason": str(exc),
                }
            )
            continue

        if item.get("status") == "failed":
            results.append(item)
            continue

        item_shape = tuple(item["tensor"].shape)
        if pending_batch and (
            item_shape != pending_shape or len(pending_batch) >= args.batch_size
        ):
            pending_batch = flush_batch(
                pending_batch, results, depth_model, args.output_dir
            )
            pending_shape = None

        pending_batch.append(item)
        pending_shape = item_shape

    flush_batch(pending_batch, results, depth_model, args.output_dir)

    results_df = pd.DataFrame(results)
    output_csv = os.path.join(args.output_dir, "depth_precompute_manifest.csv")
    results_df.to_csv(output_csv, index=False)

    print(f"Total videos: {len(results_df)}")
    print(f"Successful: {len(results_df[results_df['status'] == 'success'])}")
    print(f"Skipped: {len(results_df[results_df['status'] == 'skipped'])}")
    print(f"Failed: {len(results_df[results_df['status'] == 'failed'])}")
    print(f"Manifest saved to {output_csv}")

    failed_rows = results_df[results_df["status"] == "failed"]
    if len(failed_rows) > 0:
        print("Failed videos:")
        for _, row in failed_rows.iterrows():
            print(f"  {row['video']}: {row['reason']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precompute depth maps for videos")
    parser.add_argument(
        "--input-csv",
        type=str,
        required=True,
        help="Path to CSV file with video_path and dataset columns",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./depth_precompute",
        help="Directory to save precomputed depth maps",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Number of same-shaped videos to process together",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default="vitl",
        choices=["vits", "vitl", "vitb"],
        help="Depth encoder size",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=518,
        help="Input size for depth inference",
    )
    parser.add_argument(
        "--max-res",
        type=int,
        default=1280,
        help="Maximum resolution for depth inference",
    )
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Use FP32 precision",
    )
    parser.add_argument(
        "--metric-depth",
        action="store_true",
        help="Use metric depth",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="FPS for video loading",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Recompute depths even if already precomputed",
    )

    parser.add_argument("--device", type=str, default=None,
                        help="Device to use for computation (cuda or cpu)")
    main(parser.parse_args())
