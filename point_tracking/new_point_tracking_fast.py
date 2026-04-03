"""
Point tracking pipeline with depth extraction.
"""
import sys
import os
import time
import random
import argparse
import pickle
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
from einops import rearrange
from tqdm import tqdm

from utils import convert_points_for_tracking, save_video
from feat_extractor import feature_extract
from get_semantic_points import get_points_from_clustering
from new_video_loader import load_video_pyvideo_reader
from omni_vis import vis_trail
from trokens.models.depth_wrapper import DepthWrapper

# set seeds
torch.manual_seed(1234)
np.random.seed(1234)
random.seed(1234)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

BASE_PATH = "/fs/cfar-projects/actionloc/camera_ready/tats_v2/dumps"

os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
# pylint: disable=redefined-outer-name

def parse_bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "t", "yes", "y", "on"):
        return True
    if text in ("0", "false", "f", "no", "n", "off"):
        return False
    return True

def check_columns_in_df(df):
    required_columns = ["video_path", "dataset"]
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Column {col} not found in the dataframe")

def build_dump_name(args):
    """Build the output directory name from the tracking config."""
    if args.clustering_method == "kmeans":
        cluster_str = f"kmeans_n{args.n_clusters}"
    elif args.clustering_method == "bipartite":
        cluster_str = "bip"
    else:
        raise ValueError(f"Invalid clustering method: {args.clustering_method}")

    dump_name = f"cotracker3_{cluster_str}_fr_{args.num_frames_clustering}"
    if args.merge_ratio != 25 or args.num_iters != 11:
        dump_name += f"_m{args.merge_ratio}_i{args.num_iters}"
    if args.use_connected_components:
        dump_name += "_concomp"
    if args.fps is not None:
        dump_name += f"_fps_{args.fps}"
    if args.use_depth:
        dump_name += "_depthfast"
    return dump_name


def build_depth_model(args):
    """Initialize the depth model only when depth extraction is enabled."""
    if not args.use_depth:
        return None

    return DepthWrapper(
        config_dict={
            "encoder": args.depth_encoder,
            "input_size": args.depth_input_size,
            "max_res": args.depth_max_res,
            "fp32": args.depth_fp32,
            "is_metrics": args.use_metric_depth,
            "device": args.device,
            "max_videos_per_forward": args.depth_model_batch_size,
        }
    )

def resolve_custom_fps(args, row):
    """Optionally lower FPS for very long videos."""
    if "duration" in row:
        duration = row["duration"]
        if duration > 90:
            return 1
    return args.fps

def maybe_save_visualization(item):
    """Save the GIF visualization when requested."""
    if not (item["make_vis"] or item["debug_mode"]):
        return

    frames = vis_trail(
        item["video_np"],
        item["pred_tracks"],
        item["pred_visibility"],
        cluster_ids=item["cluster_ids_all_frames"],
    )
    os.makedirs(os.path.dirname(item["gif_dump_path"]), exist_ok=True)
    save_video(frames, item["gif_dump_path"])

def save_tracking_result(item, depth_tokens=None, depth_maps=None):
    """Write one per-video pickle with tracks and optional depth outputs."""
    dump_dict = {
        "pred_tracks": torch.tensor(item["pred_tracks"]).half(),
        "pred_tracks_norm": (
            torch.tensor(item["pred_tracks_norm"]).half()
            if item["pred_tracks_norm"] is not None
            else None
        ),
        "pred_visibility": torch.tensor(item["pred_visibility"]).bool(),
        "obj_ids": torch.tensor(item["cluster_ids_all_frames"]).long(),
        "point_queries": torch.tensor(item["point_queries"]).long(),
    }

    if depth_tokens is not None:
        dump_dict["depth_features"] = depth_tokens.half().cpu()

    if depth_maps is not None and item["save_depth_maps"]:
        dump_dict["depth_maps"] = depth_maps.to(dtype=torch.float16).cpu()

    os.makedirs(os.path.dirname(item["feat_dump_path"]), exist_ok=True)
    with open(item["feat_dump_path"], "wb") as handle:
        pickle.dump(dump_dict, handle)

def prepare_tracking_item(
    args,
    cotracker,
    feat_extractor,
    video_path,
    ds_dump_path,
    custom_fps=None,
):
    """Run semantic point extraction and CoTracker for one video."""
    if args.debug_mode:
        print(f"Extracting points from video: {video_path}")

    vid_name = os.path.splitext(os.path.basename(video_path))[0]
    debug_vis_dump_root = os.path.join(ds_dump_path, "debug_vis", vid_name)
    feat_dump_path = os.path.join(ds_dump_path, "feat_dump", f"{vid_name}.pkl")
    gif_dump_path = os.path.join(ds_dump_path, "gif_dump", f"{vid_name}.gif")

    if os.path.exists(feat_dump_path) and not args.rerun:
        return {"status": "skipped", "video": vid_name}

    if args.debug_mode:
        print(f"Loading video {video_path} for feature extraction")
    video_loaded, video_frames, frames_id_dict, decoder_backend = load_video_pyvideo_reader(
        video_path,
        return_tensor=True,
        use_float=False,
        num_frames=args.num_frames_clustering,
        sample_all_frames=False,
        fps=custom_fps,
        return_backend=True,
    )
    if not video_loaded:
        print(f"Video {vid_name} not loaded")
        return {"status": "failed", "video": vid_name, "reason": "video_load_failed"}

    video_frames = rearrange(video_frames, "b t c h w -> b t h w c")
    video_frames = video_frames.cpu().numpy()

    if args.debug_mode:
        print(f"Video loaded with shape {video_frames.shape} and frame id dict {frames_id_dict}")
        time_start = time.time()

    base_point_info = get_points_from_clustering(
        args,
        video_frames,
        feat_extractor,
        debug_vis_dump_root,
    )
    points_list, point_labels_list, component_labels_list = base_point_info
    queries_points, cluster_ids_all_frames = convert_points_for_tracking(
        points_list,
        point_labels_list,
        frames_id_dict=frames_id_dict,
        component_labels_list=component_labels_list,
        use_connected_components=args.use_connected_components,
        device=args.device,
    )

    if args.debug_mode:
        os.makedirs(debug_vis_dump_root, exist_ok=True)
        print(f"Time taken to get points and labels: {time.time() - time_start} seconds")
    torch.cuda.empty_cache()

    video_loaded, video, _ = load_video_pyvideo_reader(
        video_path,
        return_tensor=True,
        use_float=True,
        device=args.device,
        sample_all_frames=True,
        fps=custom_fps,
        backend=decoder_backend,
    )
    if not video_loaded:
        return {
            "status": "failed",
            "video": vid_name,
            "video_path": video_path,
            "reason": f"video_full_load_failed_{decoder_backend}",
        }
    if args.debug_mode:
        time_start = time.time()
    if args.use_grid:
        pred_tracks, pred_visibility = cotracker(
            video,
            grid_size=args.cotracker_grid_size,
            queries=None,
            backward_tracking=False,
        )
    else:
        pred_tracks, pred_visibility = cotracker(
            video,
            queries=queries_points,
            backward_tracking=True,
        )
    if args.debug_mode:
        print(f"Time taken to run cotracker: {time.time() - time_start} seconds")

    point_queries = queries_points.cpu().squeeze(0).numpy()[:, 0]
    pred_tracks = pred_tracks.cpu().squeeze(0).numpy()
    pred_visibility = pred_visibility.cpu().squeeze(0).numpy()

    video_for_depth = video.squeeze(0).to(dtype=torch.uint8).cpu().contiguous()
    video_np = rearrange(video_for_depth.numpy(), "t c h w -> t h w c")
    torch.cuda.empty_cache()

    item = {
        "status": "pending_depth" if args.use_depth else "ready",
        "video": vid_name,
        "video_path": video_path,
        "feat_dump_path": feat_dump_path,
        "gif_dump_path": gif_dump_path,
        "pred_tracks": pred_tracks,
        "pred_visibility": pred_visibility,
        "point_queries": point_queries,
        "cluster_ids_all_frames": cluster_ids_all_frames,
        "pred_tracks_norm": None,
        "video_tensor": video_for_depth if args.use_depth else None,
        "video_np": video_np if (args.debug_mode or args.make_vis) else None,
        "make_vis": args.make_vis,
        "debug_mode": args.debug_mode,
        "save_depth_maps": args.save_depth_maps,
    }
    maybe_save_visualization(item)
    item["video_np"] = None

    if not args.use_depth:
        save_tracking_result(item)
        item["status"] = "saved"

    return item

def process_depth_batch(batch_items, depth_model):
    """Run batched depth inference and save per-video outputs."""
    if not batch_items:
        return []

    video_batch = torch.stack([item["video_tensor"] for item in batch_items], dim=0)
    depth_maps_batch, _ = depth_model.generate_depth_map_batch(
        video_batch,
        disparity_to_depth=batch_items[0]["disparity_to_depth"],
    )

    results = []
    for item, depth_maps in zip(batch_items, depth_maps_batch):
        _, height, width = depth_maps.shape
        pred_tracks_norm = item["pred_tracks"].astype(np.float32).copy()
        pred_tracks_norm[..., 0] = (
            pred_tracks_norm[..., 0] / max(width - 1, 1)
        ) * 2.0 - 1.0
        pred_tracks_norm[..., 1] = (
            pred_tracks_norm[..., 1] / max(height - 1, 1)
        ) * 2.0 - 1.0

        depth_tokens = depth_model.sample_depth_at_tracks(
            depth_maps,
            pred_tracks_norm,
            item["pred_visibility"],
        )

        item["pred_tracks_norm"] = pred_tracks_norm
        save_tracking_result(
            item,
            depth_tokens=depth_tokens,
            depth_maps=depth_maps if item["save_depth_maps"] else None,
        )
        item["video_tensor"] = None
        results.append({"video": item["video"], "status": "saved"})

    torch.cuda.empty_cache()
    return results


def process_depth_item(item, depth_model):
    """Depth inference for one video at a time."""
    video_np = rearrange(
        item["video_tensor"].cpu().numpy(),
        "t c h w -> t h w c",
    )
    depth_maps, _ = depth_model.generate_depth_map(
        video_np,
        disparity_to_depth=item["disparity_to_depth"],
    )

    height, width = depth_maps.shape[-2:]
    pred_tracks_norm = item["pred_tracks"].astype(np.float32).copy()
    pred_tracks_norm[..., 0] = (
        pred_tracks_norm[..., 0] / max(width - 1, 1)
    ) * 2.0 - 1.0
    pred_tracks_norm[..., 1] = (
        pred_tracks_norm[..., 1] / max(height - 1, 1)
    ) * 2.0 - 1.0

    depth_tokens = depth_model.sample_depth_at_tracks(
        depth_maps,
        pred_tracks_norm,
        item["pred_visibility"],
    )

    item["pred_tracks_norm"] = pred_tracks_norm
    save_tracking_result(
        item,
        depth_tokens=depth_tokens,
        depth_maps=torch.as_tensor(depth_maps) if item["save_depth_maps"] else None,
    )
    item["video_tensor"] = None
    torch.cuda.empty_cache()
    return {"video": item["video"], "status": "saved"}


def process_depth_batch_with_fallback(batch_items, depth_model):
    """Try batched depth inference first, then degrade to per-video processing."""
    try:
        return process_depth_batch(batch_items, depth_model), []
    except Exception as exc:  # pylint: disable=broad-exception-caught
        print(
            f"Depth batch failed for {len(batch_items)} videos: {exc}. "
            "Falling back to one-video-at-a-time depth extraction."
        )

    results = []
    failed_records = []
    for item in batch_items:
        try:
            results.append(process_depth_item(item, depth_model))
        except Exception as item_exc:  # pylint: disable=broad-exception-caught
            item["video_tensor"] = None
            print(f"Failed depth fallback on {item['video']}: {item_exc}")
            failed_records.append(
                {
                    "video": item["video"],
                    "video_path": item["video_path"],
                    "stage": "depth_fallback",
                    "reason": str(item_exc),
                }
            )

    return results, failed_records

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug_mode", action="store_true", help="Enable debug mode")
    parser.add_argument(
        "--use_connected_components",
        action="store_true",
        help="Use connected components",
    )
    parser.add_argument(
        "--num_frames_clustering",
        type=int,
        default=32,
        help="Number of frames to cluster",
    )
    parser.add_argument("--merge_ratio", type=int, default=25, help="Merge ratio")
    parser.add_argument("--num_iters", type=int, default=11, help="Number of iterations")
    parser.add_argument(
        "--clustering_method",
        type=str,
        default="bipartite",
        help="Clustering method to use",
    )
    parser.add_argument("--n_clusters", type=int, default=32, help="Number of clusters")
    parser.add_argument(
        "--num_points_per_entity",
        type=int,
        default=16,
        help="Number of samples per mask",
    )
    parser.add_argument("--use_grid", action="store_true", help="Use grid")
    parser.add_argument(
        "--cotracker_grid_size",
        type=int,
        default=16,
        help="Cotracker grid size",
    )
    parser.add_argument("--csv_path", type=str, default="sample.csv", help="Path to csv file")
    parser.add_argument("--fps", type=int, default=None, help="FPS for point tracking")
    parser.add_argument(
        "--base_feat_path",
        type=str,
        default=BASE_PATH,
        help="Base path for feature dumps",
    )
    parser.add_argument("--make_vis", action="store_true", help="Make gifs")
    parser.add_argument("--rerun", action="store_true", help="Rerun the point tracking")
    parser.add_argument("--use_depth", action="store_true", help="Whether to use depth features")
    parser.add_argument(
        "--disparity_to_depth",
        dest="disparity_to_depth",
        type=parse_bool,
        default=True,
        help="Convert disparity to (normalized) depth before sampling (default: true)",
    )
    parser.add_argument(
        "--depth_encoder",
        type=str,
        default="vitl",
        help="Depth model encoder (vitl, vitb, vits, etc.)",
    )
    parser.add_argument(
        "--depth_input_size",
        type=int,
        default=518,
        help="Input size for depth model",
    )
    parser.add_argument(
        "--depth_max_res",
        type=int,
        default=1280,
        help="Maximum resolution for depth model",
    )
    parser.add_argument(
        "--use_metric_depth",
        action="store_true",
        help="Use metric depth instead of relative",
    )
    parser.add_argument(
        "--depth_fp32",
        action="store_true",
        help="Use float32 for depth model (default is float16)",
    )
    parser.add_argument(
        "--save_depth_maps",
        action="store_true",
        help="Save raw depth maps to pickle file (memory intensive)",
    )
    parser.add_argument(
        "--depth_batch_size",
        type=int,
        default=4,
        help="Number of same-shaped videos to queue before batched depth inference",
    )
    parser.add_argument(
        "--depth_model_batch_size",
        type=int,
        default=None,
        help="Maximum number of videos to send through the depth model at once",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use for computation (cuda or cpu)",
    )

    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)
    if len(df) == 0:
        raise ValueError(f"No videos found in the csv file: {args.csv_path}")
    check_columns_in_df(df)

    if args.debug_mode:
        args.rerun = True
        args.make_vis = True
        df = df.iloc[:1]

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device is None
        else torch.device(args.device)
    )
    setattr(args, "device", device)

    dump_name = build_dump_name(args)
    cotracker = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(device)
    feat_extractor = feature_extract()
    depth_model = build_depth_model(args)

    pending_batches = OrderedDict()
    saved_count = 0
    skipped_count = 0
    failed_count = 0
    failed_records = []

    for _, vid_info_row in tqdm(df.iterrows(), total=len(df), desc="Point tracking"):
        dataset = vid_info_row["dataset"]
        video_path = vid_info_row["video_path"]
        custom_fps = resolve_custom_fps(args, vid_info_row)
        ds_dump_path = os.path.join(args.base_feat_path, dump_name, dataset)

        try:
            item = prepare_tracking_item(
                args=args,
                cotracker=cotracker,
                feat_extractor=feat_extractor,
                video_path=video_path,
                ds_dump_path=ds_dump_path,
                custom_fps=custom_fps,
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            failed_count += 1
            print(f"Failed on {video_path}: {exc}")
            failed_records.append(
                {
                    "video": os.path.splitext(os.path.basename(video_path))[0],
                    "video_path": video_path,
                    "stage": "prepare_tracking_item",
                    "reason": str(exc),
                }
            )
            continue

        if item["status"] == "skipped":
            skipped_count += 1
            continue
        if item["status"] == "failed":
            failed_count += 1
            failed_records.append(
                {
                    "video": item["video"],
                    "video_path": item["video_path"],
                    "stage": "prepare_tracking_item",
                    "reason": item.get("reason", "unknown"),
                }
            )
            continue
        if item["status"] == "saved":
            saved_count += 1
            continue

        item["disparity_to_depth"] = args.disparity_to_depth
        shape_key = tuple(item["video_tensor"].shape)
        batch_items = pending_batches.setdefault(shape_key, [])
        batch_items.append(item)

        if len(batch_items) >= args.depth_batch_size:
            batch_items = pending_batches.pop(shape_key, [])
            batch_results, batch_failed = process_depth_batch_with_fallback(
                batch_items,
                depth_model,
            )
            saved_count += len(batch_results)
            failed_count += len(batch_failed)
            failed_records.extend(batch_failed)

    if args.use_depth:
        for shape_key in list(pending_batches.keys()):
            batch_items = pending_batches.pop(shape_key, [])
            batch_results, batch_failed = process_depth_batch_with_fallback(
                batch_items,
                depth_model,
            )
            saved_count += len(batch_results)
            failed_count += len(batch_failed)
            failed_records.extend(batch_failed)

    if failed_records:
        failure_report_path = os.path.join(
            args.base_feat_path,
            dump_name,
            "failed_videos.csv",
        )
        failures_df = pd.DataFrame(failed_records).drop_duplicates()
        failures_df.to_csv(failure_report_path, index=False)
        print(f"Failure report saved to {failure_report_path}")
        print(f"Failed unique videos: {failures_df['video_path'].nunique()}")

    print(f"Saved: {saved_count}")
    print(f"Skipped: {skipped_count}")
    print(f"Failed: {failed_count}")
