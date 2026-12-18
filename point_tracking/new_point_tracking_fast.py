"""
Point tracking pipeline with depth extraction.

Input: a CSV with `video_path` and `dataset` columns
(see generate_video_manifest_csv.py). `dataset` becomes the output subfolder,
so use the name the training code reads: ssv2, ucf101, hmdb51 or k400.

Quality-filtered spectral sampling used for the released GeoTRAM point-tracking data:

    python point_tracking/new_point_tracking_fast.py \
        --csv_path videos_manifest.csv \
        --base_feat_path /path/to/GeoTRAM_PT_data \
        --dump_name cotracker3_spectral_sampling \
        --clustering_method spectral \
        --use_eigengap --spectral_K_max 12 \
        --spectral_alpha 5.0 --spectral_K_knn 20 \
        --filter_single_patch_islands --min_cluster_size 3 \
        --max_flicker_transitions 5 --max_solo_flips 5 \
        --min_compactness 0.3 \
        --num_points_per_entity 16 --total_point_budget 256 \
        --fps 10

All datasets except SSv2 were extracted at 10 fps; for SSv2, omit `--fps`
to keep the native frame rate (12 fps).
"""

import argparse
import os
import pickle
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))
sys.path.append(str(project_root / "Opt__VideoDepthAnything_repo"))

import numpy as np
import pandas as pd
import torch
from einops import rearrange
from feat_extractor import feature_extract
from get_semantic_points import get_points_from_clustering
from new_video_loader import load_video_pyvideo_reader
from omni_vis import vis_trail
from tqdm import tqdm
from utils import convert_points_for_tracking, save_video

from geotram.models.depth_wrapper import DepthWrapper

# set seeds
torch.manual_seed(1234)
np.random.seed(1234)
random.seed(1234)

BASE_PATH = "./point_tracking_output"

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
    elif args.clustering_method == "spectral":
        if getattr(args, "use_eigengap", False):
            cluster_str = f"spectral_eigengap_kmax{args.spectral_K_max}"
        else:
            cluster_str = f"spectral_k{args.spectral_K}"
    elif args.clustering_method == "global_spectral":
        cluster_str = f"glo_spectral_k{args.spectral_K}"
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
        if args.depth_source == "dpt":
            dump_name += "_dpt"
    return dump_name


def build_depth_model(args):
    """Initialize the depth model selected by --depth_source (vda or dpt)."""
    if args.depth_source == "dpt":
        from dpt_depth import DinoDPTDepth

        return DinoDPTDepth(device=args.device)
    return DepthWrapper(
        config_dict={
            "ENCODER": args.depth_encoder,
            "INPUT_SIZE": args.depth_input_size,
            "MAX_RES": args.depth_max_res,
            "FP32": args.depth_fp32,
            "IS_METRICS": args.use_metric_depth,
            "DEVICE": args.device,
            "MAX_VIDEOS_PER_FORWARD": args.depth_model_batch_size,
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
    depth_sampling_model=None,
):
    """Run semantic point extraction and CoTracker for one video."""
    if args.debug_mode:
        print(f"Extracting points from video: {video_path}")

    vid_name = os.path.splitext(os.path.basename(video_path))[0]
    debug_vis_dump_root = os.path.join(ds_dump_path, "debug_vis", vid_name)
    feat_dump_path = os.path.join(ds_dump_path, "feat_dump", f"{vid_name}.pkl")
    gif_dump_path = os.path.join(ds_dump_path, "gif_dump", f"{vid_name}.gif")

    skip_path = gif_dump_path if getattr(args, "gif_only", False) else feat_dump_path
    if os.path.exists(skip_path) and not args.rerun:
        return {"status": "skipped", "video": vid_name}

    if args.debug_mode:
        print(f"Loading video {video_path} for feature extraction")
    video_loaded, video_frames, frames_id_dict, decoder_backend = (
        load_video_pyvideo_reader(
            video_path,
            return_tensor=True,
            use_float=False,
            num_frames=args.num_frames_clustering,
            sample_all_frames=False,
            fps=custom_fps,
            return_backend=True,
        )
    )
    if not video_loaded:
        print(f"Video {vid_name} not loaded")
        return {"status": "failed", "video": vid_name, "reason": "video_load_failed"}

    video_frames = rearrange(video_frames, "b t c h w -> b t h w c")
    video_frames = video_frames.cpu().numpy()

    if args.debug_mode:
        print(
            f"Video loaded with shape {video_frames.shape} and frame id dict {frames_id_dict}"
        )
        time_start = time.time()

    cluster_debug_gif = None
    if getattr(args, "cluster_debug_path", None):
        cluster_debug_gif = os.path.join(args.cluster_debug_path, f"{vid_name}.gif")

    peak_frames_vid_path = None
    if getattr(args, "peak_frames_path", None):
        peak_frames_vid_path = os.path.join(args.peak_frames_path, vid_name)

    base_point_info = get_points_from_clustering(
        args,
        video_frames,
        feat_extractor,
        debug_vis_dump_root,
        depth_model=depth_sampling_model,
        cluster_debug_path=cluster_debug_gif,
        peak_frames_path=peak_frames_vid_path,
        plain_cluster_viz=getattr(args, "plain_cluster_viz", False),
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
        print(
            f"Time taken to get points and labels: {time.time() - time_start} seconds"
        )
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
        if not getattr(args, "gif_only", False):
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
    parser.add_argument(
        "--num_iters", type=int, default=11, help="Number of iterations"
    )
    parser.add_argument(
        "--clustering_method",
        type=str,
        default="bipartite",
        help="Clustering method to use",
    )
    parser.add_argument("--n_clusters", type=int, default=32, help="Number of clusters")
    parser.add_argument(
        "--spectral_K",
        type=int,
        default=32,
        help="Clusters per frame for spectral clustering",
    )
    parser.add_argument(
        "--spectral_alpha",
        type=float,
        default=10.0,
        help="Affinity weight for spectral: w = exp(-alpha*(1-cos_sim))",
    )
    parser.add_argument(
        "--spectral_K_knn",
        type=int,
        default=20,
        help="KNN neighbours per node in spectral affinity graph",
    )
    parser.add_argument(
        "--use_eigengap",
        action="store_true",
        help="Auto-select K via eigengap on averaged per-frame eigenvalue spectra",
    )
    parser.add_argument(
        "--spectral_K_max",
        type=int,
        default=20,
        help="Max clusters to consider when use_eigengap is set",
    )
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
    parser.add_argument(
        "--csv_path", type=str, default="sample.csv", help="Path to csv file"
    )
    parser.add_argument("--fps", type=int, default=None, help="FPS for point tracking")
    parser.add_argument(
        "--base_feat_path",
        type=str,
        default=BASE_PATH,
        help="Base path for feature dumps",
    )
    parser.add_argument(
        "--dump_name",
        type=str,
        default=None,
        help="Output folder name under base_feat_path, e.g. cotracker3_spectral_sampling "
        "(default: built from the tracking config)",
    )
    parser.add_argument("--make_vis", action="store_true", help="Make gifs")
    parser.add_argument(
        "--gif_only",
        action="store_true",
        help="Save trajectory GIFs only — skip feat_dump pickle",
    )
    parser.add_argument(
        "--plain_cluster_viz",
        action="store_true",
        help="Save cluster frame 0 as plain PNG (no markers/text/GIF)",
    )
    parser.add_argument(
        "--cluster_debug_path",
        type=str,
        default=None,
        help="Directory to save per-video cluster overlay GIFs",
    )
    parser.add_argument(
        "--min_cluster_size",
        type=int,
        default=0,
        help="Discard clusters with fewer than this many patches (0 = no filter)",
    )
    parser.add_argument(
        "--max_flicker_transitions",
        type=int,
        default=0,
        help="Discard clusters with more on/off transitions than this across frames (0 = no filter)",
    )
    parser.add_argument(
        "--max_solo_flips",
        type=int,
        default=0,
        help="Mask out patches with more solo flip transitions than this (0 = no filter)",
    )
    parser.add_argument(
        "--filter_single_patch_islands",
        action="store_true",
        help="Remove single-patch islands from clusters with >2 islands and >2 single-patch islands",
    )
    parser.add_argument(
        "--peak_frames_path",
        type=str,
        default=None,
        help="Directory to save per-video peak-frame PNG images",
    )
    parser.add_argument(
        "--min_compactness",
        type=float,
        default=0.0,
        help="Drop clusters with patch_count/bounding_box_area below this (0 = disabled)",
    )
    parser.add_argument(
        "--total_point_budget",
        type=int,
        default=None,
        help="Fixed total point budget per video. Scatter clusters get base pts, "
        "good clusters get base+extra. Overflow scales proportionally. (None=disabled)",
    )
    parser.add_argument("--rerun", action="store_true", help="Rerun the point tracking")
    parser.add_argument(
        "--use_depth", action="store_true", help="Whether to use depth features"
    )
    parser.add_argument(
        "--depth_point_sampling",
        action="store_true",
        help="Use depth (see --depth_source) to cap last-layer clusters during point sampling",
    )
    parser.add_argument(
        "--depth_source",
        type=str,
        default="vda",
        choices=["vda", "dpt"],
        help="Depth model: vda = Video-Depth-Anything (default, needs its checkpoint); "
        "dpt = DINOv2 ViT-B/14 + DPT head (facebook/dpt-dinov2-base-nyu), as used by "
        "the GeoTRAM model. The --depth_encoder/input_size/max_res/fp32 and "
        "--use_metric_depth options apply to vda only.",
    )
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

    dump_name = args.dump_name or build_dump_name(args)
    cotracker = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(
        device
    )
    feat_extractor = feature_extract()
    depth_model = build_depth_model(args) if args.use_depth else None

    depth_sampling_model = None
    if args.depth_point_sampling:
        depth_sampling_model = (
            depth_model if depth_model is not None else build_depth_model(args)
        )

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
                depth_sampling_model=depth_sampling_model,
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
        os.makedirs(os.path.dirname(failure_report_path), exist_ok=True)
        failures_df.to_csv(failure_report_path, index=False)
        print(f"Failure report saved to {failure_report_path}")
        print(f"Failed unique videos: {failures_df['video_path'].nunique()}")

    print(f"Saved: {saved_count}")
    print(f"Skipped: {skipped_count}")
    print(f"Failed: {failed_count}")
