"""
Side-by-side comparison of sampling methods on Something-Something V2 videos:
  Original | Uniform | Semantic-aware (bipartite) | Quality-filtered Spectral

Video selection (first match wins): --video_paths for an explicit list,
--csv_path with a video_path column, --few_shot_dir to keep only the
ssv2_small train/val/test ids under --video_root, otherwise every video
under --video_root.

Outputs:
  1) Sampling comparison PNG (Original | Uniform | Semantic | Spectral)
  2) Optional CoTracker trajectory comparison GIF/PNG under traj_output_dir
     (Uniform | Semantic | Spectral)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

# Headless SLURM / login nodes: must set backend before pyplot import.
import matplotlib

matplotlib.use("Agg")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

from feat_extractor import feature_extract
from get_semantic_points import get_points_from_clustering
from utils import colors, convert_points_for_tracking


def vis_trail_full(
    video: np.ndarray,
    kpts: np.ndarray,
    kpts_vis: np.ndarray,
    kpts_queries=None,
    cluster_ids=None,
    line_thickness: int = 1,
    fade: bool = True,
):
    """Draw FULL trajectory history from each point's query frame to the current frame.

    Unlike omni_vis.vis_trail (which only keeps ~fps/2 recent frames), this keeps the
    entire tracked path so the last-frame PNG shows the whole-video trajectory.
    """
    import colorsys

    import cv2
    from matplotlib import colormaps
    from PIL import Image as PILImage

    color_map = colormaps["jet"]
    if kpts_queries is None:
        kpts_queries = np.zeros(kpts.shape[1], dtype=int)
    if kpts_vis is None:
        kpts_vis = np.ones(kpts.shape[:2], dtype=bool)

    num_imgs, num_pts = kpts.shape[:2]
    if cluster_ids is not None:
        max_cid = max(int(np.max(cluster_ids)), 1)
    else:
        max_cid = 1

    frames = []
    for i in range(num_imgs):
        img_curr = np.ascontiguousarray(video[i].copy())

        for t in range(i):
            # Mild age fade, but never drop old segments (alpha=0).
            if fade:
                age = i - t
                alpha = float(max(0.25, 1.0 - 0.75 * (age / max(i, 1))))
            else:
                alpha = 1.0

            img1 = img_curr.copy()
            drew = False
            for j in range(num_pts):
                if kpts_queries[j] > t:
                    continue
                if kpts_vis[t, j] <= 0 or kpts_vis[t + 1, j] <= 0:
                    continue

                if cluster_ids is not None:
                    color = np.array(color_map(cluster_ids[j] / max_cid)[:3]) * 255
                else:
                    color = np.array(color_map(j / max(1, float(num_pts - 1)))[:3]) * 255
                hsv = colorsys.rgb_to_hsv(color[0], color[1], color[2])
                color = colorsys.hsv_to_rgb(hsv[0], hsv[1], hsv[2])

                pt1 = kpts[t, j]
                pt2 = kpts[t + 1, j]
                p1 = (int(round(pt1[0])), int(round(pt1[1])))
                p2 = (int(round(pt2[0])), int(round(pt2[1])))
                cv2.line(img1, p1, p2, color, thickness=line_thickness, lineType=16)
                drew = True

            if drew:
                img_curr = cv2.addWeighted(img1, alpha, img_curr, 1 - alpha, 0)

        for j in range(num_pts):
            if kpts_queries[j] > i:
                continue
            if kpts_vis[i, j] <= 0:
                continue
            if cluster_ids is not None:
                color = np.array(color_map(cluster_ids[j] / max_cid)[:3]) * 255
            else:
                color = np.array(color_map(j / max(1, float(num_pts - 1)))[:3]) * 255
            pt1 = kpts[i, j]
            p1 = (int(round(pt1[0])), int(round(pt1[1])))
            cv2.circle(img_curr, p1, 2, color, -1, lineType=16)

        frames.append(PILImage.fromarray(img_curr.astype(np.uint8)))
    return frames


def load_video_geotram(
    video_path: Path,
    num_frames_clustering: int,
):
    """Load full video + uniformly subsampled clustering frames.

    Matches GeoTRAM/datasets/utils.py style:
      1) try decord.VideoReader
      2) fallback to OpenCV VideoCapture (many SSv2 .webm need this)

    Returns:
        video_full: (T_full, H, W, C) uint8 RGB
        video_cluster: (1, T_c, H, W, C) uint8 RGB
        frames_id_dict: {cluster_frame_idx -> full_frame_idx}
        fps: float
    """
    frames_all = None
    fps = 12.0

    try:
        from decord import VideoReader

        vr = VideoReader(str(video_path), num_threads=1)
        if len(vr) > 0 and float(vr.get_avg_fps()) > 0:
            frames_all = vr.get_batch(list(range(len(vr)))).asnumpy()
            fps = float(vr.get_avg_fps())
    except Exception:
        frames_all = None

    if frames_all is None:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        fps_cap = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps_cap > 1e-3:
            fps = fps_cap
        buf = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            buf.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        if not buf:
            raise RuntimeError(f"No frames decoded: {video_path}")
        frames_all = np.stack(buf, axis=0)

    if frames_all.dtype != np.uint8:
        frames_all = np.clip(frames_all, 0, 255).astype(np.uint8)

    n = len(frames_all)
    t_c = min(num_frames_clustering, n)
    idx = np.linspace(0, n - 1, t_c, dtype=int)
    video_cluster = frames_all[idx][None]  # (1, T_c, H, W, C)
    frames_id_dict = {i: int(idx[i]) for i in range(len(idx))}
    return frames_all, video_cluster, frames_id_dict, fps


def _base_sampling_args(**overrides) -> SimpleNamespace:
    defaults = dict(
        clustering_method="bipartite",
        merge_ratio=25,
        num_iters=11,
        n_clusters=32,
        spectral_K=32,
        spectral_alpha=5.0,
        spectral_K_knn=20,
        use_eigengap=False,
        spectral_K_max=12,
        num_points_per_entity=16,
        use_connected_components=False,
        debug_mode=False,
        min_cluster_size=0,
        max_flicker_transitions=0,
        max_solo_flips=0,
        filter_single_patch_islands=False,
        min_compactness=0.0,
        total_point_budget=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def make_semantic_args(num_points_per_entity: int) -> SimpleNamespace:
    """Original semantic-aware sampling: bipartite soft-matching, no quality filters."""
    return _base_sampling_args(
        clustering_method="bipartite",
        merge_ratio=25,
        num_iters=11,
        num_points_per_entity=num_points_per_entity,
    )


def make_spectral_args(
    num_points_per_entity: int,
    total_point_budget,
) -> SimpleNamespace:
    """Quality-filtered spectral sampling (filtered3.1.2 production config)."""
    return _base_sampling_args(
        clustering_method="spectral",
        spectral_alpha=5.0,
        spectral_K_knn=20,
        use_eigengap=True,
        spectral_K_max=12,
        num_points_per_entity=num_points_per_entity,
        filter_single_patch_islands=True,
        min_cluster_size=3,
        max_flicker_transitions=5,
        max_solo_flips=5,
        min_compactness=0.3,
        total_point_budget=total_point_budget,
    )


def make_uniform_grid_points(
    height: int,
    width: int,
    n_points: int,
    n_frames: int,
    query_frame: int = 0,
):
    """Uniform spatial grid seeds in clustering-frame coordinates.

    Returns:
        points_list: length n_frames; points only on ``query_frame``
        labels_list: matching per-point labels (0..N-1)
    """
    n_points = max(int(n_points), 1)
    side = int(np.ceil(np.sqrt(n_points)))
    # Inset from borders so points sit inside the frame.
    xs = np.linspace(width / (side + 1), width * side / (side + 1), side)
    ys = np.linspace(height / (side + 1), height * side / (side + 1), side)
    pts = []
    for y in ys:
        for x in xs:
            pts.append([float(x), float(y)])
            if len(pts) >= n_points:
                break
        if len(pts) >= n_points:
            break
    pts = np.asarray(pts[:n_points], dtype=np.float32)
    labels = np.arange(len(pts), dtype=np.int64)

    q = int(np.clip(query_frame, 0, max(n_frames - 1, 0)))
    points_list = [np.zeros((0, 2), dtype=np.float32) for _ in range(n_frames)]
    labels_list = [np.zeros((0,), dtype=np.int64) for _ in range(n_frames)]
    points_list[q] = pts
    labels_list[q] = labels
    return points_list, labels_list


def collect_points(points_list, frame_id=None) -> np.ndarray:
    """Stack sampled points into (N, 2) [x, y]."""
    if frame_id is not None:
        if frame_id < 0 or frame_id >= len(points_list):
            return np.zeros((0, 2), dtype=np.float32)
        candidates = [points_list[frame_id]]
    else:
        candidates = points_list

    pts = []
    for frame_pts in candidates:
        if frame_pts is None or len(frame_pts) == 0:
            continue
        arr = np.asarray(frame_pts, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 2:
            continue
        pts.append(arr[:, :2])
    if not pts:
        return np.zeros((0, 2), dtype=np.float32)
    return np.concatenate(pts, axis=0)


def choose_viz_frame(points_list, n_frames: int, mode: str) -> int:
    if n_frames <= 0:
        return 0
    if mode == "first":
        return 0
    if mode == "middle":
        return n_frames // 2
    counts = [len(p) if p is not None else 0 for p in points_list]
    if not counts or sum(counts) == 0:
        return n_frames // 2
    return int(np.argmax(counts))


def render_panel(
    frame_rgb: np.ndarray,
    cluster_labels: np.ndarray,
    points_xy: np.ndarray,
    overlay_alpha: float = 0.42,
    point_radius: int = 5,
) -> np.ndarray:
    """Cluster overlay + white hollow points on one frame. Returns RGB uint8."""
    frame_rgb = np.asarray(frame_rgb)
    if frame_rgb.dtype != np.uint8:
        frame_rgb = np.clip(frame_rgb, 0, 255).astype(np.uint8)
    frame_rgb = frame_rgb.copy()
    h, w = frame_rgb.shape[:2]
    p, q = cluster_labels.shape

    base = Image.fromarray(frame_rgb)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw_overlay = ImageDraw.Draw(overlay)

    for pi in range(p):
        for qi in range(q):
            cid = int(cluster_labels[pi, qi])
            if cid < 0:
                continue
            colour = colors[cid % len(colors)]
            x0 = int(qi * w / q)
            y0 = int(pi * h / p)
            x1 = int((qi + 1) * w / q)
            y1 = int((pi + 1) * h / p)
            draw_overlay.rectangle(
                [x0, y0, max(x0, x1 - 1), max(y0, y1 - 1)],
                fill=(*colour, int(255 * overlay_alpha)),
            )

    composed = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(composed)
    for x, y in points_xy:
        cx, cy = float(x), float(y)
        if not (0 <= cx < w and 0 <= cy < h):
            continue
        r = point_radius
        bbox = [cx - r, cy - r, cx + r, cy + r]
        draw.ellipse(bbox, outline=(0, 0, 0), width=2)
        draw.ellipse(
            [cx - r + 1, cy - r + 1, cx + r - 1, cy + r - 1],
            outline=(255, 255, 255),
            width=2,
        )
    return np.asarray(composed)


def save_comparison_figure(
    original_rgb: np.ndarray,
    uniform_rgb: np.ndarray,
    semantic_rgb: np.ndarray,
    spectral_rgb: np.ndarray,
    out_path: Path,
    video_name: str,
    dpi: int = 150,
):
    """Save 4-panel figure: Original | Uniform | Semantic | Spectral."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.stem}.writing.png"
    fig = None
    try:
        fig, axes = plt.subplots(1, 4, figsize=(22.0, 5.2))
        panels = (
            (axes[0], original_rgb, "Original"),
            (axes[1], uniform_rgb, "Uniform Sampling"),
            (axes[2], semantic_rgb, "Semantic Sampling"),
            (axes[3], spectral_rgb, "Spectral Sampling (Ours)"),
        )
        for ax, img, title in panels:
            ax.imshow(img)
            ax.axis("off")
            ax.text(
                0.5,
                -0.045,
                title,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=12,
                color="black",
            )
        fig.suptitle(video_name, fontsize=12, y=0.98)
        plt.tight_layout(pad=0.35, rect=(0, 0.06, 1, 0.94))
        fig.savefig(tmp_path, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.12)
        os.replace(tmp_path, out_path)
    finally:
        if fig is not None:
            plt.close(fig)
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _label_traj_frame(frame: Image.Image, title: str) -> np.ndarray:
    """Add a small title bar above a trajectory frame."""
    w, h = frame.size
    canvas = Image.new("RGB", (w, h + 28), (255, 255, 255))
    canvas.paste(frame, (0, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), title, fill=(0, 0, 0))
    return np.asarray(canvas)


def save_traj_comparison_gif(
    frames_uni,
    frames_sem,
    frames_spe,
    out_gif: Path,
    video_name: str,
    fps: float = 8.0,
):
    """Side-by-side trajectory GIF: Uniform | Semantic | Spectral."""
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    n = min(len(frames_uni), len(frames_sem), len(frames_spe))
    if n == 0:
        raise RuntimeError("Empty trajectory frames")

    combined = []
    for i in range(n):
        panels = [
            _label_traj_frame(frames_uni[i], f"Uniform  |  {video_name}"),
            _label_traj_frame(frames_sem[i], f"Semantic  |  {video_name}"),
            _label_traj_frame(frames_spe[i], f"Spectral (Ours)  |  {video_name}"),
        ]
        h = max(p.shape[0] for p in panels)
        padded = []
        for p in panels:
            if p.shape[0] < h:
                pad = np.zeros((h - p.shape[0], p.shape[1], 3), dtype=np.uint8)
                p = np.concatenate([p, pad], axis=0)
            padded.append(p)
        gap = np.full((h, 8, 3), 255, dtype=np.uint8)
        combined.append(
            np.concatenate([padded[0], gap, padded[1], gap, padded[2]], axis=1)
        )

    tmp_gif = out_gif.parent / f".{out_gif.stem}.writing.gif"
    duration = 1.0 / max(fps, 1e-3)
    imageio.mimsave(tmp_gif, combined, loop=0, duration=duration)
    os.replace(tmp_gif, out_gif)

    # Save the last tracked frame (full trail after tracking completes)
    out_png = out_gif.with_suffix(".png")
    Image.fromarray(combined[-1]).save(out_png)


def run_cotracker_vis(
    cotracker,
    video_full: np.ndarray,
    points_list,
    labels_list,
    frames_id_dict: dict,
    device: torch.device,
    fps: float,
):
    """Track sampled seeds on the full video and render motion trails."""
    queries, cluster_ids = convert_points_for_tracking(
        points_list,
        labels_list,
        frames_id_dict=frames_id_dict,
        use_connected_components=False,
        device=device,
    )
    if queries.numel() == 0:
        raise RuntimeError("No query points to track")

    # CoTracker expects (B, T, C, H, W) float
    video_t = (
        torch.from_numpy(video_full)
        .permute(0, 3, 1, 2)
        .unsqueeze(0)
        .float()
        .to(device)
    )
    with torch.no_grad():
        pred_tracks, pred_visibility = cotracker(
            video_t,
            queries=queries,
            backward_tracking=True,
        )

    tracks = pred_tracks.detach().cpu().squeeze(0).numpy()
    vis = pred_visibility.detach().cpu().squeeze(0).numpy()
    query_t = queries.detach().cpu().squeeze(0).numpy()[:, 0].astype(np.int32)

    frames = vis_trail_full(
        video_full,
        tracks,
        vis,
        query_t,
        cluster_ids=cluster_ids,
        line_thickness=1,
        fade=True,
    )
    del video_t, pred_tracks, pred_visibility, queries
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return frames


def list_videos(video_root: Path, extensions: tuple) -> list:
    """List videos under root (fast path for flat SSv2 directory)."""
    ext_set = {e.lower() for e in extensions}
    videos = []

    with os.scandir(video_root) as it:
        entries = list(it)
    has_subdirs = any(e.is_dir(follow_symlinks=False) for e in entries)
    if not has_subdirs:
        for e in entries:
            if e.is_file(follow_symlinks=True) and Path(e.name).suffix.lower() in ext_set:
                videos.append(Path(e.path))
        return sorted(videos)

    for dirpath, _dirnames, filenames in os.walk(video_root, followlinks=False):
        for name in filenames:
            if Path(name).suffix.lower() in ext_set:
                videos.append(Path(dirpath) / name)
    return sorted(videos)


def load_video_list_from_csv(csv_path: Path) -> list:
    import pandas as pd

    df = pd.read_csv(csv_path)
    if "video_path" not in df.columns:
        raise ValueError(f"{csv_path} must contain a video_path column")
    return [Path(p) for p in df["video_path"].tolist()]


def load_ssv2_small_ids(few_shot_dir: Path) -> set:
    """Load video ids from ssv2_small train/val/test few-shot JSONs.

    Each JSON is a list of {"id": "...", "label": int}. Returns string ids.
    Prefers the union of train/val/test; falls back to master_few_shot.json.
    """
    import json

    few_shot_dir = Path(few_shot_dir)
    split_files = [
        few_shot_dir / "train_few_shot.json",
        few_shot_dir / "val_few_shot.json",
        few_shot_dir / "test_few_shot.json",
    ]
    ids = set()
    loaded = []
    for path in split_files:
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        n_before = len(ids)
        for item in data:
            if isinstance(item, dict) and "id" in item:
                ids.add(str(item["id"]))
            else:
                ids.add(str(item))
        loaded.append(f"{path.name}:{len(ids) - n_before}")

    if not ids:
        master = few_shot_dir / "master_few_shot.json"
        if not master.exists():
            raise FileNotFoundError(
                f"No train/val/test/master few-shot JSONs under {few_shot_dir}"
            )
        with open(master, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            if isinstance(item, dict) and "id" in item:
                ids.add(str(item["id"]))
            else:
                ids.add(str(item))
        loaded.append(f"{master.name}:{len(ids)}")

    print(
        f"[SSV2-small] loaded {len(ids)} ids from {', '.join(loaded)}",
        flush=True,
    )
    return ids


def resolve_videos_from_ids(
    video_root: Path,
    video_ids: set,
    extensions: tuple,
) -> list:
    """Map few-shot ids to existing video files; skip missing / non-ssv2-small."""
    video_root = Path(video_root)
    videos = []
    missing = 0
    for vid_id in sorted(video_ids, key=lambda x: (len(x), x)):
        found = None
        for ext in extensions:
            cand = video_root / f"{vid_id}{ext}"
            if cand.is_file():
                found = cand
                break
        if found is None:
            missing += 1
            continue
        videos.append(found)
    print(
        f"[SSV2-small] matched {len(videos)} videos under {video_root} "
        f"(missing files: {missing})",
        flush=True,
    )
    return videos


def process_one_video(
    video_path: Path,
    feat_extractor: feature_extract,
    out_path: Path,
    num_frames_clustering: int,
    num_points_per_entity: int,
    total_point_budget,
    viz_frame_mode: str,
    points_mode: str,
    make_traj_vis: bool,
    traj_out_path: Path | None,
    cotracker,
    device: torch.device,
    write_sampling_png: bool,
) -> str:
    try:
        video_full, video_cluster, frames_id_dict, fps = load_video_geotram(
            video_path, num_frames_clustering
        )
    except Exception as exc:
        return f"load_failed:{exc}"

    if video_cluster.ndim != 5 or video_cluster.shape[1] < 1:
        return "bad_shape"

    dino_features = feat_extractor(video_cluster, model_type="dino")
    if dino_features.ndim == 5:
        dino_features = dino_features[0]
    elif dino_features.ndim != 4:
        return f"bad_dino_shape_{tuple(dino_features.shape)}"

    semantic_args = make_semantic_args(num_points_per_entity)
    spectral_args = make_spectral_args(num_points_per_entity, total_point_budget)

    sem_pts, sem_labels, _, sem_info = get_points_from_clustering(
        semantic_args,
        video_cluster,
        feat_extractor,
        debug_vis_root="",
        dino_features=dino_features,
        return_cluster_info=True,
    )
    spe_pts, spe_labels, _, spe_info = get_points_from_clustering(
        spectral_args,
        video_cluster,
        feat_extractor,
        debug_vis_root="",
        dino_features=dino_features,
        return_cluster_info=True,
    )

    n_frames = video_cluster.shape[1]
    frame_id = choose_viz_frame(spe_pts, n_frames, viz_frame_mode)
    frame_id = int(np.clip(frame_id, 0, n_frames - 1))
    frame_rgb = video_cluster[0, frame_id]
    h, w = frame_rgb.shape[:2]

    # Uniform grid: same budget as spectral (fallback 256 if budget disabled).
    n_uniform = int(total_point_budget) if total_point_budget else 256
    if n_uniform <= 0:
        n_uniform = 256
    uni_pts, uni_labels = make_uniform_grid_points(
        height=h,
        width=w,
        n_points=n_uniform,
        n_frames=n_frames,
        query_frame=frame_id,
    )
    # No cluster overlay for uniform panel (all -1).
    empty_labels = np.full_like(sem_info["feat_cluster_labels"][frame_id], -1)

    if write_sampling_png:
        point_frame = frame_id if points_mode == "viz_frame" else None
        original = np.asarray(frame_rgb)
        if original.dtype != np.uint8:
            original = np.clip(original, 0, 255).astype(np.uint8)
        uniform = render_panel(
            frame_rgb,
            empty_labels,
            collect_points(uni_pts, frame_id=point_frame),
        )
        left = render_panel(
            frame_rgb,
            sem_info["feat_cluster_labels"][frame_id],
            collect_points(sem_pts, frame_id=point_frame),
        )
        right = render_panel(
            frame_rgb,
            spe_info["feat_cluster_labels"][frame_id],
            collect_points(spe_pts, frame_id=point_frame),
        )
        save_comparison_figure(
            original_rgb=original,
            uniform_rgb=uniform,
            semantic_rgb=left,
            spectral_rgb=right,
            out_path=out_path,
            video_name=video_path.name,
        )

    if make_traj_vis and traj_out_path is not None:
        frames_uni = run_cotracker_vis(
            cotracker,
            video_full,
            uni_pts,
            uni_labels,
            frames_id_dict,
            device,
            fps,
        )
        frames_sem = run_cotracker_vis(
            cotracker,
            video_full,
            sem_pts,
            sem_labels,
            frames_id_dict,
            device,
            fps,
        )
        frames_spe = run_cotracker_vis(
            cotracker,
            video_full,
            spe_pts,
            spe_labels,
            frames_id_dict,
            device,
            fps,
        )
        save_traj_comparison_gif(
            frames_uni,
            frames_sem,
            frames_spe,
            traj_out_path,
            video_name=video_path.name,
            fps=min(fps, 12.0),
        )

    return "ok"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare uniform / semantic-aware / quality-filtered spectral sampling"
        )
    )
    parser.add_argument(
        "--video_paths",
        type=str,
        nargs="+",
        default=None,
        help="Explicit video file paths to process (highest priority)",
    )
    parser.add_argument(
        "--video_root",
        type=str,
        default=None,
        help="Root directory of SSv2 webm videos (used if --video_paths/--csv_path unset)",
    )
    parser.add_argument(
        "--csv_path",
        type=str,
        default=None,
        help="Optional CSV with video_path column "
        "(used if --video_paths unset; overrides --video_root scan)",
    )
    parser.add_argument(
        "--few_shot_dir",
        type=str,
        default="",
        help="Directory with train/val/test_few_shot.json for ssv2_small, "
        "e.g. $GEOTRAM_PT_DATA/few_shot_info/ssv2_small. Only these ids under "
        "--video_root are processed. Empty string scans all videos.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./vis_outputs/semaware_vs_spectral_compar",
        help="Directory for sampling comparison PNGs",
    )
    parser.add_argument(
        "--traj_output_dir",
        type=str,
        default="./vis_outputs/semaware_vs_spectral_traj_vis",
        help="Directory for CoTracker trajectory comparison GIFs/PNGs",
    )
    parser.add_argument(
        "--make_traj_vis",
        action="store_true",
        help="Also run CoTracker and save trajectory comparison GIFs",
    )
    parser.add_argument("--num_frames_clustering", type=int, default=32)
    parser.add_argument("--num_points_per_entity", type=int, default=16)
    parser.add_argument(
        "--total_point_budget",
        type=int,
        default=256,
        help="Point budget for uniform + spectral sides (0 -> 256 for uniform, "
        "disables spectral budget)",
    )
    parser.add_argument(
        "--viz_frame",
        type=str,
        default="most_points",
        choices=["most_points", "middle", "first"],
        help="Which clustering frame to visualize for sampling PNG",
    )
    parser.add_argument(
        "--points_mode",
        type=str,
        default="all",
        choices=["all", "viz_frame"],
        help="Draw all query points, or only points sampled on the viz frame",
    )
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most this many videos (after sorting / offset)",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N videos (for multi-GPU shard splits)",
    )
    parser.add_argument(
        "--extensions",
        type=str,
        default=".webm,.mp4,.avi",
        help="Comma-separated video extensions",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Overwrite existing comparison outputs",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="cuda / cuda:0 / cpu (default: auto).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.device is not None and args.device.startswith("cuda"):
        # Keep visibility mapping simple; default cuda:0 is fine on single-GPU jobs.
        pass

    device = torch.device(
        args.device
        if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Compute device: {device}", flush=True)

    if args.video_paths:
        videos = [Path(p) for p in args.video_paths]
        missing = [str(p) for p in videos if not p.is_file()]
        if missing:
            print(
                f"WARNING: {len(missing)} video paths not found "
                f"(will fail per-video): {missing[:5]}",
                flush=True,
            )
    elif args.csv_path:
        videos = load_video_list_from_csv(Path(args.csv_path))
    else:
        if not args.video_root:
            raise ValueError("Provide --video_paths, --csv_path or --video_root")
        exts = tuple(
            e.strip() if e.strip().startswith(".") else f".{e.strip()}"
            for e in args.extensions.split(",")
            if e.strip()
        )
        video_root = Path(args.video_root)
        if not video_root.exists():
            raise FileNotFoundError(f"Video root not found: {video_root}")

        few_shot_dir = (args.few_shot_dir or "").strip()
        if few_shot_dir:
            video_ids = load_ssv2_small_ids(Path(few_shot_dir))
            videos = resolve_videos_from_ids(video_root, video_ids, exts)
        else:
            print(f"Scanning ALL videos under {video_root} ...", flush=True)
            videos = list_videos(video_root, exts)

    if args.offset:
        videos = videos[args.offset :]
    if args.limit is not None:
        videos = videos[: args.limit]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_dir = Path(args.traj_output_dir)
    traj_dir.mkdir(parents=True, exist_ok=True)

    print(f"Videos to process: {len(videos)}", flush=True)
    print(f"Sampling PNG dir: {out_dir}", flush=True)
    print(f"Traj GIF dir:     {traj_dir}", flush=True)
    print(f"make_traj_vis:    {args.make_traj_vis}", flush=True)
    if len(videos) > 15000 and args.limit is None:
        print(
            "[WARN] Large job (>15k videos); prefer LIMIT=50/1000 first.",
            flush=True,
        )

    budget = (
        args.total_point_budget
        if args.total_point_budget and args.total_point_budget > 0
        else None
    )
    feat_extractor = feature_extract()

    cotracker = None
    if args.make_traj_vis:
        print("Loading CoTracker3...", flush=True)
        cotracker = torch.hub.load(
            "facebookresearch/co-tracker", "cotracker3_offline"
        ).to(device)
        cotracker.eval()

    ok = skipped = failed = 0
    fail_log = out_dir / "failed_videos.txt"

    for video_path in tqdm(videos, desc="Compare sampling"):
        if not video_path.exists():
            failed += 1
            with open(fail_log, "a", encoding="utf-8") as f:
                f.write(f"{video_path}\tmissing_file\n")
            continue

        # Preserve original dataset filename for lookup:
        #   100013.webm → 100013.webm.png / 100013.webm.gif
        out_path = out_dir / f"{video_path.name}.png"
        traj_path = traj_dir / f"{video_path.name}.gif"

        need_sampling = args.rerun or not out_path.exists()
        need_traj = args.make_traj_vis and (args.rerun or not traj_path.exists())
        if not need_sampling and not need_traj:
            skipped += 1
            continue

        try:
            status = process_one_video(
                video_path=video_path,
                feat_extractor=feat_extractor,
                out_path=out_path,
                num_frames_clustering=args.num_frames_clustering,
                num_points_per_entity=args.num_points_per_entity,
                total_point_budget=budget,
                viz_frame_mode=args.viz_frame,
                points_mode=args.points_mode,
                make_traj_vis=need_traj,
                traj_out_path=traj_path if need_traj else None,
                cotracker=cotracker,
                device=device,
                write_sampling_png=need_sampling,
            )
            if status == "ok":
                ok += 1
            else:
                failed += 1
                with open(fail_log, "a", encoding="utf-8") as f:
                    f.write(f"{video_path}\t{status}\n")
        except Exception as exc:  # pylint: disable=broad-exception-caught
            failed += 1
            print(f"[FAIL] {video_path}: {exc}", flush=True)
            with open(fail_log, "a", encoding="utf-8") as f:
                f.write(f"{video_path}\t{exc}\n")
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"Done. ok={ok}  skipped={skipped}  failed={failed}", flush=True)
    print(f"Sampling PNGs: {out_dir}", flush=True)
    if args.make_traj_vis:
        print(f"Trajectory GIFs: {traj_dir}", flush=True)


if __name__ == "__main__":
    main()
