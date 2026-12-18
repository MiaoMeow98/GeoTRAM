#!/usr/bin/env python3
"""Paper-style relative-3D trajectory visualization for SSv2-small.

For each video:
  Left  : RGB last frame + sparse 2D trails
  Right : relative 3D space (x,y image-normalized, z relative depth)

Relative 3D matches GeoTRAM training convention:
  xy ∈ [-1, 1] from pixel coords; z = 2 * normalize(depth) - 1.

Prefer ``--video_paths`` for an explicit list of webms, or ``--video_ids``.
Pass --few_shot_dir to process only the ssv2_small train/val/test ids.
Reads tracks from --feat_dump_dir; computes depth on the fly when missing.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "Opt__VideoDepthAnything_repo") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "Opt__VideoDepthAnything_repo"))

import imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import colormaps
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PIL import Image
from tqdm import tqdm

from visualize_semaware_spectral_compar import load_ssv2_small_ids


def load_video_rgb(video_path: Path) -> np.ndarray:
    """Load full RGB video with the same decoder as point tracking.

    Uses ``load_video_pyvideo_reader`` so frame count/order matches feat_dump tracks.
    Falls back to GeoTRAM-style decord/OpenCV only if that fails.
    """
    import contextlib
    import io

    from new_video_loader import load_video_pyvideo_reader

    try:
        # Silence per-video "Processing ..." spam from the shared loader.
        with contextlib.redirect_stdout(io.StringIO()):
            ok, video, _ = load_video_pyvideo_reader(
                str(video_path),
                return_tensor=False,
                use_float=False,
                sample_all_frames=True,
            )
        if ok and video is not None:
            # [B, T, C, H, W] -> [T, H, W, C]
            frames = np.transpose(video[0], (0, 2, 3, 1))
            if frames.dtype != np.uint8:
                frames = np.clip(frames, 0, 255).astype(np.uint8)
            return frames
    except Exception as exc:
        print(f"[WARN] pyvideo_reader failed ({exc}); falling back", flush=True)

    from visualize_semaware_spectral_compar import load_video_geotram

    frames, _vc, _fd, _fps = load_video_geotram(video_path, num_frames_clustering=32)
    return frames


def draw_2d_panel_time(
    video: np.ndarray,
    tracks: np.ndarray,
    vis: np.ndarray,
    queries: np.ndarray,
    t_end: int | None = None,
) -> np.ndarray:
    """2D trails on frame ``t_end`` (default last), history from start→t_end.

    ``video`` is RGB. Pass RGB colors to OpenCV (do not convert to BGR).
    """
    import cv2

    t, n, _ = tracks.shape
    if t_end is None:
        t_end = t - 1
    t_end = int(np.clip(t_end, 0, t - 1))

    img = np.ascontiguousarray(video[t_end].copy())
    cmap = colormaps["viridis"]
    denom = max(t - 1, 1)
    for ti in range(t_end):
        color_rgb = tuple(int(c * 255) for c in cmap(ti / denom)[:3])
        for j in range(n):
            if queries[j] > ti:
                continue
            if vis[ti, j] <= 0 or vis[ti + 1, j] <= 0:
                continue
            p1 = (int(round(tracks[ti, j, 0])), int(round(tracks[ti, j, 1])))
            p2 = (int(round(tracks[ti + 1, j, 0])), int(round(tracks[ti + 1, j, 1])))
            cv2.line(img, p1, p2, color_rgb, 1, lineType=cv2.LINE_AA)
    for j in range(n):
        if queries[j] > t_end:
            continue
        if vis[t_end, j] <= 0:
            continue
        color_rgb = tuple(int(c * 255) for c in cmap(t_end / denom)[:3])
        p = (int(round(tracks[t_end, j, 0])), int(round(tracks[t_end, j, 1])))
        cv2.circle(img, p, 2, color_rgb, -1, lineType=cv2.LINE_AA)
    return img


def _to_numpy(x):
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def extract_tracks_on_the_fly(
    video_path: Path,
    device: torch.device,
    feat_extractor,
    cotracker,
    num_frames_clustering: int = 32,
    num_points_per_entity: int = 16,
    total_point_budget: int = 256,
    cache_pkl: Path | None = None,
) -> dict:
    """Run quality-filtered spectral sampling + CoTracker when feat_dump is missing."""
    if cache_pkl is not None and cache_pkl.exists():
        return load_feat_dump(cache_pkl)

    from visualize_semaware_spectral_compar import (
        load_video_geotram,
        make_spectral_args,
    )
    from get_semantic_points import get_points_from_clustering
    from utils import convert_points_for_tracking

    video_full, video_cluster, frames_id_dict, _fps = load_video_geotram(
        video_path, num_frames_clustering=num_frames_clustering
    )
    # Prefer same decoder as tracking dumps when possible
    try:
        video_full = load_video_rgb(video_path)
        # Rebuild frames_id_dict against full length
        t_c = min(num_frames_clustering, video_full.shape[0])
        idx = np.linspace(0, video_full.shape[0] - 1, t_c, dtype=int)
        video_cluster = video_full[idx][None]
        frames_id_dict = {i: int(idx[i]) for i in range(len(idx))}
    except Exception:
        pass

    args_sp = make_spectral_args(num_points_per_entity, total_point_budget)
    points_list, labels_list, _comp, _extra = get_points_from_clustering(
        args_sp,
        video_cluster,
        feat_extractor,
        debug_vis_root="",
        return_cluster_info=True,
    )
    queries, cluster_ids = convert_points_for_tracking(
        points_list,
        labels_list,
        frames_id_dict=frames_id_dict,
        use_connected_components=False,
        device=device,
    )
    if queries.numel() == 0:
        raise RuntimeError(f"No query points for on-the-fly tracking: {video_path}")

    video_t = (
        torch.from_numpy(video_full)
        .permute(0, 3, 1, 2)
        .unsqueeze(0)
        .float()
        .to(device)
    )
    with torch.no_grad():
        pred_tracks, pred_visibility = cotracker(
            video_t, queries=queries, backward_tracking=True
        )
    tracks = pred_tracks.detach().cpu().squeeze(0).numpy().astype(np.float32)
    vis = pred_visibility.detach().cpu().squeeze(0).numpy().astype(np.float32)
    q = queries.detach().cpu().squeeze(0).numpy()[:, 0].astype(np.int64)
    obj = np.asarray(cluster_ids, dtype=np.int64).reshape(-1)

    feat = {
        "tracks": tracks,
        "visibility": vis,
        "obj_ids": obj,
        "queries": q,
        "depth_features": None,
        "depth_maps": None,
    }
    if cache_pkl is not None:
        cache_pkl.parent.mkdir(parents=True, exist_ok=True)
        dump = {
            "pred_tracks": torch.from_numpy(tracks),
            "pred_visibility": torch.from_numpy(vis).bool(),
            "obj_ids": torch.from_numpy(obj),
            "point_queries": torch.from_numpy(q),
        }
        tmp = cache_pkl.with_suffix(".writing.pkl")
        with open(tmp, "wb") as f:
            pickle.dump(dump, f)
        os.replace(tmp, cache_pkl)
        print(f"[on-the-fly] cached tracks → {cache_pkl}", flush=True)

    del video_t, pred_tracks, pred_visibility, queries
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return feat


def load_feat_dump(pkl_path: Path) -> dict:
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)

    tracks = _to_numpy(raw["pred_tracks"])
    if tracks.ndim == 4:
        tracks = tracks[0]
    tracks = tracks.astype(np.float32)

    vis = _to_numpy(raw["pred_visibility"])
    if vis.ndim == 3:
        vis = vis[0]
    vis = vis.astype(np.float32)

    obj_ids = _to_numpy(raw.get("obj_ids"))
    if obj_ids is not None:
        obj_ids = obj_ids.reshape(-1).astype(np.int64)

    queries = _to_numpy(raw.get("point_queries", raw.get("per_point_queries")))
    if queries is not None:
        queries = queries.reshape(-1).astype(np.int64)
    else:
        queries = np.zeros(tracks.shape[1], dtype=np.int64)

    depth_feat = _to_numpy(raw.get("depth_features"))
    if depth_feat is not None:
        if depth_feat.ndim == 4:
            depth_feat = depth_feat[0]
        depth_feat = depth_feat.astype(np.float32)

    depth_maps = _to_numpy(raw.get("depth_maps"))
    if depth_maps is not None:
        if depth_maps.ndim == 4:
            depth_maps = depth_maps[0]
        depth_maps = depth_maps.astype(np.float32)

    return {
        "tracks": tracks,  # [T, N, 2] pixels
        "visibility": vis,  # [T, N]
        "obj_ids": obj_ids,  # [N] or None
        "queries": queries,  # [N]
        "depth_features": depth_feat,  # [T, N, 1] or None
        "depth_maps": depth_maps,  # [T, H, W] or None
    }


def build_depth_model(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.depth_source == "dpt":
        from dpt_depth import DinoDPTDepth

        print(f"Loading DINOv2 + DPT depth on {device}...", flush=True)
        return DinoDPTDepth(device=device)
    ckpt = (args.depth_checkpoint or "").strip()
    if not ckpt:
        candidates = [
            REPO_ROOT
            / "Opt__VideoDepthAnything_repo"
            / "checkpoints"
            / f"video_depth_anything_{args.depth_encoder}.pth",
        ]
        for c in candidates:
            if c.is_file():
                ckpt = str(c)
                break
    if not ckpt or not Path(ckpt).is_file():
        raise FileNotFoundError(
            f"Depth checkpoint not found for encoder={args.depth_encoder}. "
            f"Pass --depth_checkpoint explicitly."
        )
    print(f"Using depth checkpoint: {ckpt}", flush=True)
    print(f"Loading DepthWrapper on {device} (may take a while)...", flush=True)

    from geotram.models.depth_wrapper import DepthWrapper

    # DepthWrapper reads UPPERCASE config keys.
    model = DepthWrapper(
        config_dict={
            "ENCODER": args.depth_encoder,
            "INPUT_SIZE": args.depth_input_size,
            "MAX_RES": args.depth_max_res,
            "FP32": args.depth_fp32,
            "IS_METRICS": False,
            "DEVICE": device,
            "CHECKPOINT_PATH": ckpt,
        }
    )
    print("Depth model ready.", flush=True)
    return model


def sample_depth_numpy(depth_maps: np.ndarray, tracks_norm: np.ndarray, vis: np.ndarray):
    """Bilinear sample depth at normalized tracks. Returns [T, N, 1]."""
    from geotram.utils.depth_utils import sample_depth_at_tracks

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = sample_depth_at_tracks(depth_maps, tracks_norm, vis, device=device)
    return _to_numpy(out).astype(np.float32)


def normalize_relative_xyz(
    tracks_px: np.ndarray,
    depth_feat: np.ndarray,
    vis: np.ndarray,
    height: int,
    width: int,
    flip_y: bool = True,
) -> np.ndarray:
    """Build relative 3D coords [T, N, 3] in approx [-1, 1]^3.

    If flip_y=True, negate image-y so +y points toward the top of the frame
    (standard for paper 3D trajectory figures).
    """
    xy = tracks_px.astype(np.float32).copy()
    xy[..., 0] = (xy[..., 0] / max(width - 1, 1)) * 2.0 - 1.0
    xy[..., 1] = (xy[..., 1] / max(height - 1, 1)) * 2.0 - 1.0
    if flip_y:
        xy[..., 1] = -xy[..., 1]

    z = depth_feat.astype(np.float32).reshape(depth_feat.shape[0], depth_feat.shape[1])
    mask = vis > 0
    vals = z[mask]
    if vals.size == 0:
        z_rel = np.zeros_like(z)
    else:
        # Robust per-video normalize → [0, 1], then remap to [-1, 1]
        # (matches GeoTRAM motion branch comments).
        lo = float(np.percentile(vals, 2))
        hi = float(np.percentile(vals, 98))
        if hi - lo < 1e-6:
            z01 = np.zeros_like(z)
        else:
            z01 = np.clip((z - lo) / (hi - lo), 0.0, 1.0)
        z_rel = 2.0 * z01 - 1.0
        z_rel = np.where(mask, z_rel, 0.0)

    return np.concatenate([xy, z_rel[..., None]], axis=-1)


def select_representative_tracks(
    xyz: np.ndarray,
    vis: np.ndarray,
    obj_ids,
    max_tracks: int,
    min_vis_frac: float = 0.35,
) -> np.ndarray:
    """Pick sparse, high-motion, well-visible tracks (optionally balanced by cluster)."""
    t, n, _ = xyz.shape
    if n <= max_tracks:
        return np.arange(n, dtype=np.int64)

    scores = np.zeros(n, dtype=np.float64)
    for j in range(n):
        m = vis[:, j] > 0
        if m.sum() < max(3, int(min_vis_frac * t)):
            scores[j] = -1.0
            continue
        pts = xyz[m, j]
        # Path length in relative 3D + span (favors push/pull / away motion).
        step = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        span = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        scores[j] = step + 0.5 * span

    valid = np.where(scores > 0)[0]
    if valid.size == 0:
        # Fallback: most visible
        vis_count = (vis > 0).sum(axis=0)
        return np.argsort(-vis_count)[:max_tracks].astype(np.int64)

    if obj_ids is None:
        order = valid[np.argsort(-scores[valid])]
        return order[:max_tracks].astype(np.int64)

    # Round-robin across clusters by score.
    chosen = []
    clusters = {}
    for j in valid:
        cid = int(obj_ids[j])
        clusters.setdefault(cid, []).append(j)
    for cid in clusters:
        clusters[cid].sort(key=lambda j: -scores[j])

    while len(chosen) < max_tracks and clusters:
        empty = []
        for cid, lst in clusters.items():
            if not lst:
                empty.append(cid)
                continue
            chosen.append(lst.pop(0))
            if len(chosen) >= max_tracks:
                break
        for cid in empty:
            clusters.pop(cid, None)
    return np.asarray(chosen, dtype=np.int64)


def draw_2d_panel(
    video: np.ndarray,
    tracks: np.ndarray,
    vis: np.ndarray,
    queries: np.ndarray,
    obj_ids,
    color_mode: str,
    t_end: int | None = None,
) -> np.ndarray:
    if color_mode == "time" or obj_ids is None:
        return draw_2d_panel_time(video, tracks, vis, queries, t_end=t_end)

    from visualize_semaware_spectral_compar import vis_trail_full

    frames = vis_trail_full(
        video,
        tracks,
        vis,
        kpts_queries=queries,
        cluster_ids=obj_ids,
        line_thickness=1,
        fade=True,
    )
    if t_end is None:
        return np.asarray(frames[-1])
    t_end = int(np.clip(t_end, 0, len(frames) - 1))
    return np.asarray(frames[t_end])


def draw_3d_panel(
    xyz: np.ndarray,
    vis: np.ndarray,
    obj_ids,
    color_mode: str,
    elev: float,
    azim: float,
    queries=None,
    t_end: int | None = None,
    title: str = "Relative 3D Trajectories",
    fig_size=(5.2, 5.0),
):
    """Render one 3D view to an RGB uint8 array.

    Uses the same visibility + query-frame rules as the 2D panel.
    If ``t_end`` is set, only trajectory history up to that frame is drawn
    (for synchronized motion GIFs).
    """
    fig = plt.figure(figsize=fig_size, dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    t, n, _ = xyz.shape
    if t_end is None:
        t_end = t - 1
    t_end = int(np.clip(t_end, 0, t - 1))

    cmap = colormaps["viridis"]
    cluster_cmap = colormaps["tab20"]
    if queries is None:
        queries = np.zeros(n, dtype=np.int64)
    else:
        queries = np.asarray(queries).reshape(-1).astype(np.int64)
    frame_idx = np.arange(t)

    for j in range(n):
        pts = xyz[:, j]
        m = (
            (vis[:, j] > 0)
            & (frame_idx >= int(queries[j]))
            & (frame_idx <= t_end)
        )
        if m.sum() < 2:
            # Still show a single visible point at t_end if present.
            if m.sum() == 1:
                gi = int(np.where(m)[0][0])
                ax.scatter(
                    pts[gi, 0],
                    pts[gi, 1],
                    pts[gi, 2],
                    c=[cmap(gi / max(t - 1, 1))[:3]],
                    s=14,
                    depthshade=False,
                    linewidths=0,
                )
            continue
        idx = np.where(m)[0]
        splits = np.where(np.diff(idx) > 1)[0] + 1
        groups = np.split(idx, splits)
        for g in groups:
            if len(g) < 2:
                if len(g) == 1:
                    gi = int(g[0])
                    ax.scatter(
                        pts[gi, 0],
                        pts[gi, 1],
                        pts[gi, 2],
                        c=[cmap(gi / max(t - 1, 1))[:3]],
                        s=14,
                        depthshade=False,
                        linewidths=0,
                    )
                continue
            seg = pts[g]
            if color_mode == "cluster" and obj_ids is not None:
                cid = int(obj_ids[j])
                color = cluster_cmap((cid % 20) / 19.0)[:3]
                ax.plot(
                    seg[:, 0],
                    seg[:, 1],
                    seg[:, 2],
                    color=color,
                    linewidth=1.4,
                    alpha=0.9,
                )
            else:
                segments = np.stack([seg[:-1], seg[1:]], axis=1)
                t0 = g[0] / max(t - 1, 1)
                t1 = g[-1] / max(t - 1, 1)
                colors = cmap(np.linspace(t0, t1, len(segments)))[:, :3]
                lc = Line3DCollection(
                    segments, colors=colors, linewidths=1.4, alpha=0.95
                )
                ax.add_collection3d(lc)
            ax.scatter(
                seg[0, 0],
                seg[0, 1],
                seg[0, 2],
                c="0.35",
                s=8,
                depthshade=False,
                linewidths=0,
            )
            ax.scatter(
                seg[-1, 0],
                seg[-1, 1],
                seg[-1, 2],
                c=[cmap(g[-1] / max(t - 1, 1))[:3]],
                s=14,
                depthshade=False,
                linewidths=0,
            )

    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_zlim(-1.05, 1.05)
    ax.set_xlabel("x", labelpad=2, fontsize=9)
    ax.set_ylabel("y (image up)", labelpad=2, fontsize=9)
    ax.set_zlabel(r"$z_{rel}$", labelpad=2, fontsize=9)
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=11, pad=8)
    ax.tick_params(labelsize=7)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)

    fig.tight_layout(pad=0.4)
    fig.canvas.draw()
    if hasattr(fig.canvas, "buffer_rgba"):
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    else:
        w, h = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)
    plt.close(fig)
    return buf


def compose_dual_panel(img2d: np.ndarray, img3d: np.ndarray, vid_id: str) -> np.ndarray:
    # Match heights
    h = max(img2d.shape[0], img3d.shape[0])
    def _pad(im):
        if im.shape[0] == h:
            return im
        top = (h - im.shape[0]) // 2
        bot = h - im.shape[0] - top
        return np.pad(im, ((top, bot), (0, 0), (0, 0)), constant_values=255)

    left = _pad(img2d)
    right = _pad(img3d)
    gap = np.full((h, 12, 3), 255, dtype=np.uint8)
    body = np.concatenate([left, gap, right], axis=1)

    # Header bar with labels
    header_h = 36
    header = np.full((header_h, body.shape[1], 3), 255, dtype=np.uint8)
    canvas = np.concatenate([header, body], axis=0)
    pil = Image.fromarray(canvas)
    from PIL import ImageDraw, ImageFont

    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/dejavu/DejaVuSans.ttf", 16
        )
        font_s = ImageFont.truetype(
            "/usr/share/fonts/dejavu/DejaVuSans.ttf", 12
        )
    except Exception:
        font = ImageFont.load_default()
        font_s = font
    draw.text((12, 8), "2D Trajectories", fill=(20, 20, 20), font=font)
    draw.text(
        (left.shape[1] + 24, 8),
        "Relative 3D Trajectories",
        fill=(20, 20, 20),
        font=font,
    )
    try:
        draw.text(
            (body.shape[1] - 8, 10),
            f"id={vid_id}",
            fill=(90, 90, 90),
            font=font_s,
            anchor="ra",
        )
    except TypeError:
        draw.text(
            (body.shape[1] - 120, 10),
            f"id={vid_id}",
            fill=(90, 90, 90),
            font=font_s,
        )
    return np.asarray(pil)


def atomic_save_png(arr: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing.png")
    Image.fromarray(arr).save(tmp, format="png")
    os.replace(tmp, path)


def make_orbit_gif(
    xyz: np.ndarray,
    vis: np.ndarray,
    obj_ids,
    color_mode: str,
    elev: float,
    out_path: Path,
    n_views: int = 36,
    queries=None,
):
    frames = []
    for i in range(n_views):
        azim = -60.0 + (360.0 * i / n_views)
        frame = draw_3d_panel(
            xyz,
            vis,
            obj_ids,
            color_mode=color_mode,
            elev=elev,
            azim=azim,
            queries=queries,
            title="Relative 3D (orbit)",
            fig_size=(4.8, 4.6),
        )
        frames.append(frame)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, frames, duration=0.08, loop=0)


def make_motion_gif(
    video: np.ndarray,
    tracks: np.ndarray,
    xyz: np.ndarray,
    vis: np.ndarray,
    queries: np.ndarray,
    obj_ids,
    color_mode: str,
    elev: float,
    azim: float,
    vid_id: str,
    out_path: Path,
    duration: float = 0.08,
    stride: int = 1,
):
    """Synchronized GIF: left 2D grows start→end, right 3D grows start→end."""
    t = tracks.shape[0]
    frames = []
    indices = list(range(0, t, max(1, int(stride))))
    if indices[-1] != t - 1:
        indices.append(t - 1)

    for t_end in indices:
        img2d = draw_2d_panel(
            video,
            tracks,
            vis,
            queries,
            obj_ids,
            color_mode=color_mode,
            t_end=t_end,
        )
        img3d = draw_3d_panel(
            xyz,
            vis,
            obj_ids,
            color_mode=color_mode,
            elev=elev,
            azim=azim,
            queries=queries,
            t_end=t_end,
            title=f"Relative 3D  t={t_end + 1}/{t}",
            fig_size=(4.8, 4.6),
        )
        frames.append(compose_dual_panel(img2d, img3d, vid_id))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".writing.gif")
    imageio.mimsave(tmp, frames, duration=duration, loop=0)
    os.replace(tmp, out_path)


def resolve_depth_features(
    feat: dict,
    video_rgb: np.ndarray,
    depth_model,
    cache_path: Path | None,
    disparity_to_depth: bool,
):
    """Return depth_features [T, N, 1] aligned with feat tracks."""
    tracks = feat["tracks"]
    vis = feat["visibility"]
    t, n, _ = tracks.shape

    if feat["depth_features"] is not None:
        df = feat["depth_features"]
        if df.shape[0] == t and df.shape[1] == n:
            return df
        print(
            f"[WARN] ignoring feat depth_features shape {df.shape}, expected ({t},{n},…)",
            flush=True,
        )

    if cache_path is not None and cache_path.exists():
        try:
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)
            df = _to_numpy(cached.get("depth_features"))
            if df is not None:
                if df.ndim == 4:
                    df = df[0]
                df = df.astype(np.float32)
                if df.shape[0] == t and df.shape[1] == n:
                    return df
                print(
                    f"[WARN] depth cache shape mismatch {df.shape} vs tracks "
                    f"({t},{n}); recomputing",
                    flush=True,
                )
        except Exception as exc:
            print(f"[WARN] bad depth cache {cache_path}: {exc}", flush=True)

    h, w = video_rgb.shape[1], video_rgb.shape[2]

    if feat["depth_maps"] is not None and feat["depth_maps"].shape[0] == t:
        depth_maps = feat["depth_maps"]
    else:
        if depth_model is None:
            raise RuntimeError(
                "Depth required but no depth_features/depth_maps and no depth model"
            )
        depth_maps, _ = depth_model.generate_depth_map(
            video_rgb,
            disparity_to_depth=disparity_to_depth,
        )
        depth_maps = _to_numpy(depth_maps).astype(np.float32)

    # Align spatial size if needed
    dh, dw = depth_maps.shape[-2:]
    tracks_for_norm = tracks.copy()
    if (dh, dw) != (h, w):
        # Tracks are in original video pixels; scale to depth map size.
        tracks_for_norm[..., 0] = tracks[..., 0] * (dw - 1) / max(w - 1, 1)
        tracks_for_norm[..., 1] = tracks[..., 1] * (dh - 1) / max(h - 1, 1)
        h, w = dh, dw

    tracks_norm = tracks_for_norm.astype(np.float32)
    tracks_norm[..., 0] = (tracks_norm[..., 0] / max(w - 1, 1)) * 2.0 - 1.0
    tracks_norm[..., 1] = (tracks_norm[..., 1] / max(h - 1, 1)) * 2.0 - 1.0

    if depth_model is not None:
        depth_feat = depth_model.sample_depth_at_tracks(
            depth_maps, tracks_norm, vis
        )
        depth_feat = _to_numpy(depth_feat).astype(np.float32)
        if depth_feat.ndim == 4:
            depth_feat = depth_feat[0]
    else:
        depth_feat = sample_depth_numpy(depth_maps, tracks_norm, vis)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".writing.pkl")
        with open(tmp, "wb") as f:
            pickle.dump(
                {
                    "depth_features": depth_feat,
                    "num_frames": int(t),
                    "num_points": int(n),
                },
                f,
            )
        os.replace(tmp, cache_path)

    return depth_feat


def temporal_subsample(feat: dict, video: np.ndarray, num_frames: int):
    t = feat["tracks"].shape[0]
    tv = video.shape[0]
    t_use = min(t, tv)
    if t != tv:
        # Truncate to shared length
        feat = {
            **feat,
            "tracks": feat["tracks"][:t_use],
            "visibility": feat["visibility"][:t_use],
            "depth_features": (
                None
                if feat["depth_features"] is None
                else feat["depth_features"][:t_use]
            ),
            "depth_maps": (
                None if feat["depth_maps"] is None else feat["depth_maps"][:t_use]
            ),
        }
        video = video[:t_use]
        t = t_use

    if num_frames is None or num_frames <= 0 or num_frames >= t:
        return feat, video

    idx = np.linspace(0, t - 1, num_frames, dtype=int)
    # Map each query frame to the nearest kept index.
    q_new = np.array(
        [int(np.argmin(np.abs(idx - int(q)))) for q in feat["queries"]],
        dtype=np.int64,
    )
    feat = {
        **feat,
        "tracks": feat["tracks"][idx],
        "visibility": feat["visibility"][idx],
        "queries": q_new,
        "depth_features": (
            None if feat["depth_features"] is None else feat["depth_features"][idx]
        ),
        "depth_maps": (
            None if feat["depth_maps"] is None else feat["depth_maps"][idx]
        ),
    }
    return feat, video[idx]


def process_one(
    video_path: Path,
    feat_path,
    out_png: Path,
    out_motion_gif,
    out_orbit_gif,
    depth_model,
    depth_cache_path,
    args,
    feat_extractor=None,
    cotracker=None,
    track_cache_pkl: Path | None = None,
):
    if feat_path is not None and Path(feat_path).is_file():
        feat = load_feat_dump(Path(feat_path))
    else:
        if feat_extractor is None or cotracker is None:
            raise RuntimeError(
                f"No feat_dump for {video_path.stem} and on-the-fly models not loaded"
            )
        print(f"[on-the-fly] extracting tracks for {video_path.stem} ...", flush=True)
        device = torch.device(
            args.device
            if args.device
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        feat = extract_tracks_on_the_fly(
            video_path=video_path,
            device=device,
            feat_extractor=feat_extractor,
            cotracker=cotracker,
            num_frames_clustering=args.num_frames if args.num_frames > 0 else 32,
            cache_pkl=track_cache_pkl,
        )

    video_full = load_video_rgb(video_path)
    feat, video = temporal_subsample(feat, video_full, args.num_frames)

    if feat["tracks"].shape[0] != video.shape[0]:
        raise RuntimeError(
            f"Frame mismatch after subsample: tracks={feat['tracks'].shape[0]} "
            f"video={video.shape[0]}"
        )

    depth_feat = resolve_depth_features(
        feat,
        video,
        depth_model,
        depth_cache_path,
        disparity_to_depth=args.disparity_to_depth,
    )
    feat["depth_features"] = depth_feat

    h, w = video.shape[1], video.shape[2]
    xyz = normalize_relative_xyz(
        feat["tracks"], depth_feat, feat["visibility"], h, w, flip_y=True
    )

    n_pts = int(xyz.shape[1])
    if args.max_tracks is None or args.max_tracks <= 0 or args.max_tracks >= n_pts:
        keep = np.arange(n_pts, dtype=np.int64)
    else:
        keep = select_representative_tracks(
            xyz,
            feat["visibility"],
            feat["obj_ids"],
            max_tracks=args.max_tracks,
        )
    print(
        f"[{video_path.stem}] drawing {len(keep)}/{n_pts} trajectories "
        f"(max_tracks={args.max_tracks})",
        flush=True,
    )
    tracks_s = feat["tracks"][:, keep]
    vis_s = feat["visibility"][:, keep]
    xyz_s = xyz[:, keep]
    q_s = feat["queries"][keep]
    obj_s = None if feat["obj_ids"] is None else feat["obj_ids"][keep]

    # Static last-frame panel
    img2d = draw_2d_panel(
        video, tracks_s, vis_s, q_s, obj_s, color_mode=args.color_mode
    )
    img3d = draw_3d_panel(
        xyz_s,
        vis_s,
        obj_s,
        color_mode=args.color_mode,
        elev=args.elev,
        azim=args.azim,
        queries=q_s,
    )
    panel = compose_dual_panel(img2d, img3d, video_path.stem)
    atomic_save_png(panel, out_png)

    # Synchronized motion GIF: 2D + 3D grow together from start→end
    if args.make_motion_gif and out_motion_gif is not None:
        make_motion_gif(
            video=video,
            tracks=tracks_s,
            xyz=xyz_s,
            vis=vis_s,
            queries=q_s,
            obj_ids=obj_s,
            color_mode=args.color_mode,
            elev=args.elev,
            azim=args.azim,
            vid_id=video_path.stem,
            out_path=out_motion_gif,
            duration=args.gif_duration,
            stride=args.gif_stride,
        )

    if args.make_orbit_gif and out_orbit_gif is not None:
        make_orbit_gif(
            xyz_s,
            vis_s,
            obj_s,
            color_mode=args.color_mode,
            elev=args.elev,
            out_path=out_orbit_gif,
            n_views=args.orbit_views,
            queries=q_s,
        )


def parse_args():
    p = argparse.ArgumentParser(description="Relative 3D trajectory visualization")
    p.add_argument(
        "--video_root",
        type=str,
        default="",
        help="Root directory of SSv2 videos (used when --video_paths is unset)",
    )
    p.add_argument(
        "--feat_dump_dir",
        type=str,
        required=True,
        help="Directory of per-video track pickles, e.g. "
        "$GEOTRAM_PT_DATA/cotracker3_spectral_sampling/ssv2/feat_dump",
    )
    p.add_argument(
        "--few_shot_dir",
        type=str,
        default="",
        help="ssv2_small train/val/test JSON dir, e.g. "
        "$GEOTRAM_PT_DATA/few_shot_info/ssv2_small; empty disables filter",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default="./vis_outputs/relative3D_traj",
    )
    p.add_argument(
        "--depth_cache_dir",
        type=str,
        default="./vis_outputs/relative3D_traj_depth_cache",
        help="Cache sampled depth_features here to speed reruns",
    )
    p.add_argument("--extensions", type=str, default=".webm,.mp4")
    p.add_argument(
        "--video_paths",
        type=str,
        nargs="+",
        default=None,
        help="Explicit video file paths (highest priority). "
        "Example: .../100484.webm .../100055.webm",
    )
    p.add_argument(
        "--video_ids",
        type=str,
        default="",
        help="Comma-separated video ids to process (e.g. 184,65066,100017). "
        "Used when --video_paths is unset; overrides few-shot filtering.",
    )
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--rerun", action="store_true")
    p.add_argument(
        "--num_frames",
        type=int,
        default=48,
        help="Temporal subsample for viz/depth (0 = all frames)",
    )
    p.add_argument(
        "--max_tracks",
        type=int,
        default=256,
        help="Max trajectories to draw (256 = full budget; <=0 keeps all)",
    )
    p.add_argument(
        "--color_mode",
        type=str,
        choices=["time", "cluster"],
        default="time",
    )
    p.add_argument("--elev", type=float, default=22.0)
    p.add_argument("--azim", type=float, default=-60.0)
    p.add_argument(
        "--make_motion_gif",
        action="store_true",
        default=True,
        help="Write synced 2D|3D motion GIF (default ON)",
    )
    p.add_argument(
        "--no_motion_gif",
        action="store_false",
        dest="make_motion_gif",
        help="Disable motion GIF",
    )
    p.add_argument(
        "--gif_stride",
        type=int,
        default=1,
        help="Use every N-th frame in motion GIF (1=all)",
    )
    p.add_argument(
        "--gif_duration",
        type=float,
        default=0.08,
        help="Seconds per GIF frame",
    )
    p.add_argument("--make_orbit_gif", action="store_true")
    p.add_argument("--orbit_views", type=int, default=36)
    p.add_argument("--device", type=str, default=None)
    p.add_argument(
        "--depth_source",
        type=str,
        default="vda",
        choices=["vda", "dpt"],
        help="vda = Video-Depth-Anything (default); dpt = DINOv2 + DPT head "
        "(facebook/dpt-dinov2-base-nyu). The other --depth_* options apply to vda only.",
    )
    p.add_argument("--depth_encoder", type=str, default="vitb")
    p.add_argument(
        "--depth_checkpoint",
        type=str,
        default="",
        help="Optional path to video_depth_anything_*.pth",
    )
    p.add_argument("--depth_input_size", type=int, default=518)
    p.add_argument("--depth_max_res", type=int, default=1280)
    p.add_argument("--depth_fp32", action="store_true")
    p.add_argument(
        "--disparity_to_depth",
        action="store_true",
        default=True,
        help="Convert VDA disparity to normalized depth (default True)",
    )
    p.add_argument(
        "--no_disparity_to_depth",
        action="store_false",
        dest="disparity_to_depth",
    )
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    motion_gif_dir = out_dir / "motion_gifs"
    orbit_gif_dir = out_dir / "orbit_gifs"
    if args.make_motion_gif:
        motion_gif_dir.mkdir(parents=True, exist_ok=True)
    if args.make_orbit_gif:
        orbit_gif_dir.mkdir(parents=True, exist_ok=True)
    feat_dir = Path(args.feat_dump_dir)
    if not feat_dir.exists():
        raise FileNotFoundError(f"feat_dump_dir not found: {feat_dir}")

    cache_dir = Path(args.depth_cache_dir) if args.depth_cache_dir else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    exts = tuple(
        e.strip() if e.strip().startswith(".") else f".{e.strip()}"
        for e in args.extensions.split(",")
        if e.strip()
    )
    video_root = Path(args.video_root)
    few = (args.few_shot_dir or "").strip()
    video_ids_arg = (args.video_ids or "").strip()
    video_paths_arg = args.video_paths

    print(f"Indexing feat_dump under {feat_dir} ...", flush=True)
    available = set()
    with os.scandir(feat_dir) as it:
        for entry in it:
            name = entry.name
            if entry.is_file() and name.endswith(".pkl"):
                available.add(name[:-4])
    print(f"feat_dump entries: {len(available)}", flush=True)

    track_cache_dir = out_dir / "on_the_fly_feat_dump"
    track_cache_dir.mkdir(parents=True, exist_ok=True)

    if video_paths_arg:
        kept = []
        for raw in video_paths_arg:
            path = Path(raw)
            if not path.is_file():
                print(f"[WARN] video not found: {path}", flush=True)
                continue
            vid_id = path.stem
            fp = feat_dir / f"{vid_id}.pkl"
            if not fp.is_file():
                fp = None
                print(
                    f"[WARN] no feat_dump for id={vid_id}; will track on the fly",
                    flush=True,
                )
            kept.append((path, fp))
        print(
            f"video_paths mode: {len(kept)} / {len(video_paths_arg)} ready",
            flush=True,
        )
    elif video_ids_arg:
        req_ids = [x.strip() for x in video_ids_arg.split(",") if x.strip()]
        kept = []
        for vid_id in req_ids:
            found = None
            for ext in exts:
                cand = video_root / f"{vid_id}{ext}"
                if cand.is_file():
                    found = cand
                    break
            if found is None:
                print(f"[WARN] video not found for id={vid_id}", flush=True)
                continue
            fp = feat_dir / f"{vid_id}.pkl"
            if not fp.is_file():
                # allow on-the-fly later
                fp = None
                print(
                    f"[WARN] no feat_dump for id={vid_id}; will track on the fly",
                    flush=True,
                )
            kept.append((found, fp))
        print(f"video_ids mode: {len(kept)} / {len(req_ids)} ready", flush=True)
    elif few:
        ids = load_ssv2_small_ids(Path(few))
        # Avoid 10k×exists on NFS: intersect ids with feat stems, then probe video once.
        cand_ids = sorted(ids & available, key=lambda x: (len(x), x))
        kept = []
        missing_video = 0
        for vid_id in cand_ids:
            found = None
            for ext in exts:
                cand = video_root / f"{vid_id}{ext}"
                if cand.is_file():
                    found = cand
                    break
            if found is None:
                missing_video += 1
                continue
            kept.append((found, feat_dir / f"{vid_id}.pkl"))
        print(
            f"ssv2_small∩feat: {len(kept)} (missing video file: {missing_video}, "
            f"ids without feat: {len(ids - available)})",
            flush=True,
        )
    else:
        from visualize_semaware_spectral_compar import list_videos

        videos = list_videos(video_root, exts)
        kept = []
        missing_feat = 0
        for vp in videos:
            if vp.stem in available:
                kept.append((vp, feat_dir / f"{vp.stem}.pkl"))
            else:
                missing_feat += 1
        print(
            f"Videos with feat_dump: {len(kept)} (missing feat: {missing_feat})",
            flush=True,
        )

    if args.offset:
        kept = kept[args.offset :]
    if args.limit is not None:
        kept = kept[: args.limit]
    print(f"Will process: {len(kept)} videos", flush=True)

    # Need depth model unless every pkl already has depth_features (unlikely).
    depth_model = build_depth_model(args)
    print(
        f"Depth encoder={args.depth_encoder} device={args.device or 'auto'} "
        f"color_mode={args.color_mode} max_tracks={args.max_tracks}",
        flush=True,
    )

    need_otf = any(fp is None for _vp, fp in kept)
    feat_extractor = None
    cotracker = None
    if need_otf:
        from feat_extractor import feature_extract

        device = torch.device(
            args.device
            if args.device
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        print("Loading DINO + CoTracker for on-the-fly tracking ...", flush=True)
        feat_extractor = feature_extract()
        cotracker = torch.hub.load(
            "facebookresearch/co-tracker", "cotracker3_offline"
        ).to(device)
        cotracker.eval()

    n_ok = n_skip = n_fail = 0
    for video_path, feat_path in tqdm(kept, desc="relative3D"):
        out_png = out_dir / f"{video_path.stem}.png"
        out_motion = motion_gif_dir / f"{video_path.stem}.gif"
        out_orbit = orbit_gif_dir / f"{video_path.stem}.gif"
        need_motion = args.make_motion_gif and (not out_motion.exists())
        need_orbit = args.make_orbit_gif and (not out_orbit.exists())
        if out_png.exists() and not args.rerun and not need_motion and not need_orbit:
            print(
                f"[skip] {video_path.stem}: outputs exist (pass --rerun to regenerate)",
                flush=True,
            )
            n_skip += 1
            continue
        # Cache key includes num_frames so changing subsample does not reuse bad shapes.
        nf = int(args.num_frames) if args.num_frames and args.num_frames > 0 else 0
        src = "_dpt" if args.depth_source == "dpt" else ""
        cache_path = (
            None
            if cache_dir is None
            else cache_dir / f"{video_path.stem}_f{nf}{src}_depth.pkl"
        )
        track_cache = track_cache_dir / f"{video_path.stem}.pkl"
        try:
            process_one(
                video_path=video_path,
                feat_path=feat_path,
                out_png=out_png,
                out_motion_gif=out_motion if args.make_motion_gif else None,
                out_orbit_gif=out_orbit if args.make_orbit_gif else None,
                depth_model=depth_model,
                depth_cache_path=cache_path,
                args=args,
                feat_extractor=feat_extractor,
                cotracker=cotracker,
                track_cache_pkl=track_cache,
            )
            n_ok += 1
        except Exception as e:
            n_fail += 1
            print(f"[FAIL] {video_path.stem}: {e}", flush=True)

    print(
        f"Done. ok={n_ok} skipped={n_skip} failed={n_fail} → {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
