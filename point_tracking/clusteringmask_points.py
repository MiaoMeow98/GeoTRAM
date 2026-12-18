"""
Visualize clustering mask + sampled points for a single video.

Outputs:
  1) cluster_mask_gif  — clean per-frame cluster overlay (no IDs, no black filter blocks)
  2) cluster_mask_debug_gif — same GIF with filter markers + cluster IDs
  3) cluster_mask_png  — plain cluster overlay on frame 0
  4) sampling_png      — 4-panel: Original | Uniform | Semantic | Spectral
  5) peak_frames/      — per-peak-frame left=cluster+markers, right=filtered+points
"""

from __future__ import annotations

import argparse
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

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from feat_extractor import feature_extract
from get_semantic_points import (
    get_points_from_clustering,
    save_cluster_debug_gif,
)
from visualize_semaware_spectral_compar import (
    choose_viz_frame,
    collect_points,
    load_video_geotram,
    make_semantic_args,
    make_spectral_args,
    make_uniform_grid_points,
    render_panel,
    save_comparison_figure,
)
from utils import colors


def parse_args():
    p = argparse.ArgumentParser(description="Single-video clustering mask + points viz")
    p.add_argument("--video_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--num_frames_clustering", type=int, default=32)
    p.add_argument("--num_points_per_entity", type=int, default=16)
    p.add_argument("--total_point_budget", type=int, default=256)
    p.add_argument("--viz_frame", type=str, default="most_points",
                   choices=["most_points", "middle", "first"])
    p.add_argument("--points_mode", type=str, default="all",
                   choices=["all", "viz_frame"])
    p.add_argument("--device", type=str, default=None)
    p.add_argument(
        "--save_all_cluster_masks",
        action="store_true",
        help="Save quality-filtered spectral clustering mask as PNG for every frame.",
    )
    return p.parse_args()


def _render_plain_cluster_overlay(
    frame_rgb: np.ndarray,
    cluster_labels: np.ndarray,
    overlay_alpha: float = 0.4,
    draw_ids: bool = False,
) -> Image.Image:
    """Render a plain cluster overlay for a single frame."""
    frame_rgb = np.asarray(frame_rgb)
    if frame_rgb.dtype != np.uint8:
        frame_rgb = np.clip(frame_rgb, 0, 255).astype(np.uint8)

    h, w = frame_rgb.shape[:2]
    p, q = cluster_labels.shape
    ph, pw = h // p, w // q

    overlay = Image.fromarray(frame_rgb.copy())
    draw = ImageDraw.Draw(overlay)
    for pi in range(p):
        for qi in range(q):
            x0, y0 = qi * pw, pi * ph
            x1, y1 = x0 + pw, y0 + ph
            cid = int(cluster_labels[pi, qi])
            colour = colors[cid % len(colors)]
            patch = Image.new("RGB", (pw, ph), colour)
            overlay.paste(
                Image.blend(Image.fromarray(frame_rgb[y0:y1, x0:x1]), patch, overlay_alpha),
                (x0, y0),
            )
            if draw_ids:
                draw.text((x0 + pw // 2 - 4, y0 + ph // 2 - 4), str(cid), fill=(255, 255, 255))
    return overlay


def _save_clean_cluster_mask_gif(
    video_frames: np.ndarray,
    feat_cluster_labels: np.ndarray,
    out_gif: Path,
    fps: float = 8.0,
):
    """Save a per-frame cluster overlay GIF with colors only: no IDs, no black blocks."""
    out_gif = Path(out_gif)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    n_frames = feat_cluster_labels.shape[0]
    frames = []
    for t in range(n_frames):
        img = _render_plain_cluster_overlay(
            video_frames[0, t],
            feat_cluster_labels[t],
            overlay_alpha=0.4,
            draw_ids=False,
        )
        frames.append(np.asarray(img))
    imageio.mimsave(out_gif, frames, fps=fps)


def _render_filtered_cluster_overlay(
    frame_rgb: np.ndarray,
    cluster_labels: np.ndarray,
    noisy_patch_mask,
    flicker_discard: set,
    island_mask_t,
    compact_discard: set,
    overlay_alpha: float = 0.4,
) -> Image.Image:
    """Render a single frame with quality-filter markers."""
    frame_rgb = np.asarray(frame_rgb)
    if frame_rgb.dtype != np.uint8:
        frame_rgb = np.clip(frame_rgb, 0, 255).astype(np.uint8)

    h, w = frame_rgb.shape[:2]
    p, q = cluster_labels.shape
    ph, pw = h // p, w // q

    overlay = Image.fromarray(frame_rgb.copy())
    draw = ImageDraw.Draw(overlay)
    for pi in range(p):
        for qi in range(q):
            x0, y0 = qi * pw, pi * ph
            x1, y1 = x0 + pw, y0 + ph
            cid = int(cluster_labels[pi, qi])

            marker = None
            if noisy_patch_mask is not None and noisy_patch_mask[pi, qi]:
                marker = "f"
            elif island_mask_t is not None and island_mask_t[pi, qi]:
                marker = "i"
            elif cid in flicker_discard:
                marker = "c"
            elif cid in compact_discard:
                marker = "s"

            if marker is None:
                colour = colors[cid % len(colors)]
                patch = Image.new("RGB", (pw, ph), colour)
                overlay.paste(
                    Image.blend(Image.fromarray(frame_rgb[y0:y1, x0:x1]), patch, overlay_alpha),
                    (x0, y0),
                )
                draw.text((x0 + pw // 2 - 4, y0 + ph // 2 - 4), str(cid), fill=(255, 255, 255))
            else:
                patch = Image.new("RGB", (pw, ph), (0, 0, 0))
                overlay.paste(
                    Image.blend(Image.fromarray(frame_rgb[y0:y1, x0:x1]), patch, 0.7),
                    (x0, y0),
                )
                draw.text((x0 + pw // 2 - 4, y0 + ph // 2 - 4), marker, fill=(255, 255, 255))

    return overlay


def _save_cluster_debug_stills(
    out_dir: Path,
    video_name: str,
    video_cluster: np.ndarray,
    spe_info: dict,
    sem_info: dict,
    frame0_id: int,
    sampling_frame_id: int,
):
    """
    Save side-by-side comparable stills so we can distinguish:
      - spectral vs semantic
      - raw vs filtered
      - frame 0 vs selected sampling frame
    """
    compare_dir = out_dir / "cluster_debug_stills"
    compare_dir.mkdir(parents=True, exist_ok=True)

    frame_specs = [
        ("frame000", frame0_id),
        (f"sampling_frame{sampling_frame_id:03d}", sampling_frame_id),
    ]

    for tag, fid in frame_specs:
        frame_rgb = video_cluster[0, fid]
        island_mask_t = (
            spe_info["island_removed_masks"][fid]
            if spe_info.get("island_removed_masks", None) is not None
            else None
        )

        spectral_plain = _render_plain_cluster_overlay(
            frame_rgb, spe_info["feat_cluster_labels"][fid], draw_ids=True
        )
        spectral_filtered = _render_filtered_cluster_overlay(
            frame_rgb,
            spe_info["feat_cluster_labels"][fid],
            noisy_patch_mask=spe_info.get("noisy_patch_mask", None),
            flicker_discard=spe_info.get("flicker_discard", set()),
            island_mask_t=island_mask_t,
            compact_discard=spe_info.get("compact_discard", set()),
        )
        semantic_plain = _render_plain_cluster_overlay(
            frame_rgb, sem_info["feat_cluster_labels"][fid], draw_ids=True
        )

        spectral_plain.save(compare_dir / f"{video_name}_spectral_plain_{tag}.png")
        spectral_filtered.save(compare_dir / f"{video_name}_spectral_filtered_{tag}.png")
        semantic_plain.save(compare_dir / f"{video_name}_semantic_plain_{tag}.png")


def _save_per_frame_quality_filtered_cluster_masks(
    out_dir: Path,
    video_frames: np.ndarray,
    feat_cluster_labels: np.ndarray,
    noisy_patch_mask,
    flicker_discard: set,
    island_removed_masks,
    compact_discard: set,
):
    """
    Save quality-filtered spectral clustering mask for every frame.

    Rendering matches `save_cluster_debug_gif` marker semantics:
      - f: solo-flip (noisy_patch_mask)
      - i: island removed (island_removed_masks[t])
      - c: flicker discarded (cluster id in flicker_discard)
      - s: scattered/compactness discarded (cluster id in compact_discard)
    """
    n_frames, P, Q = feat_cluster_labels.shape[:3]
    H, W = video_frames[0].shape[1], video_frames[0].shape[2]
    ph, pw = H // P, W // Q

    save_dir = out_dir / "per_frame_quality_filtered_cluster_masks"
    save_dir.mkdir(parents=True, exist_ok=True)

    # Island masks are per-frame (list length T). Some callers might provide None.
    if island_removed_masks is not None and len(island_removed_masks) != n_frames:
        raise ValueError(
            f"island_removed_masks length mismatch: {len(island_removed_masks)} vs {n_frames}"
        )

    for t in range(n_frames):
        frame_rgb = video_frames[0, t].copy()
        img = Image.fromarray(frame_rgb)
        draw = ImageDraw.Draw(img)

        lbl = feat_cluster_labels[t]  # (P, Q)

        for pi in range(P):
            for qi in range(Q):
                cid = int(lbl[pi, qi])

                marker = None
                if noisy_patch_mask is not None and noisy_patch_mask[pi, qi]:
                    marker = "f"
                elif island_removed_masks is not None and island_removed_masks[t][pi, qi]:
                    marker = "i"
                elif cid in flicker_discard:
                    marker = "c"
                elif cid in compact_discard:
                    marker = "s"

                x0, y0 = qi * pw, pi * ph
                patch = img.crop((x0, y0, x0 + pw, y0 + ph))

                if marker is None:
                    colour = colors[cid % len(colors)]
                    patch_colour = Image.new("RGB", (pw, ph), colour)
                    blended = Image.blend(patch, patch_colour, 0.4)
                    img.paste(blended, (x0, y0))
                    draw.text((x0 + pw // 2 - 4, y0 + ph // 2 - 4), str(cid), fill=(255, 255, 255))
                else:
                    patch_black = Image.new("RGB", (pw, ph), (0, 0, 0))
                    blended = Image.blend(patch, patch_black, 0.7)
                    img.paste(blended, (x0, y0))
                    draw.text((x0 + pw // 2 - 4, y0 + ph // 2 - 4), marker, fill=(255, 255, 255))

        img.save(save_dir / f"frame_{t:03d}.png")


def main():
    args = parse_args()
    video_path = Path(args.video_path)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        args.device if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device: {device}", flush=True)

    video_name = video_path.stem

    # ── Load video ──
    video_full, video_cluster, frames_id_dict, fps = load_video_geotram(
        video_path, args.num_frames_clustering
    )
    print(f"Video loaded: {video_full.shape}, cluster frames: {video_cluster.shape}", flush=True)

    # ── Extract DINO features ──
    feat_ext = feature_extract()
    dino_features = feat_ext(video_cluster, model_type="dino")
    if dino_features.ndim == 5:
        dino_features = dino_features[0]

    n_frames = video_cluster.shape[1]
    h, w = video_cluster.shape[2], video_cluster.shape[3]
    budget = args.total_point_budget if args.total_point_budget > 0 else None

    # ── Spectral clustering (Quality-filtered) ──
    spectral_args = make_spectral_args(args.num_points_per_entity, budget)
    spe_pts, spe_labels, spe_comp, spe_info = get_points_from_clustering(
        spectral_args,
        video_cluster,
        feat_ext,
        debug_vis_root="",
        dino_features=dino_features,
        cluster_debug_path=str(out_dir / f"{video_name}_cluster_mask_debug.gif"),
        peak_frames_path=str(out_dir / f"{video_name}_peak_frames"),
        plain_cluster_viz=False,
        return_cluster_info=True,
    )

    _save_clean_cluster_mask_gif(
        video_cluster,
        spe_info["feat_cluster_labels"],
        out_dir / f"{video_name}_cluster_mask.gif",
    )

    # Print how we will pick the final sampling frame.
    # `choose_viz_frame(..., mode="most_points")` picks the frame with the largest number
    # of spectral query points among all clustering frames.
    spe_counts = [len(p) if p is not None else 0 for p in spe_pts]
    if spe_counts:
        # Top-3 for a quick sanity check in logs.
        top3 = sorted([(i, c) for i, c in enumerate(spe_counts)], key=lambda x: x[1], reverse=True)[:3]
        print(f"[SamplingFrame] spectral points per frame (top3): {top3}", flush=True)

    # Also save a plain cluster overlay PNG (frame 0)
    save_cluster_debug_gif(
        video_cluster,
        spe_info["feat_cluster_labels"],
        str(out_dir / f"{video_name}_cluster_plain.gif"),
        plain=True,
    )

    # ── Semantic clustering ──
    semantic_args = make_semantic_args(args.num_points_per_entity)
    sem_pts, sem_labels, _, sem_info = get_points_from_clustering(
        semantic_args,
        video_cluster,
        feat_ext,
        debug_vis_root="",
        dino_features=dino_features,
        return_cluster_info=True,
    )

    # ── 4-panel sampling comparison ──
    frame_id = choose_viz_frame(spe_pts, n_frames, args.viz_frame)
    frame_id = int(np.clip(frame_id, 0, n_frames - 1))
    print(
        f"[SamplingFrame] mode={args.viz_frame} selected frame_id={frame_id} "
        f"(spectral_points={len(spe_pts[frame_id]) if len(spe_pts) > frame_id else 'NA'})",
        flush=True,
    )
    frame_rgb = video_cluster[0, frame_id]

    n_uniform = budget if budget else 256
    uni_pts, uni_labels = make_uniform_grid_points(
        height=h, width=w, n_points=n_uniform,
        n_frames=n_frames, query_frame=frame_id,
    )
    empty_labels = np.full_like(sem_info["feat_cluster_labels"][frame_id], -1)

    point_frame = frame_id if args.points_mode == "viz_frame" else None
    original = np.asarray(frame_rgb)
    if original.dtype != np.uint8:
        original = np.clip(original, 0, 255).astype(np.uint8)

    uniform_panel = render_panel(frame_rgb, empty_labels,
                                 collect_points(uni_pts, frame_id=point_frame))
    semantic_panel = render_panel(frame_rgb, sem_info["feat_cluster_labels"][frame_id],
                                  collect_points(sem_pts, frame_id=point_frame))
    spectral_panel = render_panel(frame_rgb, spe_info["feat_cluster_labels"][frame_id],
                                   collect_points(spe_pts, frame_id=point_frame))

    _save_cluster_debug_stills(
        out_dir=out_dir,
        video_name=video_name,
        video_cluster=video_cluster,
        spe_info=spe_info,
        sem_info=sem_info,
        frame0_id=0,
        sampling_frame_id=frame_id,
    )

    save_comparison_figure(
        original_rgb=original,
        uniform_rgb=uniform_panel,
        semantic_rgb=semantic_panel,
        spectral_rgb=spectral_panel,
        out_path=out_dir / f"{video_name}_sampling_comparison.png",
        video_name=video_path.name,
    )

    if args.save_all_cluster_masks:
        _save_per_frame_quality_filtered_cluster_masks(
            out_dir=out_dir,
            video_frames=video_cluster,
            feat_cluster_labels=spe_info["feat_cluster_labels"],
            noisy_patch_mask=spe_info.get("noisy_patch_mask", None),
            flicker_discard=spe_info.get("flicker_discard", set()),
            island_removed_masks=spe_info.get("island_removed_masks", None),
            compact_discard=spe_info.get("compact_discard", set()),
        )
        print(
            f"[PerFrameMask] saved to {out_dir / 'per_frame_quality_filtered_cluster_masks'}",
            flush=True,
        )

    print(f"\nOutputs saved to {out_dir}/", flush=True)
    print(f"  - {video_name}_cluster_mask.gif       (clean overlay: no IDs, no black blocks)")
    print(f"  - {video_name}_cluster_mask_debug.gif (overlay + filter markers + cluster IDs)")
    print(f"  - {video_name}_cluster_plain.png       (plain cluster overlay, frame 0)")
    print(f"  - {video_name}_sampling_comparison.png (Original|Uniform|Semantic|Spectral)")
    print(f"  - {video_name}_peak_frames/            (per-peak-frame cluster + points)")
    print(f"  - cluster_debug_stills/                (spectral/semantic, raw/filtered, frame0/sampling-frame)")


if __name__ == "__main__":
    main()
