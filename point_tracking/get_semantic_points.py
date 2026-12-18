"""
This file contains the functions to get the semantic points from the clustering.
"""

import os
import warnings

import imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F_nn
from clustering import (
    cluster_coordinates,
    cluster_coordinates_per_component,
    compute_depth_patches,
    compute_solo_flips,
    find_last_depth_layer,
    get_temporal_bipartite_clusters,
    get_temporal_global_spectral_clusters,
    get_temporal_spectral_clusters,
)
from PIL import Image, ImageDraw
from utils import (
    colors,
    create_overlay_mask,
    find_connected_components,
    get_cluster_peak_frames,
)


def make_frame_cluster_vis(video_frames, frame_id, feat_cluster_labels, debug_vis_root):
    """Make a visualisation of the cluster points for a given frame.

    Args:
        video_frames (torch.Tensor): Video frames
        frame_id (int): Frame id
        feat_cluster_labels (torch.Tensor): Feature cluster labels
        debug_vis_root (str): Debug visualisation path
    """
    original_frame = Image.fromarray(video_frames[0, frame_id])

    overlay_dino_global_torch = create_overlay_mask(
        original_frame, feat_cluster_labels[frame_id]
    )

    # Create a figure with one row and two columns
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

    # Left subplot - Original frame
    ax1.imshow(video_frames[0, frame_id])
    ax1.set_title(f"Frame {frame_id}", fontsize=14)
    ax1.axis("off")

    # Right subplot - DINO Cluster with points
    ax2.imshow(overlay_dino_global_torch)
    ax2.set_title("DINO Global Cluster", fontsize=14)
    ax2.axis("off")

    # Adjust layout and save
    plt.tight_layout()
    os.makedirs(debug_vis_root, exist_ok=True)
    plt.savefig(
        os.path.join(debug_vis_root, f"debug_cluster_pts_{frame_id}.png"),
        bbox_inches="tight",
        dpi=150,
    )
    plt.close()


def save_cluster_debug_gif(
    video_frames,
    feat_cluster_labels,
    gif_path,
    noisy_patch_mask=None,
    flicker_discard=None,
    island_removed_masks=None,
    compact_discard=None,
    plain=False,
):
    """Save a per-frame cluster overlay GIF with cluster IDs labelled on each patch.

    Rendering priority (highest to lowest):
      - Noisy patch (solo flips)           : black bg, white "f"
      - Single-patch island removed        : black bg, white "i"
      - Flickering cluster discarded       : black bg, white "c"
      - Scattered cluster (compactness)    : black bg, white "s"
      - Normal cluster                     : cluster colour, white cluster ID

    If plain=True: skip all markers/text, save only frame 0 as a PNG.

    Args:
        video_frames: (1, T, H, W, C) uint8 numpy array
        feat_cluster_labels: (T, P, Q) int numpy array
        gif_path: output path for the GIF (or PNG when plain=True)
        noisy_patch_mask: optional (P, Q) bool array — solo-flip noisy patches
        flicker_discard: optional set of cluster IDs removed by flicker filter
        island_removed_masks: optional list of T (P, Q) bool arrays — one per frame,
                              True where a single-patch island was removed
        plain: if True, render frame 0 only with plain cluster colours, no markers/text
    """
    T, P, Q = feat_cluster_labels.shape[:3]
    H, W = video_frames[0].shape[1], video_frames[0].shape[2]
    ph, pw = H // P, W // Q
    flicker_discard = flicker_discard or set()
    compact_discard = compact_discard or set()

    if plain:
        frame_rgb = video_frames[0, 0].copy()
        overlay = Image.fromarray(frame_rgb)
        lbl = feat_cluster_labels[0]
        for pi in range(P):
            for qi in range(Q):
                x0, y0 = qi * pw, pi * ph
                x1, y1 = x0 + pw, y0 + ph
                cid = int(lbl[pi, qi])
                colour = colors[cid % len(colors)]
                patch = Image.new("RGB", (pw, ph), colour)
                overlay.paste(
                    Image.blend(Image.fromarray(frame_rgb[y0:y1, x0:x1]), patch, 0.4),
                    (x0, y0),
                )
        out_path = os.path.splitext(gif_path)[0] + ".png"
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        overlay.save(out_path)
        return

    gif_frames = []
    for t in range(T):
        frame_rgb = video_frames[0, t].copy()
        overlay = Image.fromarray(frame_rgb)
        lbl = feat_cluster_labels[t]  # (P, Q)
        island_mask_t = (
            island_removed_masks[t] if island_removed_masks is not None else None
        )

        for pi in range(P):
            for qi in range(Q):
                x0, y0 = qi * pw, pi * ph
                x1, y1 = x0 + pw, y0 + ph
                cid = int(lbl[pi, qi])

                if noisy_patch_mask is not None and noisy_patch_mask[pi, qi]:
                    marker = "f"
                elif island_mask_t is not None and island_mask_t[pi, qi]:
                    marker = "i"
                elif cid in flicker_discard:
                    marker = "c"
                elif cid in compact_discard:
                    marker = "s"
                else:
                    marker = None

                if marker is not None:
                    patch = Image.new("RGB", (pw, ph), (0, 0, 0))
                    overlay.paste(
                        Image.blend(
                            Image.fromarray(frame_rgb[y0:y1, x0:x1]), patch, 0.7
                        ),
                        (x0, y0),
                    )
                    draw = ImageDraw.Draw(overlay)
                    draw.text(
                        (x0 + pw // 2 - 4, y0 + ph // 2 - 4),
                        marker,
                        fill=(255, 255, 255),
                    )
                else:
                    colour = colors[cid % len(colors)]
                    patch = Image.new("RGB", (pw, ph), colour)
                    overlay.paste(
                        Image.blend(
                            Image.fromarray(frame_rgb[y0:y1, x0:x1]), patch, 0.4
                        ),
                        (x0, y0),
                    )
                    draw = ImageDraw.Draw(overlay)
                    draw.text(
                        (x0 + pw // 2 - 4, y0 + ph // 2 - 4),
                        str(cid),
                        fill=(255, 255, 255),
                    )
        gif_frames.append(np.array(overlay))

    os.makedirs(os.path.dirname(gif_path), exist_ok=True)
    imageio.mimsave(gif_path, gif_frames, fps=8)


def save_peak_frame_images(
    video_frames,
    feat_cluster_labels,
    peak_frames,
    points_list,
    point_labels_list,
    save_dir,
    noisy_patch_mask=None,
    flicker_discard=None,
    island_removed_masks=None,
    compact_discard=None,
):
    """Save a PNG per peak frame:
      Left  : cluster overlay with c/f/i/s markers
      Right : filtered patches (black) + sampled points

    Legend: c=flicker  f=solo-flip  i=island  s=scattered(compactness)

    Args:
        video_frames: (1, T, H, W, C) uint8 numpy
        feat_cluster_labels: (T, P, Q) int numpy
        peak_frames: {frame_id: [cluster_ids]}
        points_list: list[T] of (N,2) [x,y] arrays
        point_labels_list: list[T] of cluster-ID arrays
        save_dir: directory to write PNGs into
        noisy_patch_mask: (P,Q) bool — solo-flip patches
        flicker_discard: set of discarded cluster IDs
        island_removed_masks: list[T] of (P,Q) bool arrays — per-frame island removals
        compact_discard: set of cluster IDs dropped by compactness filter
    """
    import matplotlib.pyplot as plt

    flicker_discard = flicker_discard or set()
    compact_discard = compact_discard or set()
    T, P, Q = feat_cluster_labels.shape[:3]
    H, W = video_frames[0].shape[1], video_frames[0].shape[2]
    ph, pw = H // P, W // Q
    os.makedirs(save_dir, exist_ok=True)

    def _get_marker(pi, qi, cid, island_mask_t):
        if noisy_patch_mask is not None and noisy_patch_mask[pi, qi]:
            return "f"
        if island_mask_t is not None and island_mask_t[pi, qi]:
            return "i"
        if cid in flicker_discard:
            return "c"
        if cid in compact_discard:
            return "s"
        return None

    def _draw_filtered_patches(base_rgb, lbl, island_mask_t):
        """Return a PIL image of base_rgb with filtered patches marked (c/f/i/s)."""
        img = Image.fromarray(base_rgb.copy())
        for pi in range(P):
            for qi in range(Q):
                x0, y0 = qi * pw, pi * ph
                x1, y1 = x0 + pw, y0 + ph
                cid = int(lbl[pi, qi])
                marker = _get_marker(pi, qi, cid, island_mask_t)
                if marker is None:
                    colour = colors[cid % len(colors)]
                    patch = Image.new("RGB", (pw, ph), colour)
                    img.paste(
                        Image.blend(
                            Image.fromarray(base_rgb[y0:y1, x0:x1]), patch, 0.4
                        ),
                        (x0, y0),
                    )
                    ImageDraw.Draw(img).text(
                        (x0 + pw // 2 - 4, y0 + ph // 2 - 4),
                        str(cid),
                        fill=(255, 255, 255),
                    )
                else:
                    patch = Image.new("RGB", (pw, ph), (0, 0, 0))
                    img.paste(
                        Image.blend(
                            Image.fromarray(base_rgb[y0:y1, x0:x1]), patch, 0.7
                        ),
                        (x0, y0),
                    )
                    ImageDraw.Draw(img).text(
                        (x0 + pw // 2 - 4, y0 + ph // 2 - 4),
                        marker,
                        fill=(255, 255, 255),
                    )
        return img

    for frame_id, cluster_ids in sorted(peak_frames.items()):
        frame_rgb = video_frames[0, frame_id].copy()
        lbl = feat_cluster_labels[frame_id]
        # use per-frame island mask so only islands removed in THIS frame appear as 'i'
        island_mask_t = (
            island_removed_masks[frame_id] if island_removed_masks is not None else None
        )

        left_img = _draw_filtered_patches(frame_rgb, lbl, island_mask_t)

        # right panel: filtered patches (black only) + sampled points
        right_img = Image.fromarray(frame_rgb.copy())
        for pi in range(P):
            for qi in range(Q):
                x0, y0 = qi * pw, pi * ph
                x1, y1 = x0 + pw, y0 + ph
                cid = int(lbl[pi, qi])
                marker = _get_marker(pi, qi, cid, island_mask_t)
                if marker is None:
                    continue
                patch = Image.new("RGB", (pw, ph), (0, 0, 0))
                right_img.paste(
                    Image.blend(Image.fromarray(frame_rgb[y0:y1, x0:x1]), patch, 0.7),
                    (x0, y0),
                )
                ImageDraw.Draw(right_img).text(
                    (x0 + pw // 2 - 4, y0 + ph // 2 - 4), marker, fill=(255, 255, 255)
                )

        # draw sampled points
        pts = points_list[frame_id]
        lbls = point_labels_list[frame_id]
        if len(pts) > 0:
            draw_pts = ImageDraw.Draw(right_img)
            for (x, y), cid in zip(pts, lbls):
                colour = colors[int(cid) % len(colors)]
                r = 3
                draw_pts.ellipse(
                    [x - r, y - r, x + r, y + r], fill=colour, outline=(255, 255, 255)
                )

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        axes[0].imshow(left_img)
        axes[0].set_title(
            f"Frame {frame_id} — clusters  (peak for: {sorted(cluster_ids)})",
            fontsize=11,
        )
        axes[0].axis("off")
        axes[1].imshow(right_img)
        axes[1].set_title(
            f"Frame {frame_id} — sampled points  [c=flicker  f=solo-flip  i=island  s=scattered]",
            fontsize=11,
        )
        axes[1].axis("off")
        plt.tight_layout()
        plt.savefig(
            os.path.join(save_dir, f"frame_{frame_id:03d}.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()


def get_points_in_cluster(
    args, labels, image_size, clusters_to_consider=None, n_points_per_cluster=None
):
    """Per cluster sample points such that the points are uniformly spread
    across the cluster.

    Args:
        args (argparse.Namespace): Arguments
        labels (np 2d array or torch tensor): Cluster labels spread across frame
        image_size (tuple): Size of the original image
        clusters_to_consider (list): cluster ids to consider

    Returns:
        points (np.ndarray): Points in the cluster.
        point_labels (np.ndarray): Point labels.
        component_labels (np.ndarray): Component labels.
    """
    img_height, img_width = image_size

    # Convert labels to tensor if it's numpy array
    if isinstance(labels, np.ndarray):
        labels = torch.from_numpy(labels)

    points_list = []
    labels_list = []
    component_labels_list = []
    for label in clusters_to_consider:
        mask = labels == label

        mask = torch.nn.functional.interpolate(
            mask[None, None, :, :].float(),  # Add batch and channel dims
            size=(img_height, img_width),
            mode="nearest",
        )[
            0, 0
        ]  # Remove batch and channel dims

        y_indices, x_indices = torch.where(mask)
        if len(y_indices) == 0:
            continue
        if args.use_connected_components:
            components = find_connected_components(mask.cpu().numpy(), connectivity=4)
            if not components:
                warnings.warn(f"No connected components found for label {label}")
                continue
            cluster_points, component_labels = cluster_coordinates_per_component(
                components,
                args.num_points_per_entity,
                cluster_coordinates_fn=cluster_coordinates,
            )

            component_labels_list.extend(component_labels.tolist())

        else:
            n_pts = (
                n_points_per_cluster[label]
                if n_points_per_cluster is not None
                else args.num_points_per_entity
            )
            stacked_indices = torch.stack([y_indices, x_indices], dim=1).cpu().numpy()
            cluster_points = cluster_coordinates(stacked_indices, n_pts)

        scaled_x = cluster_points[:, 1:2]
        scaled_y = cluster_points[:, 0:1]

        # Optional: Clamp values to ensure they stay within image boundaries
        scaled_x = np.clip(scaled_x, 0, img_width - 1)
        scaled_y = np.clip(scaled_y, 0, img_height - 1)

        points_list.extend(np.concatenate([scaled_x, scaled_y], axis=1).tolist())
        labels_list.extend([label] * len(scaled_x))

    # Convert to numpy arrays
    points = np.array(points_list)  # Shape: (N, 2)
    point_labels = np.array(labels_list)  # Shape: (N,)
    component_labels = np.array(component_labels_list)

    return points, point_labels, component_labels


def get_points_from_clustering(
    args,
    video_frames,
    feat_extractor,
    debug_vis_root,
    depth_model=None,
    cluster_debug_path=None,
    peak_frames_path=None,
    plain_cluster_viz=False,
    dino_features=None,
    return_cluster_info=False,
):
    """Get points from clustering.

    Point budget logic (when --total_point_budget is set):
      - bad clusters  (flicker / solo-flip / island / too-small): 0 points
      - scatter clusters (failed compactness): base points each
      - good clusters (passed all filters): base + extra points each
      where extra = (budget - base*(n_good+n_scatter)) // n_good

    Args:
        dino_features: optional precomputed (T, P, Q, D) tokens to skip re-extraction
        return_cluster_info: if True, also return a dict with cluster maps / filters

    Returns:
        points_list, point_labels_list, component_labels_list
        or (points_list, point_labels_list, component_labels_list, cluster_info)
    """
    _, n_frames, h, w, _ = video_frames.shape
    if dino_features is None:
        dino_features = feat_extractor(video_frames, model_type="dino")
    # Keep (T, P, Q, D). Bare .squeeze() wrongly drops T when T==1.
    if dino_features.ndim == 5:
        dino_features = dino_features[0]
    elif dino_features.ndim != 4:
        raise ValueError(
            f"Expected DINO features (B,T,P,Q,D) or (T,P,Q,D), got {tuple(dino_features.shape)}"
        )

    if args.clustering_method == "bipartite":
        feat_cluster_labels = get_temporal_bipartite_clusters(
            dino_features, merge_ratio=args.merge_ratio, num_iters=args.num_iters
        )
    elif args.clustering_method == "kmeans":
        feat_cluster_labels, _ = feat_extractor.cluster_features(
            dino_features,
            method="kmeans",
            n_clusters=args.n_clusters,
            global_clustering=True,
            use_torch=True,
        )
    elif args.clustering_method == "spectral":
        feat_cluster_labels = get_temporal_spectral_clusters(
            dino_features,
            K=args.spectral_K,
            alpha=args.spectral_alpha,
            K_knn=args.spectral_K_knn,
            use_eigengap=getattr(args, "use_eigengap", False),
            K_max=getattr(args, "spectral_K_max", 20),
        )
    elif args.clustering_method == "global_spectral":
        feat_cluster_labels = get_temporal_global_spectral_clusters(
            dino_features,
            K=args.spectral_K,
            alpha=args.spectral_alpha,
            K_knn=args.spectral_K_knn,
        )
    else:
        raise ValueError(f"Clustering method not implemented {args.clustering_method}")

    T_fr, P_fr, Q_fr = feat_cluster_labels.shape

    # flicker discard
    max_flicker = getattr(args, "max_flicker_transitions", 0)
    flicker_discard = set()
    if max_flicker > 0:
        for cid in np.unique(feat_cluster_labels):
            presence = np.array(
                [(feat_cluster_labels[t] == cid).any() for t in range(T_fr)],
                dtype=np.int8,
            )
            transitions = int(np.abs(np.diff(presence)).sum())
            if transitions > max_flicker:
                flicker_discard.add(int(cid))
        print(
            f"[FLICKER] {len(flicker_discard)} clusters discarded "
            f"(>{max_flicker} transitions): {sorted(flicker_discard)}"
        )

    # solo flips
    max_solo = getattr(args, "max_solo_flips", 0)
    noisy_patch_mask = None
    if max_solo > 0:
        solo_flips = compute_solo_flips(feat_cluster_labels)
        noisy_patch_mask = solo_flips > max_solo  # (P, Q) bool
        n_noisy = int(noisy_patch_mask.sum())
        n_total = P_fr * Q_fr
        print(
            f"[SOLO FLIPS] {n_noisy}/{n_total} patches masked (>{max_solo} solo flips)"
        )
        print(
            f"[SOLO FLIPS] solo flip range: min={solo_flips.min()} "
            f"max={solo_flips.max()} mean={solo_flips.mean():.2f}"
        )

    filter_islands = getattr(args, "filter_single_patch_islands", False)
    peak_frames = get_cluster_peak_frames(feat_cluster_labels)
    compact_discard = set()
    island_removed_masks = [np.zeros((P_fr, Q_fr), dtype=bool) for _ in range(T_fr)]

    # ── Phase 1: filter-only pass ────────────────────────────────────────────
    # per_frame[frame_id] = {good, scatter, lbl_frame, depth_n_pts}
    per_frame = {}

    for frame_id in range(n_frames):
        if frame_id not in peak_frames:
            continue
        clusters_to_consider = list(peak_frames[frame_id])

        if flicker_discard:
            clusters_to_consider = [
                c for c in clusters_to_consider if c not in flicker_discard
            ]

        min_size = getattr(args, "min_cluster_size", 0)
        if min_size > 0:
            clusters_to_consider = [
                c
                for c in clusters_to_consider
                if (feat_cluster_labels[frame_id] == c).sum() >= min_size
            ]

        if not clusters_to_consider:
            continue

        # depth-guided per-cluster point overrides (ignored when total_point_budget is set)
        depth_n_pts = None
        if depth_model is not None:
            frame_np = video_frames[0, [frame_id]]
            depth_maps, _ = depth_model.generate_depth_map(
                frame_np, disparity_to_depth=True
            )
            depth_patches_flat = compute_depth_patches(
                np.array(depth_maps[0]), P_fr, Q_fr
            )
            depth_patches_grid = depth_patches_flat.reshape(P_fr, Q_fr)
            last_layer = find_last_depth_layer(depth_patches_flat)
            if last_layer is not None:
                lo, hi = last_layer
                depth_n_pts = {
                    cid: args.num_points_per_entity for cid in clusters_to_consider
                }
                for cid in clusters_to_consider:
                    cluster_depth = depth_patches_grid[
                        feat_cluster_labels[frame_id] == cid
                    ]
                    if len(cluster_depth) == 0:
                        continue
                    frac_in_last = float(
                        ((cluster_depth >= lo) & (cluster_depth <= hi)).mean()
                    )
                    if frac_in_last >= 0.80:
                        depth_n_pts[cid] = 4

        lbl_frame = feat_cluster_labels[frame_id].copy()
        if noisy_patch_mask is not None:
            lbl_frame[noisy_patch_mask] = -1

        _ISLAND_DIST_THRESH = 3
        if filter_islands:
            for cid in clusters_to_consider:
                cluster_mask = lbl_frame == cid
                components = find_connected_components(cluster_mask, connectivity=4)
                if not components:
                    continue

                n_islands = len(components)
                n_single = sum(1 for c in components if len(c) == 1)
                largest = max(components, key=len)

                print(
                    f"[ISLANDS] frame={frame_id} cid={cid}  "
                    f"islands={n_islands}  single={n_single}  largest={len(largest)}"
                )

                if len(largest) < 2:
                    ys, xs = np.where(cluster_mask)
                    for pi, qi in zip(ys, xs):
                        lbl_frame[pi, qi] = -1
                        island_removed_masks[frame_id][pi, qi] = True
                    print(
                        f"[ISLANDS]   → dropped entire cluster (largest comp has {len(largest)} patch)"
                    )
                    continue

                n_removed = 0
                for comp in components:
                    if len(comp) != 1:
                        continue
                    pi, qi = comp[0]
                    dists = np.sqrt(
                        ((largest[:, 0] - pi) ** 2 + (largest[:, 1] - qi) ** 2)
                    )
                    if dists.min() > _ISLAND_DIST_THRESH:
                        lbl_frame[pi, qi] = -1
                        island_removed_masks[frame_id][pi, qi] = True
                        n_removed += 1
                if n_removed:
                    print(
                        f"[ISLANDS]   → removed {n_removed} distant single-patch islands"
                    )

        scatter_this_frame = []
        min_compactness = getattr(args, "min_compactness", 0.0)
        if min_compactness > 0:
            compact = []
            for cid in clusters_to_consider:
                ys, xs = np.where(lbl_frame == cid)
                if len(ys) == 0:
                    continue
                bb_area = int((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
                compactness = len(ys) / bb_area
                if compactness >= min_compactness:
                    compact.append(cid)
                else:
                    compact_discard.add(cid)
                    scatter_this_frame.append(cid)
                    print(
                        f"[COMPACT] frame={frame_id} cid={cid} "
                        f"patches={len(ys)} bb={bb_area} "
                        f"compactness={compactness:.2f} < {min_compactness} → dropped"
                    )
            clusters_to_consider = compact

        per_frame[frame_id] = {
            "good": clusters_to_consider,
            "scatter": scatter_this_frame,
            "lbl_frame": lbl_frame,
            "depth_n_pts": depth_n_pts,
        }

    # ── Phase 2: budget computation ───────────────────────────────────────────
    total_budget = getattr(args, "total_point_budget", None)
    base = args.num_points_per_entity
    n_pts_map = None  # None → use base (or depth overrides) for good clusters only

    if total_budget is not None:
        n_good = sum(len(v["good"]) for v in per_frame.values())
        n_scatter = sum(len(v["scatter"]) for v in per_frame.values())
        base_used = base * (n_good + n_scatter)

        if base_used > total_budget:
            scale = total_budget / max(base_used, 1)
            pts_good = max(1, int(base * scale))
            pts_scatter = pts_good
            print(
                f"[BUDGET] Overflow: {base_used}>{total_budget}, "
                f"scale={scale:.2f} → {pts_good} pts/cluster"
            )
        else:
            remaining = total_budget - base_used
            extra = remaining // n_good if n_good > 0 else 0
            pts_good = base + extra
            pts_scatter = base
            print(
                f"[BUDGET] {n_good} good + {n_scatter} scatter → "
                f"good={pts_good} pts  scatter={pts_scatter} pts  "
                f"total≈{pts_good * n_good + pts_scatter * n_scatter}"
            )

        n_pts_map = {}
        for v in per_frame.values():
            for cid in v["good"]:
                n_pts_map[cid] = pts_good
            for cid in v["scatter"]:
                n_pts_map[cid] = pts_scatter

    # ── Phase 3: sampling pass ────────────────────────────────────────────────
    points_list = []
    point_labels_list = []
    component_labels_list = []
    clusters_considered = set()

    for frame_id in range(n_frames):
        if frame_id not in per_frame:
            points_list.append([])
            point_labels_list.append([])
            if args.use_connected_components:
                component_labels_list.append([])
            continue

        v = per_frame[frame_id]
        # with budget: sample good + scatter; without: sample good only (old behaviour)
        all_clusters = (
            v["good"] + v["scatter"] if total_budget is not None else v["good"]
        )
        pts_override = n_pts_map if total_budget is not None else v["depth_n_pts"]

        if not all_clusters:
            points_list.append([])
            point_labels_list.append([])
            if args.use_connected_components:
                component_labels_list.append([])
            continue

        feat_cluster_labels_frame = torch.tensor(v["lbl_frame"])
        points, cluster_labels, component_labels = get_points_in_cluster(
            args,
            feat_cluster_labels_frame.to(dino_features.device),
            image_size=(h, w),
            clusters_to_consider=all_clusters,
            n_points_per_cluster=pts_override,
        )
        clusters_considered.update(set(cluster_labels))
        points_list.append(points)
        point_labels_list.append(cluster_labels)
        if args.use_connected_components:
            component_labels_list.append(component_labels)

        if args.debug_mode:
            make_frame_cluster_vis(
                video_frames, frame_id, feat_cluster_labels, debug_vis_root
            )

    print(
        f"[CLUSTERS] {len(clusters_considered)} clusters used after filtering "
        f"(raw: {len(np.unique(feat_cluster_labels))}): {sorted(clusters_considered)}"
    )

    global_island_mask = None
    if filter_islands:
        global_island_mask = np.any(np.stack(island_removed_masks, axis=0), axis=0)

    if cluster_debug_path is not None:
        save_cluster_debug_gif(
            video_frames,
            feat_cluster_labels,
            cluster_debug_path,
            noisy_patch_mask=noisy_patch_mask,
            flicker_discard=flicker_discard,
            island_removed_masks=(
                [global_island_mask] * T_fr if global_island_mask is not None else None
            ),
            compact_discard=compact_discard,
            plain=plain_cluster_viz,
        )

    if peak_frames_path is not None:
        save_peak_frame_images(
            video_frames,
            feat_cluster_labels,
            peak_frames,
            points_list,
            point_labels_list,
            peak_frames_path,
            noisy_patch_mask=noisy_patch_mask,
            flicker_discard=flicker_discard,
            island_removed_masks=island_removed_masks,
            compact_discard=compact_discard,
        )

    if return_cluster_info:
        cluster_info = {
            "feat_cluster_labels": feat_cluster_labels,
            "flicker_discard": flicker_discard,
            "noisy_patch_mask": noisy_patch_mask,
            "compact_discard": compact_discard,
            "island_removed_masks": island_removed_masks,
            "per_frame": per_frame,
        }
        return points_list, point_labels_list, component_labels_list, cluster_info

    return points_list, point_labels_list, component_labels_list
