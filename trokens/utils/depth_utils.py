#!/usr/bin/env python3
"""
Depth sampling utilities for offline depth feature extraction.

These functions handle sampling depth values at tracked point coordinates
without requiring model initialization.
"""
import torch
import torch.nn.functional as F
import numpy as np


def sample_depth_at_tracks(
    depth_maps, pred_tracks, pred_visibility, device="cpu"
):
    """
    Sample depth values at tracked point coordinates.

    This is a standalone utility function that performs depth sampling without
    requiring DepthWrapper initialization. Useful for offline depth feature extraction
    during dataset loading.

    Args:
        depth_maps (torch.Tensor or np.ndarray): Depth maps of shape (T, H, W)
        pred_tracks (np.ndarray or torch.Tensor): Tracked point coordinates of shape (T, N, 2)
            normalized to [-1, 1] range
        pred_visibility (np.ndarray or torch.Tensor): Visibility mask of shape (T, N)
        device (str): Device to run sampling on ('cpu' or 'cuda', default: 'cpu')

    Returns:
        torch.Tensor: Sampled depth values of shape (T, N, 1)
    """
    # Convert to torch tensors if needed
    if not isinstance(depth_maps, torch.Tensor):
        depth_maps = torch.from_numpy(depth_maps).float()
    else:
        depth_maps = depth_maps.float()
    depth_maps = depth_maps.to(device)

    if not isinstance(pred_tracks, torch.Tensor):
        pred_tracks = torch.from_numpy(pred_tracks).float()
    else:
        pred_tracks = pred_tracks.float()
    pred_tracks = pred_tracks.to(device)

    if not isinstance(pred_visibility, torch.Tensor):
        pred_visibility = torch.from_numpy(pred_visibility).float()
    else:
        pred_visibility = pred_visibility.float()
    pred_visibility = pred_visibility.to(device)

    T, H, W = depth_maps.shape
    T_tracks, N, _ = pred_tracks.shape
    assert T == T_tracks, f"Time dimension mismatch: {T} vs {T_tracks}"

    # Process each time step separately
    depth_tokens = []
    for t in range(T):
        depth_t = depth_maps[t]  # (H, W)
        tracks_t = pred_tracks[t]  # (N, 2)
        vis_t = pred_visibility[t]  # (N,)

        # Reshape for grid_sample: (1, 1, N, 2)
        tracks_t_grid = tracks_t.unsqueeze(0).unsqueeze(0)  # (1, 1, N, 2)
        depth_t_grid = depth_t.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

        # Sample depth at track locations
        sampled_t = F.grid_sample(
            depth_t_grid,
            tracks_t_grid,
            align_corners=True,
            mode="bilinear",
            padding_mode="zeros",
        )  # (1, 1, 1, N)

        # Remove all singleton dimensions
        sampled_t = sampled_t.squeeze()  # (N,)

        # Ensure visibility is on same device and correct shape
        vis_t = vis_t.to(sampled_t.device)

        # Apply visibility mask (set invisible points to 0)
        sampled_t = sampled_t * vis_t

        depth_tokens.append(sampled_t)

    # Stack across time: (T, N)
    depth_tokens = torch.stack(depth_tokens, dim=0)

    # Add feature dimension: (T, N, 1)
    depth_tokens = depth_tokens.unsqueeze(-1)

    return depth_tokens
