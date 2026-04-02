import torch
import torch.nn.functional as F
import torch.nn as nn
from einops import rearrange

def sample_depth_at_tracks_patch_version(depth_maps, pred_tracks, feat_extract_mode = None, dino_patch_size = 16, device='cuda'):
    """ Sample depth values at tracked point coordinates + surrounding grid of [patch_size x patch_size]. 
    Args:
        depth_maps (torch.Tensor or np.ndarray): Depth maps of shape (T, H, W)
        pred_tracks (np.ndarray): Tracked point coordinates of shape (T, N, 2) normalized to [-1, 1] range
    Returns:
        depth_tokens (torch.Tensor): Sampled depth values of shape (T, N, 1)
    """ 
    depth_maps = torch.as_tensor(depth_maps, dtype=torch.float32, device=device)
    pred_tracks = torch.as_tensor(pred_tracks, dtype=torch.float32, device=device)
    
    P = dino_patch_size # P
    
    bs,num_frames, H, W = depth_maps.shape #[BS, T, H, W]
    _,  T_tracks,  N, _ = pred_tracks.shape
    assert num_frames == T_tracks, f"Time dimension mismatch: {num_frames} vs {T_tracks}"
    
    px_offsets = torch.linspace(
        -(P - 1) / 2, (P - 1) / 2, P,
        P, device=depth_maps.device, dtype=depth_maps.dtype
    )
    ox = px_offsets * (2.0 / (W - 1))
    oy = px_offsets * (2.0 / (H - 1))
    grid_y, grid_x = torch.meshgrid(oy, ox, indexing='ij')           # (P, P)
    patch_offsets  = torch.stack([grid_x, grid_y], dim=-1)           # (P, P, 2)
    patch_offsets  = patch_offsets.reshape(1, 1, 1, P * P, 2)        # (1,1,1,P*P,2)
    
    centres = pred_tracks.unsqueeze(-2)                              # (B,T,N,1,2)
    grid    = centres + patch_offsets                                # (B,T,N,P*P,2)
    
    # Could be changed? we can comment on this, but now layout depth features to resemble DINO patch like features
    depth_maps = rearrange(depth_maps, 'b t h w -> (b t) 1 h w') # [T*N, 1, H, W]
    pred_tracks = pred_tracks.view(bs * num_frames, -1, 1, 2) #(T*N, N, 1, 2)
    grid_pt = rearrange(grid, 'b t n pp c -> (b t) n pp c') #(T*N, N, P*P, 2)
    
    # Sample depth at tracked locations using grid
    sampled_depth = F.grid_sample(
        depth_maps, # [T*N, 1, H, W]
        grid_pt,  #(T*N, N, P*P, 2)
        align_corners=True,
        mode=feat_extract_mode,
        padding_mode='zeros'
    ) # [T*N, 1, N, P*P]
    
    sampled_depth = sampled_depth.squeeze(1) # [T*N, N, P*P]
    sampled_depth = rearrange(sampled_depth, '(b t) n pp -> b t n pp', b=bs, t=num_frames) # [BS, T, N, P*P]
    return sampled_depth # [B,T,N,P*P]

def sample_depth_at_tracks(depth_maps, pred_tracks, pred_visibility, device='cuda'):
    depth_maps = torch.as_tensor(depth_maps, dtype=torch.float32, device=device)
    pred_tracks = torch.as_tensor(pred_tracks, dtype=torch.float32, device=device)
    pred_visibility = torch.as_tensor(pred_visibility, dtype=torch.float32, device=device)

    T, H, W = depth_maps.shape
    T_tracks, N, _ = pred_tracks.shape
    assert T == T_tracks, f"Time mismatch: {T} vs {T_tracks}"

    depth_maps = depth_maps.unsqueeze(1)        # (T, 1, H, W)
    grid = pred_tracks.unsqueeze(1)             # (T, 1, N, 2)

    sampled = F.grid_sample(
        depth_maps,
        grid,
        align_corners=True,
        mode="bilinear",
        padding_mode="zeros",
    )  # (T, 1, 1, N)

    sampled = sampled.squeeze(1).squeeze(1)     # (T, N)

    sampled = sampled * pred_visibility
    return sampled.unsqueeze(-1)                # (T, N, 1)

def _disparity_to_depth(disparity_map, eps=1e-06, normalize_depth=True, max_range_ratio=100.0):
    """Convert disparity maps to depth with optional per-video normalization.

    Accepts either a single video `[T, H, W]` or a batch `[B, T, H, W]`.
    Quantiles and normalization are computed independently for each video.
    """
    if torch.is_tensor(disparity_map):
        disp = disparity_map.to(dtype=torch.float32)
    else:
        disp = torch.as_tensor(disparity_map, dtype=torch.float32)

    batched = disp.ndim == 4
    if batched:
        batch_size = disp.shape[0]
        flat_disp = disp.reshape(batch_size, -1)
        d_min = torch.quantile(flat_disp, 0.02, dim=1, keepdim=True)
        d_max = torch.quantile(flat_disp, 0.98, dim=1, keepdim=True)

        range_ratio = torch.clamp(d_max / (d_min + eps), max=max_range_ratio)
        d_min_adj = (d_max / range_ratio).view(batch_size, 1, 1, 1)
        d_max_adj = d_max.view(batch_size, 1, 1, 1)
    else:
        d_min = torch.quantile(disp.reshape(-1), 0.02)
        d_max = torch.quantile(disp.reshape(-1), 0.98)

        range_ratio = torch.clamp(d_max / (d_min + eps), max=max_range_ratio)
        d_min_adj = d_max / range_ratio
        d_max_adj = d_max

    disp_clamped = torch.clamp(disp, min=d_min_adj, max=d_max_adj)
    depth = 1.0 / torch.clamp(disp_clamped, min=eps)

    if normalize_depth:
        if batched:
            flat_depth = depth.reshape(batch_size, -1)
            depth_min = flat_depth.min(dim=1, keepdim=True).values.view(
                batch_size, 1, 1, 1
            )
            depth_max = flat_depth.max(dim=1, keepdim=True).values.view(
                batch_size, 1, 1, 1
            )
        else:
            depth_min = depth.min()
            depth_max = depth.max()
        depth = (depth - depth_min) / (depth_max - depth_min + eps)

    return depth

