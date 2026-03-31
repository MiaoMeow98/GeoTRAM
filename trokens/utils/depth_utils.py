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
