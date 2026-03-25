import os
import torch
import torch.nn.functional as F
from pathlib import Path
from vda_repo.video_depth_anything.video_depth import VideoDepthAnything
from collections import defaultdict
from einops import rearrange, repeat

class DepthWrapper:
    """
    Wrapper for Video-Depth-Anything model.
    Handles initialization, configuration, and depth map generation for video frames.
    """
    _model_configs = {
        "vits": {
            "encoder": "vits",
            "features": 64,
            "out_channels": [48, 96, 192, 384],
        },
        "vitb": {
            "encoder": "vitb",
            "features": 128,
            "out_channels": [96, 192, 384, 768],
        },
        "vitl": {
            "encoder": "vitl",
            "features": 256,
            "out_channels": [256, 512, 1024, 1024],
        },
    }

    def __init__(self, config_dict):
        self.encoder = config_dict.get("encoder", "vitl")
        self.input_size = config_dict.get("input_size", 518)
        self.max_res = config_dict.get("max_res", 1280)
        self.fp32 = config_dict.get("fp32", False)
        self.is_metrics = config_dict.get("is_metrics", False)
        self.focal_length_x = config_dict.get("focal_length_x", 470.4)
        self.focal_length_y = config_dict.get("focal_length_y", 470.4)
        self.device = config_dict.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = config_dict.get("checkpoint_path", None)
        self.feat_extract_mode = config_dict.get("feat_extract_mode", "nearest")
        self._initialize_model()

    def _initialize_model(self):
        """Initialize the VideoDepthAnything model."""
        checkpoint_name = (
            "metric_video_depth_anything"
            if self.is_metrics
            else "video_depth_anything"
        )

        self.video_depth_anything = VideoDepthAnything(
            **self._model_configs[self.encoder], metric=self.is_metrics
        )

        checkpoint_path = (
            self.checkpoint_path
            if self.checkpoint_path
            else f"{Path(__file__).parent.parent}/vda_repo/checkpoints/{checkpoint_name}_{self.encoder}.pth"
        )

        if not Path(checkpoint_path).exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        state_dict = torch.load(checkpoint_path, map_location="cpu")
        self.video_depth_anything.load_state_dict(state_dict, strict=True)

    def generate_depth_map(self, frames, target_fps=-1):
        """ Generate depth maps for video frames.
        Args:
            frames (list or np.ndarray) [T, H, W, 3]
            target_fps (int): Target FPS. -1 means original FPS 
        Returns:
            depths (torch.Tensor): Depth maps of shape [T, H, W]
            actual_fps (int): The actual target FPS used for inference
        """
        with torch.no_grad():
            depths, actual_fps = self.video_depth_anything.infer_video_depth(
                frames,
                target_fps,
                input_size=self.input_size,
                device=self.device,
                fp32=self.fp32,
            )

        return depths, actual_fps

    def generate_depth_map_batch(self, x):
        """ Get VideoDepthAnything depth maps for a batch of frame sequences.
        Args:
            x (torch.Tensor): Input features of shape [BS, T, C, H, W]
        Returns:
            torch.Tensor: VDA depth maps of shape [BS, T, H, W]
            torch.Tensor: Actual FPS values used for each sequence, shape [BS]
        """
        batch_size, num_frames, channel, height, width = x.shape
        depths_list = []
        fps_list = []

        for frames in x: # frames [T, C, H, W]
            frames = frames.permute(0, 2, 3, 1).cpu().numpy() # [T, H, W, C]
            depths, actual_fps = self.generate_depth_map(frames)
            depths_list.append(torch.as_tensor(depths, device=self.device)) # [T, H, W]
            fps_list.append(actual_fps)

        depth_maps = torch.stack(depths_list, dim=0) # [BS, T, H, W]
        fps_tensor = torch.tensor(fps_list, device=self.device) # [BS]
        return depth_maps, fps_tensor

    def sample_depth_at_tracks(self, depth_maps, pred_tracks, pred_visibility, feat_extract_mode = None, dino_patch_size = 16):
        """ Sample depth values at tracked point coordinates + surrounding grid of [patch_size x patch_size]. 
        Args:
            depth_maps (torch.Tensor or np.ndarray): Depth maps of shape (T, H, W)
            pred_tracks (np.ndarray): Tracked point coordinates of shape (T, N, 2) normalized to [-1, 1] range
            pred_visibility (np.ndarray): Visibility mask of shape (T, N)
        Returns:
            depth_tokens (torch.Tensor): Sampled depth values of shape (T, N, 1)
        """ 
        self.feat_extract_mode = feat_extract_mode if feat_extract_mode else self.feat_extract_mode
        P = dino_patch_size if dino_patch_size else self.dino_patch_size # P
        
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
            mode=self.feat_extract_mode,
            padding_mode='zeros'
        ) # [T*N, 1, N, P*P]
        
        sampled_depth = sampled_depth.squeeze(1) # [T*N, N, P*P]
        sampled_depth = rearrange(sampled_depth, '(b t) n pp -> b t n pp', b=bs, t=num_frames) # [BS, T, N, P*P]
        return sampled_depth # [B,T,N,P*P]

    def get_config(self):
        """Return current configuration as dictionary."""
        return {
            "encoder": self.encoder,
            "input_size": self.input_size,
            "max_res": self.max_res,
            "fp32": self.fp32,
            "is_metrics": self.is_metrics,
            "focal_length_x": self.focal_length_x,
            "focal_length_y": self.focal_length_y,
            "device": self.device,
        }
