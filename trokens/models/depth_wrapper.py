import gc
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torchvision.transforms import Compose
from transformers import DPTForDepthEstimation
import trokens.utils.logging as logging
from vda_repo.video_depth_anything.video_depth import (
    VideoDepthAnything,
)

logger = logging.get_logger(__name__)

class DepthWrapper(nn.Module):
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
        super().__init__()
        
        self.model_name = config_dict.get("MODEL", "video_depth_anything")
        self.device = config_dict.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Initializing DepthWrapper with model: {self.model_name} on device: {self.device}")
        if self.model_name == "dpt":
            checkpoint_path = config_dict.get("CHECKPOINT_PATH", None)
            hf_model_id = config_dict.get("HF_MODEL_ID", "facebook/dpt-dinov2-base-nyu")
            hf_local_files_only = config_dict.get("HF_LOCAL_FILES_ONLY", True)
            pretrained_source = hf_model_id
            if checkpoint_path and os.path.exists(checkpoint_path):
                checkpoint_path = Path(checkpoint_path)
                # Only treat a local path as a DPT source if it looks like a HF model dir
                # or a direct weight file. This avoids confusing the VDA checkpoint folder
                # with the DPT model path during benchmarking.
                is_hf_model_dir = checkpoint_path.is_dir() and (
                    (checkpoint_path / "config.json").exists()
                    and (
                        (checkpoint_path / "model.safetensors").exists()
                        or (checkpoint_path / "pytorch_model.bin").exists()
                    )
                )
                is_weight_file = checkpoint_path.is_file()
                if is_hf_model_dir or is_weight_file:
                    pretrained_source = str(checkpoint_path)
            dpt_model = DPTForDepthEstimation.from_pretrained(
                pretrained_source,
                local_files_only=hf_local_files_only,
            )
            self.depth_neck = dpt_model.neck
            self.depth_head = dpt_model.head
            self.depth_neck.to(self.device)
            self.depth_head.to(self.device) 
            self.depth_neck.eval()
            self.depth_head.eval()
            
            # Disable gradients for depth models
            for param in self.depth_neck.parameters():
                param.requires_grad = False
            for param in self.depth_head.parameters():
                param.requires_grad = False
        else:
            self.encoder = config_dict.get("ENCODER", "vitl")
            self.input_size = config_dict.get("INPUT_SIZE", 518)
            self.max_res = config_dict.get("MAX_RES", 1280)
            self.fp32 = config_dict.get("FP32", False)
            self.is_metrics = config_dict.get("IS_METRICS", False)
            self.focal_length_x = config_dict.get("FOCAL_LENGTH_X", 470.4)
            self.focal_length_y = config_dict.get("FOCAL_LENGTH_Y", 470.4)
            self.checkpoint_path = config_dict.get("CHECKPOINT_PATH", None)
            self.feat_extract_mode = config_dict.get("FEAT_EXTRACT_MODE", "nearest")
            self.max_videos_per_forward = config_dict.get("MAX_VIDEOS_PER_FORWARD", None)
            self._initialize_model()

    def _initialize_model(self):
        """Initialize the VideoDepthAnything model."""
        checkpoint_name = (
            "metric_video_depth_anything"
            if self.is_metrics
            else "video_depth_anything"
        )

        logger.info(f"Loading VideoDepthAnything with encoder: {self.encoder}, metric: {self.is_metrics}")
        self.video_depth_anything = VideoDepthAnything(
            **self._model_configs[self.encoder], metric=self.is_metrics
        )

        checkpoint_path = (
            self.checkpoint_path
            if self.checkpoint_path and os.path.exists(self.checkpoint_path)
            else f"{Path(__file__).parent.parent.parent}/vda_repo/checkpoints/{checkpoint_name}_{self.encoder}.pth"
        )

        if not Path(checkpoint_path).exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        logger.info(f"Loading depth checkpoint: {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        self.video_depth_anything.load_state_dict(state_dict, strict=True)
        self.video_depth_anything = self.video_depth_anything.to(self.device).eval()
        
        # Disable gradients for video depth model
        for param in self.video_depth_anything.parameters():
            param.requires_grad = False
            
        logger.info(f"Depth model initialized on device: {self.device}")

    def _disparity_to_depth(self, disparity_map, eps=1e-06, normalize_depth=True, max_range_ratio=100.0):
        """Convert disparity maps to depth with optional per-video normalization.

        Accepts either a single video `[T, H, W]` or a batch `[B, T, H, W]`.
        Quantiles and normalization are computed independently for each video.
        """
        if torch.is_tensor(disparity_map):
            disp = disparity_map.to(dtype=torch.float32)
        else:
            disp = torch.as_tensor(disparity_map, dtype=torch.float32)

        def _safe_quantile(tensor, q, dim=None, keepdim=False, reduction_rate=0.4):
            while True:
                try: 
                    return torch.quantile(tensor, q, dim=dim, keepdim=keepdim)
                except: 
                    logger.warning(f"Quantile computation failed for tensor of shape {tensor.shape}. Retrying with smaller tensor.")
                    if tensor.shape[0] <= 1:
                        raise RuntimeError("Tensor too small for quantile computation.")
                    tensor = tensor[:int(tensor.shape[0] * (1 - reduction_rate))]
                    
        batched = disp.ndim == 4
        # quantile function can explode with large tensors
        # reference: https://github.com/pytorch/pytorch/issues/64947 
        # issue is the length of a tensor exceeds 2^31-1, which can happen with large video frames
        # as input is T*H*W 
        # quick patch: select a subset of frames if a video is too long
        # reduce the tensor by 40% of frames T until qunatile runs and use it as good enough proxy
        if batched:
            batch_size = disp.shape[0]
            d_min = _safe_quantile(disp.reshape(batch_size, -1), 0.02, dim=1, keepdim=True)
            d_max = _safe_quantile(disp.reshape(batch_size, -1), 0.98, dim=1, keepdim=True)

            range_ratio = torch.clamp(d_max / (d_min + eps), max=max_range_ratio)
            d_min_adj = (d_max / range_ratio).view(batch_size, 1, 1, 1)
            d_max_adj = d_max.view(batch_size, 1, 1, 1)
            
            # Delete intermediate tensors to free GPU memory
            del d_min, d_max, range_ratio
        else:
            d_min = _safe_quantile(disp.reshape(-1), 0.02)
            d_max = _safe_quantile(disp.reshape(-1), 0.98)

            range_ratio = torch.clamp(d_max / (d_min + eps), max=max_range_ratio)
            d_min_adj = d_max / range_ratio
            d_max_adj = d_max
            
            del d_min, d_max, range_ratio

        disp_clamped = torch.clamp(disp, min=d_min_adj, max=d_max_adj)
        depth = 1.0 / torch.clamp(disp_clamped, min=eps)
        
        # Delete temporary tensors
        del disp, disp_clamped, d_min_adj, d_max_adj

        if normalize_depth:
            if batched:
                flat_depth = depth.reshape(batch_size, -1)
                depth_min = flat_depth.min(dim=1, keepdim=True).values.view(
                    batch_size, 1, 1, 1
                )
                depth_max = flat_depth.max(dim=1, keepdim=True).values.view(
                    batch_size, 1, 1, 1
                )
                del flat_depth
            else:
                depth_min = depth.min()
                depth_max = depth.max()
            depth = (depth - depth_min) / (depth_max - depth_min + eps)
            del depth_min, depth_max

        # Remap [0,1] → [-1,1] to match xy track normalization range
        depth = 2.0 * depth - 1.0
        torch.cuda.empty_cache()

        return depth

    def generate_depth_map(self, frames, target_fps=-1, disparity_to_depth=False):
        """ Generate depth maps for video frames.
        Args:
            frames (list or np.ndarray) [T, H, W, C]
            target_fps (int): Target FPS. -1 means original FPS 
        Returns:
            depths (torch.Tensor): Depth maps of shape [T, H, W]
            actual_fps (int): The actual target FPS used for inference
        """
        frames_arr = np.asarray(frames)
        with torch.no_grad():
            disparity_map, actual_fps = self.video_depth_anything.infer_video_depth(
                frames,
                target_fps,
                input_size=self.input_size,
                device=self.device,
                fp32=self.fp32,
            )

        depth_map = self._disparity_to_depth(disparity_map, normalize_depth=disparity_to_depth) if disparity_to_depth else disparity_map
        return depth_map, actual_fps

    def generate_depth_map_batch(self, x, disparity_to_depth=False):
        """Get depth maps for a batch of frame sequences.
        Args:
            x (torch.Tensor | np.ndarray): Input of shape [BS, T, C, H, W]
        Returns:
            torch.Tensor: Depth maps of shape [BS, T, H, W]
            torch.Tensor: Actual FPS values used for each sequence, shape [BS]
        """
        x = torch.as_tensor(x)
        if x.ndim == 4:
            x = x.unsqueeze(0)
        if x.ndim != 5:
            raise ValueError(f"Expected [B, T, C, H, W] input, got shape {tuple(x.shape)}")

        depths_list = []
        fps_list = []

        for frames in x:
            frames = frames.permute(0, 2, 3, 1).cpu().numpy()
            depths, actual_fps = self.generate_depth_map(frames, disparity_to_depth=disparity_to_depth)
            depths_list.append(torch.as_tensor(depths, device=self.device))
            fps_list.append(actual_fps)

        depth_maps = torch.stack(depths_list, dim=0)
        fps_tensor = torch.tensor(fps_list, device=self.device)
        return depth_maps, fps_tensor

    def generate_depth_map_batch_adapted(self, x, target_fps=-1, disparity_to_depth=False):
        """Get depth maps for a batch of frame sequences.
        Args:
            x (torch.Tensor | np.ndarray): Input of shape [BS, T, C, H, W]
        Returns:
            torch.Tensor: Depth maps of shape [BS, T, H, W]
            torch.Tensor: Actual FPS values used for each sequence, shape [BS]
        """
        with torch.no_grad():
            disparity_tensor, actual_fps = self.video_depth_anything.infer_video_depth_batch(
                x,
                target_fps,
                input_size=self.input_size,
                device=self.device,
                fp32=self.fp32,
                max_videos_per_forward=self.max_videos_per_forward,
            )

        # sipartiy tensor of shape [BS, T, H, W] -> depth tensor of shape [BS, T, H, W]
        # self._disparity_to_depth can be applied to each video in the batch
        depth_tensor = self._disparity_to_depth(disparity_tensor) if disparity_to_depth else disparity_tensor
        return depth_tensor, actual_fps
    
    def get_dino_depth(self, hidden_states_for_dpt, cls_token, target_size=(224, 224)):
        expected_patch_tokens = (224 // 14) ** 2  # 256

        # Slice to patch tokens only
        hidden_states_for_dpt = [
            h[:, -expected_patch_tokens:, :] for h in hidden_states_for_dpt
        ]

        # Prepend CLS token — DPT neck expects it at position 0
        hidden_states_for_dpt = [
            torch.cat([cls_token, h], dim=1) for h in hidden_states_for_dpt
        ]

        patch_h = patch_w = 16
        
        with torch.no_grad():
            neck_out = self.depth_neck(hidden_states_for_dpt, patch_h, patch_w)
        
        batch = neck_out[0].shape[0]

        depth_maps = []
        chunk_size = 8
        for i in range(0, batch, chunk_size):
            # Slice each element in the list
            with torch.no_grad():
                chunk = [h[i:i+chunk_size] for h in neck_out]
                depth_chunk = self.depth_head(chunk)
                if isinstance(depth_chunk, list):
                    depth_chunk = depth_chunk[0]
                depth_chunk = F.interpolate(
                    depth_chunk.unsqueeze(1),
                    size=target_size,
                    mode='bilinear',
                    align_corners=False
                ).squeeze(1)
                # Move to CPU immediately to free GPU memory
                depth_maps.append(depth_chunk.cpu())
            
            # Explicit cleanup after each chunk
            del chunk
            torch.cuda.empty_cache()

        depth_maps = torch.cat(depth_maps, dim=0).to(self.device)  # [B*T, H, W]
        
        # Delete large intermediate tensors
        del hidden_states_for_dpt, neck_out
        torch.cuda.empty_cache()

        return depth_maps

    def sample_depth_at_tracks_patch_version(self, depth_maps, pred_tracks, feat_extract_mode = None, dino_patch_size = 16):
        """ 
            Sample depth values at tracked point coordinates + surrounding grid of [patch_size x patch_size]. 
        Args:
            depth_maps (torch.Tensor or np.ndarray): Depth maps of shape (T, H, W)
            pred_tracks (np.ndarray): Tracked point coordinates of shape (T, N, 2) normalized to [-1, 1] range
        Returns:
            depth_tokens (torch.Tensor): Sampled depth values of shape (T, N, 1)
        """ 
        depth_maps = torch.as_tensor(depth_maps, dtype=torch.float32, device=self.device)
        pred_tracks = torch.as_tensor(pred_tracks, dtype=torch.float32, device=self.device)
        
        self.feat_extract_mode = feat_extract_mode if feat_extract_mode else self.feat_extract_mode
        P = dino_patch_size if dino_patch_size else self.dino_patch_size # P
        
        bs,T, H, W = depth_maps.shape #[BS, T, H, W]
        _,  T_tracks,  N, _ = pred_tracks.shape
        assert T == T_tracks, f"Time dimension mismatch: {T} vs {T_tracks}"
        
        with torch.no_grad():
            px_offsets = torch.linspace(
                -(P - 1) / 2, (P - 1) / 2, P,
                device=depth_maps.device, dtype=depth_maps.dtype
            )
            ox = px_offsets * (2.0 / (W - 1))
            oy = px_offsets * (2.0 / (H - 1))
            grid_y, grid_x = torch.meshgrid(oy, ox, indexing='ij')           # (P, P)
            patch_offsets  = torch.stack([grid_x, grid_y], dim=-1)           # (P, P, 2)
            patch_offsets  = patch_offsets.reshape(1, 1, 1, P * P, 2)        # (1,1,1,P*P,2)
            
            # Delete intermediate grid tensors
            del grid_y, grid_x, ox, oy, px_offsets
            
            centres = pred_tracks.unsqueeze(-2)                              # (B,T,N,1,2)
            grid    = centres + patch_offsets                                # (B,T,N,P*P,2)
            
            del centres, patch_offsets
            
            # Could be changed? we can comment on this, but now layout depth features to resemble DINO patch like features
            depth_maps = rearrange(depth_maps, 'b t h w -> (b t) 1 h w') # [T*N, 1, H, W]
            pred_tracks_reshaped = pred_tracks.view(bs * T, -1, 1, 2) #(T*N, N, 1, 2)
            grid_pt = rearrange(grid, 'b t n pp c -> (b t) n pp c') #(T*N, N, P*P, 2)
            
            del grid
            
            # Sample depth at tracked locations using grid
            sampled_depth = F.grid_sample(
                depth_maps, # [T*N, 1, H, W]
                grid_pt,  #(T*N, N, P*P, 2)
                align_corners=True,
                mode=self.feat_extract_mode,
                padding_mode='zeros'
            ) # [T*N, 1, N, P*P]
            
            del depth_maps, grid_pt, pred_tracks_reshaped
            
            sampled_depth = sampled_depth.squeeze(1) # [T*N, N, P*P]
            sampled_depth = rearrange(sampled_depth, '(b t) n pp -> b t n pp', b=bs, t=T) # [BS, T, N, P*P]
        
        torch.cuda.empty_cache()
        return sampled_depth # [B,T,N,P*P]

    def sample_depth_at_tracks(self, depth_maps, pred_tracks, pred_visibility):
        """
            Each point on a trajectory gets a depth assigned.
        """
        depth_maps = torch.as_tensor(depth_maps, dtype=torch.float32, device=self.device)
        pred_tracks = torch.as_tensor(pred_tracks, dtype=torch.float32, device=self.device)
        pred_visibility = torch.as_tensor(pred_visibility, dtype=torch.float32, device=self.device)

        batched = depth_maps.ndim == 4

        if depth_maps.ndim == 3:
            depth_maps = depth_maps.unsqueeze(0)
        elif depth_maps.ndim != 4:
            raise ValueError(
                f"Expected depth_maps with 3 or 4 dims, got {tuple(depth_maps.shape)}"
            )

        if pred_tracks.ndim == 3:
            pred_tracks = pred_tracks.unsqueeze(0)
        elif pred_tracks.ndim != 4:
            raise ValueError(
                f"Expected pred_tracks with 3 or 4 dims, got {tuple(pred_tracks.shape)}"
            )

        if pred_visibility.ndim == 2:
            pred_visibility = pred_visibility.unsqueeze(0)
        elif pred_visibility.ndim != 3:
            raise ValueError(
                "Expected pred_visibility with 2 or 3 dims, "
                f"got {tuple(pred_visibility.shape)}"
            )

        bs, T, H, W = depth_maps.shape
        bs_tracks, T_tracks, N, _ = pred_tracks.shape
        bs_vis, T_vis, N_vis = pred_visibility.shape

        assert bs == bs_tracks == bs_vis, (
            f"Batch mismatch: depth={bs}, tracks={bs_tracks}, vis={bs_vis}"
        )
        assert T == T_tracks == T_vis, (
            f"Time mismatch: depth={T}, tracks={T_tracks}, vis={T_vis}"
        )
        assert N == N_vis, f"Point mismatch: tracks={N}, vis={N_vis}"

        depth_maps = depth_maps.reshape(bs * T, 1, H, W)
        grid = pred_tracks.reshape(bs * T, N, 1, 2)

        sampled = F.grid_sample(
            depth_maps,
            grid,
            align_corners=True,
            mode="bilinear",
            padding_mode="zeros",
        )  # (B*T, 1, N, 1)

        sampled = sampled.squeeze(1).squeeze(-1).reshape(bs, T, N)
        sampled = sampled * pred_visibility
        if batched:
            return sampled.unsqueeze(-1)
        return sampled.squeeze(0).unsqueeze(-1)

        
    def get_config(self):
        return {
            "encoder": self.encoder,
            "input_size": self.input_size,
            "max_res": self.max_res,
            "fp32": self.fp32,
            "is_metrics": self.is_metrics,
            "focal_length_x": self.focal_length_x,
            "focal_length_y": self.focal_length_y,
            "device": self.device,
            "checkpoint_path": self.checkpoint_path,
            "feat_extract_mode": self.feat_extract_mode,
            "max_videos_per_forward": self.max_videos_per_forward,
        }
        
class DepthEmbedder(torch.nn.Module):
    def __init__(self, config_dict, dino_dim=None, project_to_dino_dim=False):
        super().__init__()
        self.input_depth_map_dim = config_dict.get("INPUT_DEPTH_MAP_DIM", 256) # P*P
        self.output_depth_embed_dim = config_dict.get("OUTPUT_DEPTH_EMBED_DIM", 768) # depth_embed_dim
        self.dino_dim = dino_dim 
        self.project_to_dino_dim = project_to_dino_dim
        self.depth_embed = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, self.output_depth_embed_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)   # → [B*T*N, D, 1, 1]
        )
        if self.project_to_dino_dim:
            self.proj = nn.Linear(self.output_depth_embed_dim, self.dino_dim)
            self.scale = nn.Parameter(torch.tensor(1.0))
                
    def forward(self, depth_map):
        B, T, N, PP = depth_map.shape
        P = torch.sqrt(torch.tensor(PP)).int().item()
        x = depth_map.view(B * T * N, 1, P, P)
        feat = self.depth_embed(x)  # [B*T*N, D, 1, 1]
        feat = feat.flatten(1) # [B*T*N, D]
        if self.project_to_dino_dim:
            feat = self.proj(feat) * self.scale   # [B*T*N, dino_dim]
            out_dim = self.dino_dim
        else:
            out_dim = self.output_depth_embed_dim
        feat = feat.view(B, T, N, out_dim)
        return feat # [B, T, N, D or dino_dim]
