"""DINOv2 + DPT depth (facebook/dpt-dinov2-base-nyu), the depth used by the GeoTRAM model.

Exposes the same methods as the Video-Depth-Anything DepthWrapper used in this
folder (generate_depth_map, generate_depth_map_batch, sample_depth_at_tracks),
so the point-tracking scripts can switch between the two with --depth_source.
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from geotram.models.depth_wrapper import DepthWrapper

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
# DINOv2 blocks fed to the DPT neck; must match get_dino_outputs() in pointformer.py.
_DPT_LAYERS = [2, 5, 8, 11]
_DINO_SIZE = 224


class DinoDPTDepth:
    def __init__(self, device=None, frames_per_forward=32):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.frames_per_forward = frames_per_forward
        self.dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        self.dino = self.dino.to(self.device).eval()
        self.dpt = DepthWrapper(
            {
                "MODEL": "dpt",
                "DEVICE": str(self.device),
                "MAX_VIDEOS_PER_FORWARD": frames_per_forward,
            }
        )
        self.mean = torch.tensor(_IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(_IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def _infer(self, frames):
        """frames: uint8 [T, C, H, W] tensor. Returns metric depth [T, H, W] on CPU."""
        _, _, height, width = frames.shape
        depths = []
        for start in range(0, frames.shape[0], self.frames_per_forward):
            x = frames[start : start + self.frames_per_forward].to(self.device).float() / 255.0
            x = F.interpolate(
                x, size=(_DINO_SIZE, _DINO_SIZE), mode="bilinear",
                align_corners=False, antialias=True,
            )
            x = (x - self.mean) / self.std
            outs = self.dino.get_intermediate_layers(
                x, n=_DPT_LAYERS, return_class_token=True
            )
            hidden_states = [patch_tokens for patch_tokens, _ in outs]
            cls_token = outs[-1][1].unsqueeze(1)
            depths.append(
                self.dpt.get_dino_depth(
                    hidden_states, cls_token, target_size=(height, width)
                ).float().cpu()
            )
        return torch.cat(depths, dim=0)

    def _postprocess(self, depth, disparity_to_depth):
        # DPT predicts depth directly. With disparity_to_depth=True, apply the same
        # quantile clamp and [-1, 1] normalisation as the VDA path, so both sources
        # give comparable values (larger = farther).
        if not disparity_to_depth:
            return depth
        disparity = 1.0 / depth.clamp(min=1e-6)
        return self.dpt._disparity_to_depth(disparity, normalize_depth=True)

    def generate_depth_map(self, frames, target_fps=-1, disparity_to_depth=False):
        """frames: [T, H, W, C] uint8 array. Returns (depth [T, H, W], target_fps)."""
        frames = torch.as_tensor(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
        depth = self._infer(frames)
        return self._postprocess(depth, disparity_to_depth), target_fps

    def generate_depth_map_batch(self, x, disparity_to_depth=False):
        """x: [B, T, C, H, W] uint8. Returns (depth [B, T, H, W], None)."""
        x = torch.as_tensor(x)
        if x.ndim == 4:
            x = x.unsqueeze(0)
        depths = [
            self._postprocess(self._infer(frames), disparity_to_depth) for frames in x
        ]
        return torch.stack(depths, dim=0), None

    def sample_depth_at_tracks(self, depth_maps, pred_tracks, pred_visibility):
        return self.dpt.sample_depth_at_tracks(depth_maps, pred_tracks, pred_visibility)
