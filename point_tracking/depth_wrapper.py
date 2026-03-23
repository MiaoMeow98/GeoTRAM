import os
import torch
import torch.nn.functional as F
from pathlib import Path
from vda_repo.video_depth_anything.video_depth import VideoDepthAnything


class DepthWrapper:
    """
    Wrapper for Video-Depth-Anything model.

    Handles initialization, configuration, and depth map generation for video frames.
    Can be initialized using environment variables or directly passed parameters.
    """

    def __init__(self, config_dict=None, use_env=True):
        """
        Initialize DepthWrapper.

        Args:
            config_dict (dict, optional): Configuration dictionary with keys:
                - encoder: 'vits', 'vitb', or 'vitl' (default: 'vitl')
                - checkpoint_path: Path to checkpoint file
                - input_size: Input resolution (default: 518)
                - max_res: Maximum resolution (default: 1280)
                - fp32: Use FP32 instead of FP16 (default: False)
                - is_metrics: Use metric depth variant (default: False)
                - device: 'cuda' or 'cpu' (default: auto-detect)
                - focal_length_x: Camera focal length X (default: 470.4)
                - focal_length_y: Camera focal length Y (default: 470.4)
            use_env (bool): Whether to parse environment variables (default: True)
        """

        self.model_configs = {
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

        # Parse configuration
        if use_env:
            self._parse_env_variables()

        # Override with config_dict if provided
        if config_dict:
            self._update_config(config_dict)

        # Initialize model
        self._initialize_model()

    def _parse_env_variables(self):
        """Parse environment variables for configuration."""
        self.input_size = int(os.getenv("INPUT_SIZE", 518))
        self.max_res = int(os.getenv("MAX_RES", 1280))
        self.encoder = os.getenv("ENCODER", "vitl")
        self.fp32 = bool(int(os.getenv("FP32", 0)))
        self.is_metrics = bool(int(os.getenv("METRICS", 0)))
        self.focal_length_x = float(os.getenv("FOCAL_LENGTH_X", 470.4))
        self.focal_length_y = float(os.getenv("FOCAL_LENGTH_Y", 470.4))
        self.device = os.getenv(
            "DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.checkpoint_path = os.getenv("CHECKPOINT_PATH", None)

    def _update_config(self, config_dict):
        """Update configuration with provided dictionary."""
        if "encoder" in config_dict:
            self.encoder = config_dict["encoder"]
        if "input_size" in config_dict:
            self.input_size = config_dict["input_size"]
        if "max_res" in config_dict:
            self.max_res = config_dict["max_res"]
        if "fp32" in config_dict:
            self.fp32 = config_dict["fp32"]
        if "is_metrics" in config_dict:
            self.is_metrics = config_dict["is_metrics"]
        if "focal_length_x" in config_dict:
            self.focal_length_x = config_dict["focal_length_x"]
        if "focal_length_y" in config_dict:
            self.focal_length_y = config_dict["focal_length_y"]
        if "device" in config_dict:
            self.device = config_dict["device"]
        if "checkpoint_path" in config_dict:
            self.checkpoint_path = config_dict["checkpoint_path"]

    def _initialize_model(self):
        """Initialize the VideoDepthAnything model."""
        checkpoint_name = (
            "metric_video_depth_anything"
            if self.is_metrics
            else "video_depth_anything"
        )

        # Initialize model with config
        self.video_depth_anything = VideoDepthAnything(
            **self.model_configs[self.encoder], metric=self.is_metrics
        )

        # Load checkpoint
        checkpoint_path = (
            self.checkpoint_path
            if self.checkpoint_path
            else f"{Path(__file__).parent.parent}/vda_repo/checkpoints/{checkpoint_name}_{self.encoder}.pth"
        )

        if not Path(checkpoint_path).exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        state_dict = torch.load(checkpoint_path, map_location="cpu")
        self.video_depth_anything.load_state_dict(state_dict, strict=True)

        # Move to device and set to eval mode
        self.video_depth_anything = self.video_depth_anything.to(self.device)
        self.video_depth_anything.eval()

    def generate_depth_map(self, frames, target_fps=-1):
        """
        Generate depth maps for video frames.

        Args:
            frames (list or np.ndarray): List of frames or array of shape [T, H, W, 3]
                - If list: list of numpy arrays, each shape [H, W, 3]
                - If array: numpy array of shape [T, H, W, 3]
            target_fps (int): Target FPS. -1 means original FPS (default: -1)

        Returns:
            depths (torch.Tensor): Depth maps of shape [T, H, W]
            metadata (dict): Metadata from inference (e.g., scale, shift info)
        """
        with torch.no_grad():
            depths, metadata = self.video_depth_anything.infer_video_depth(
                frames,
                target_fps,
                input_size=self.input_size,
                device=self.device,
                fp32=self.fp32,
            )

        return depths, metadata

    def generate_depth_map_batch(self, batch_frames):
        """
        Generate depth maps for a batch of video sequences.

        Args:
            batch_frames (list): List of frame sequences, each of shape [T, H, W, 3]

        Returns:
            depths_list (list): List of depth maps, each of shape [T, H, W]
            metadata_list (list): List of metadata dicts
        """
        depths_list = []
        metadata_list = []

        for frames in batch_frames:
            depths, metadata = self.generate_depth_map(frames)
            depths_list.append(depths)
            metadata_list.append(metadata)

        return depths_list, metadata_list

    def sample_depth_at_tracks(self, depth_maps, pred_tracks, pred_visibility):
        """
        Sample depth values at tracked point coordinates.
        
        Args:
            depth_maps (torch.Tensor or np.ndarray): Depth maps of shape (T, H, W)
            pred_tracks (np.ndarray): Tracked point coordinates of shape (T, N, 2)
                normalized to [-1, 1] range
            pred_visibility (np.ndarray): Visibility mask of shape (T, N)
        
        Returns:
            depth_tokens (torch.Tensor): Sampled depth values of shape (T, N, 1)
        """
        # Convert to torch tensors if needed
        if not isinstance(depth_maps, torch.Tensor):
            depth_maps = torch.from_numpy(depth_maps).float().to(self.device)
        else:
            depth_maps = depth_maps.float().to(self.device)
        
        if not isinstance(pred_tracks, torch.Tensor):
            pred_tracks = torch.from_numpy(pred_tracks).float().to(self.device)
        else:
            pred_tracks = pred_tracks.float().to(self.device)
        
        if not isinstance(pred_visibility, torch.Tensor):
            pred_visibility = torch.from_numpy(pred_visibility).float().to(self.device)
        else:
            pred_visibility = pred_visibility.float().to(self.device)
        
        T, H, W = depth_maps.shape
        T_tracks, N, _ = pred_tracks.shape
        assert T == T_tracks, f"Time dimension mismatch: {T} vs {T_tracks}"
        
        # Reshape for grid_sample: (T*N, 1, 1, 2)
        pred_tracks_reshaped = pred_tracks.reshape(T * N, 1, 1, 2)
        
        # Reshape depth_maps: (T, 1, H, W)
        depth_maps_reshaped = depth_maps.unsqueeze(1)
        
        # Sample depth at tracked locations using grid_sample
        sampled_depth = F.grid_sample(
            depth_maps_reshaped.repeat(1, 1, 1, 1),  # (T, 1, H, W)
            pred_tracks_reshaped,  # (T*N, 1, 1, 2)
            align_corners=True,
            mode='bilinear',
            padding_mode='zeros'
        )
        # sampled_depth shape: (T, 1, 1, 1) per track, need to reshape
        
        # Better approach: process each time step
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
                mode='bilinear',
                padding_mode='zeros'
            )  # (1, 1, 1, N)
            
            sampled_t = sampled_t.squeeze(0).squeeze(0)  # (N,)
            
            # Apply visibility mask (set invisible points to 0)
            sampled_t = sampled_t * vis_t
            
            depth_tokens.append(sampled_t)
        
        # Stack across time: (T, N)
        depth_tokens = torch.stack(depth_tokens, dim=0)
        
        # Add feature dimension: (T, N, 1)
        depth_tokens = depth_tokens.unsqueeze(-1)
        
        return depth_tokens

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
