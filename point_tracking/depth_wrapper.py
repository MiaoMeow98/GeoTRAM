import os
from vda_repo.video_depth_anything.video_depth import VideoDepthAnything
import torch


class DepthWrapper:
    def __init__(self):
        model_configs = {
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
        checkpoint_name = (
            "metric_video_depth_anything"
            if self.is_metrics
            else "video_depth_anything"
        )

        video_depth_anything = VideoDepthAnything(
            **model_configs[self.encoder], metric=self.is_metrics
        )
        video_depth_anything.load_state_dict(
            torch.load(
                f"/home/s3544648/mml/trokens-depth/vda_repo/checkpoints/{checkpoint_name}_{self.encoder}.pth",
                map_location="cpu",
            ),
            strict=True,
        )
        video_depth_anything = video_depth_anything.to(self.device).eval()

    def parse_env_variables(self):
        self.input_size = int(os.getenv("INPUT_SIZE", 518))
        self.max_res = int(os.getenv("MAX_RES", 1280))
        self.encoder = os.getenv("ENCODER", "vitl")
        self.fp32 = bool(int(os.getenv("FP32", 0)))  # 0 for False, 1 for True
        self.is_metrics = bool(
            int(os.getenv("METRICS", 0))
        )  # 0 for False, 1 for True
        self.focal_length_x = float(os.getenv("FOCAL_LENGTH_X", 470.4))
        self.focal_length_y = float(os.getenv("FOCAL_LENGTH_Y", 470.4))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def generate_depth_map(self, frames):
        """
        Generate a depth map for an array of video frames.
        Args:
            frame: A single video frame (numpy array or tensor).
        Returns:
            depth_map: The generated depth map.
        """
        depths, _ = self.video_depth_anything.infer_video_depth(
            frames,
            -1,  # target_fps, -1 means the original fps
            input_size=self.input_size,
            device=self.device,
            fp32=self.fp32,
        )

        return depths
