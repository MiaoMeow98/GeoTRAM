"""DPT depth head that attaches to DINOv2 intermediate layers."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Reassemble(nn.Module):
    """Unflattens patch tokens back to 2D spatial map and projects channels."""
    def __init__(self, embed_dim, out_channels, scale):
        super().__init__()
        self.scale = scale
        self.proj = nn.Conv2d(embed_dim, out_channels, kernel_size=1)

    def forward(self, tokens, h_patches, w_patches):
        B, N, D = tokens.shape
        x = tokens.permute(0, 2, 1).reshape(B, D, h_patches, w_patches)
        if self.scale != 1.0:
            x = F.interpolate(x, scale_factor=self.scale,
                              mode='bilinear', align_corners=True)
        return self.proj(x)


class FusionBlock(nn.Module):
    """Fuses features from one scale, upsamples 2x."""
    def __init__(self, channels):
        super().__init__()
        self.res1 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.res2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x, skip=None):
        if skip is not None:
            x = x + skip
        x = x + self.res1(x)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        x = x + self.res2(x)
        return x


class DPTDepthHead(nn.Module):
    """
    DPT-style depth head on top of DINOv2 intermediate layers.

    Expects 4 sets of patch tokens from ViT layers (coarse to fine).
    Returns a depth map of shape (B, 1, H, W).
    """
    EMBED_DIMS = {'vits': 384, 'vitb': 768, 'vitl': 1024}

    def __init__(self, encoder='vitb', features=256, patch_size=14):
        super().__init__()
        assert encoder in self.EMBED_DIMS, f"Unknown encoder {encoder}"
        embed_dim = self.EMBED_DIMS[encoder]
        self.patch_size = patch_size

        # 4 reassemble blocks at different scales
        self.reassemble = nn.ModuleList([
            Reassemble(embed_dim, features, scale=4.0),
            Reassemble(embed_dim, features, scale=2.0),
            Reassemble(embed_dim, features, scale=1.0),
            Reassemble(embed_dim, features, scale=0.5),
        ])

        # 4 fusion blocks — bottom-up
        self.fusion = nn.ModuleList([
            FusionBlock(features),
            FusionBlock(features),
            FusionBlock(features),
            FusionBlock(features),
        ])

        # Final regression to depth
        self.head = nn.Sequential(
            nn.Conv2d(features, features // 2, kernel_size=3, padding=1),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(features // 2, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.ReLU(inplace=True),  # depth >= 0
        )

    def forward(self, intermediate_tokens, input_hw):
        """
        Args:
            intermediate_tokens: list of 4 tensors, each (B, N, D)
                                  from ViT layers [3, 6, 9, 11] (0-indexed)
            input_hw: tuple (H, W) of the original input image
        Returns:
            depth: (B, 1, H, W)
        """
        H, W = input_hw
        h_p = H // self.patch_size
        w_p = W // self.patch_size

        # Reassemble each layer's tokens into a 2D feature map
        r = [self.reassemble[i](intermediate_tokens[i], h_p, w_p)
             for i in range(4)]

        # Fuse bottom-up (coarsest = index 3 first)
        x = self.fusion[3](r[3])
        x = self.fusion[2](r[2], skip=x)
        x = self.fusion[1](r[1], skip=x)
        x = self.fusion[0](r[0], skip=x)

        depth = self.head(x)
        depth = F.interpolate(depth, size=(H, W), mode='bilinear', align_corners=True)
        return depth  # (B, 1, H, W)