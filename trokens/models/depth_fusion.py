"""Depth-feature fusion module for integrating depth maps with visual features."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class DepthFeatureFusion(nn.Module):
    """
    Fuses depth maps with visual features.

    Supports multiple fusion strategies:
    - concat: Simple concatenation
    - add: Element-wise addition (requires dimensionality alignment)
    - attention: Attention-based fusion
    - weighted: Learned weighted fusion
    """

    def __init__(
        self,
        visual_feat_dim,
        depth_embed_dim=32,
        fusion_type="concat",
        output_dim=None,
    ):
        """
        Initialize depth feature fusion.

        Args:
            visual_feat_dim (int): Dimension of visual features [D in feat_to_use]
            depth_embed_dim (int): Dimension for depth embedding (default: 32)
            fusion_type (str): Type of fusion - 'concat', 'add', 'attention', 'weighted'
            output_dim (int): Output dimension. If None, determined by fusion type.
        """
        super().__init__()

        self.visual_feat_dim = visual_feat_dim
        self.depth_embed_dim = depth_embed_dim
        self.fusion_type = fusion_type

        # Depth embedding layer: [B, T, H, W, 1] -> [B, T, H, W, depth_embed_dim]
        self.depth_embed = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, depth_embed_dim, kernel_size=3, padding=1),
        )

        if fusion_type == "concat":
            self.output_dim = visual_feat_dim + depth_embed_dim
            self.fusion_layer = self._concat_fusion

        elif fusion_type == "add":
            # Project depth to match visual feature dimension
            self.depth_projection = nn.Linear(depth_embed_dim, visual_feat_dim)
            self.output_dim = visual_feat_dim
            self.fusion_layer = self._add_fusion

        elif fusion_type == "attention":
            self.attention = nn.MultiheadAttention(
                embed_dim=visual_feat_dim,
                num_heads=8,
                dropout=0.0,
                batch_first=True,
            )
            self.depth_projection = nn.Linear(depth_embed_dim, visual_feat_dim)
            self.output_dim = visual_feat_dim
            self.fusion_layer = self._attention_fusion

        elif fusion_type == "weighted":
            self.depth_projection = nn.Linear(depth_embed_dim, visual_feat_dim)
            self.gate = nn.Sequential(
                nn.Linear(visual_feat_dim * 2, visual_feat_dim), nn.Sigmoid()
            )
            self.output_dim = visual_feat_dim
            self.fusion_layer = self._weighted_fusion

        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")

        # Override output_dim if specified
        if output_dim is not None:
            self.output_dim = output_dim

    def _concat_fusion(self, visual_feat, depth_feat):
        """Simple concatenation fusion."""
        return torch.cat([visual_feat, depth_feat], dim=-1)

    def _add_fusion(self, visual_feat, depth_feat):
        """Addition-based fusion with projection."""
        depth_feat_proj = self.depth_projection(depth_feat)
        return visual_feat + depth_feat_proj

    def _attention_fusion(self, visual_feat, depth_feat):
        """Attention-based fusion."""
        depth_feat_proj = self.depth_projection(depth_feat)

        # Reshape for attention: [B*T*H*W, D]
        bs, t, h, w, d = visual_feat.shape
        visual_feat_flat = rearrange(visual_feat, "b t h w d -> (b t h w) 1 d")
        depth_feat_flat = rearrange(
            depth_feat_proj, "b t h w d -> (b t h w) 1 d"
        )

        # Apply self-attention with depth as key/value
        attn_out, _ = self.attention(
            visual_feat_flat, depth_feat_flat, depth_feat_flat
        )

        # Reshape back
        attn_out = rearrange(
            attn_out, "(b t h w) 1 d -> b t h w d", b=bs, t=t, h=h, w=w
        )

        return visual_feat + attn_out

    def _weighted_fusion(self, visual_feat, depth_feat):
        """Learned weighted fusion using gating mechanism."""
        depth_feat_proj = self.depth_projection(depth_feat)

        # Compute gating weights
        combined = torch.cat([visual_feat, depth_feat_proj], dim=-1)
        gate = self.gate(combined)

        # Weighted combination
        return gate * visual_feat + (1 - gate) * depth_feat_proj

    def _prepare_depth_maps(self, depths, target_size):
        """
        Prepare depth maps for fusion.

        Args:
            depths (torch.Tensor): Depth maps of shape [B*T, H, W]
            target_size (tuple): Target spatial size (H, W)

        Returns:
            torch.Tensor: Prepared depth maps of shape [B*T, 1, H, W]
        """
        # Normalize depth maps to [0, 1]
        depths_min = depths.amin(dim=(-2, -1), keepdim=True)
        depths_max = depths.amax(dim=(-2, -1), keepdim=True)
        depths_norm = (depths - depths_min) / (depths_max - depths_min + 1e-8)

        # Add channel dimension
        depths_norm = depths_norm.unsqueeze(1)

        # Resize to target size if needed
        if depths_norm.shape[-2:] != target_size:
            depths_norm = F.interpolate(
                depths_norm,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )

        return depths_norm

    def forward(self, visual_feat, depths):
        """
        Fuse visual features with depth maps.

        Args:
            visual_feat (torch.Tensor): Visual features of shape [B, T, H, W, D_vis]
            depths (torch.Tensor): Depth maps of shape [B, T, H, W] or [B*T, H, W]

        Returns:
            torch.Tensor: Fused features of shape [B, T, H, W, D_out]
        """
        bs, t, h, w, d_vis = visual_feat.shape

        # Reshape depths if needed
        if depths.dim() == 3:  # [B*T, H, W]
            depths = rearrange(depths, "(b t) h w -> b t h w", b=bs, t=t)
        elif depths.shape != (bs, t, h, w):
            # Resize depths to match visual feature spatial dims
            depths_flat = rearrange(depths, "b t h w -> (b t) 1 h w")
            depths_flat = F.interpolate(
                depths_flat, size=(h, w), mode="bilinear", align_corners=False
            )
            depths = rearrange(
                depths_flat, "(b t) 1 h w -> b t h w", b=bs, t=t
            )

        # Prepare depth maps: [B, T, H, W] -> [B*T, 1, H, W]
        depths_prepared = rearrange(depths, "b t h w -> (b t) h w")
        depths_prepared = self._prepare_depth_maps(depths_prepared, (h, w))

        # Embed depth: [B*T, 1, H, W] -> [B*T, depth_embed_dim, H, W]
        depth_embedded = self.depth_embed(depths_prepared)

        # Reshape back to [B, T, H, W, depth_embed_dim]
        depth_feat = rearrange(
            depth_embedded, "(b t) d h w -> b t h w d", b=bs, t=t
        )

        # Fuse features
        fused_feat = self.fusion_layer(visual_feat, depth_feat)

        return fused_feat


class DepthContextAttention(nn.Module):
    """
    Attention module that uses depth information to guide spatial attention.

    Uses depth discontinuities to modulate attention weights, preventing
    attention from crossing depth boundaries.
    """

    def __init__(self, feat_dim, num_heads=8, use_depth_edges=True):
        """
        Initialize depth-context attention.

        Args:
            feat_dim (int): Feature dimension
            num_heads (int): Number of attention heads
            use_depth_edges (bool): Use depth edges for attention masking
        """
        super().__init__()
        self.feat_dim = feat_dim
        self.num_heads = num_heads
        self.use_depth_edges = use_depth_edges

        self.attention = nn.MultiheadAttention(
            embed_dim=feat_dim, num_heads=num_heads, batch_first=True
        )

    def _compute_depth_edge_mask(self, depths, threshold=0.1):
        """
        Compute attention mask based on depth discontinuities.

        Args:
            depths (torch.Tensor): Depth maps of shape [B*T, H, W]
            threshold (float): Threshold for depth discontinuity

        Returns:
            torch.Tensor: Attention mask of shape [B*T, H*W, H*W]
        """
        # Compute depth gradients
        grad_x = torch.abs(depths[:, :, :-1] - depths[:, :, 1:])
        grad_y = torch.abs(depths[:, :-1, :] - depths[:, 1:, :])

        # Pad gradients
        grad_x = F.pad(grad_x, (0, 1))
        grad_y = F.pad(grad_y, (0, 0, 0, 1))

        # Combine gradients
        edge_map = torch.sqrt(grad_x**2 + grad_y**2)

        # Create mask: 1 where edges exist, 0 elsewhere
        mask = (edge_map > threshold).float()

        # Reshape to [B*T, H*W]
        bt, h, w = depths.shape
        mask_flat = rearrange(mask, "bt h w -> bt (h w)")

        # Create attention mask: allow attention only within same region
        # This is simplified; a full implementation would use more sophisticated masking
        att_mask = torch.bmm(
            mask_flat.unsqueeze(-1), (1 - mask_flat).unsqueeze(-2)
        )

        return att_mask

    def forward(self, visual_feat, depths=None):
        """
        Apply depth-context attention.

        Args:
            visual_feat (torch.Tensor): Features of shape [B, T, H, W, D]
            depths (torch.Tensor, optional): Depth maps of shape [B, T, H, W]

        Returns:
            torch.Tensor: Attended features of shape [B, T, H, W, D]
        """
        bs, t, h, w, d = visual_feat.shape

        # Reshape to [B*T, H*W, D]
        feat_flat = rearrange(visual_feat, "b t h w d -> (b t) (h w) d")

        # Compute attention mask if depths provided
        attn_mask = None
        if depths is not None and self.use_depth_edges:
            depths_flat = rearrange(depths, "b t h w -> (b t) h w")
            attn_mask = self._compute_depth_edge_mask(depths_flat)

        # Apply attention
        attn_out, _ = self.attention(
            feat_flat, feat_flat, feat_flat, attn_mask=attn_mask
        )

        # Reshape back to [B, T, H, W, D]
        attn_out = rearrange(
            attn_out, "(b t) (h w) d -> b t h w d", b=bs, t=t, h=h, w=w
        )

        return attn_out
