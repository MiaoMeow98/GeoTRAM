import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

import trokens.utils.logging as logging

logger = logging.get_logger(__name__)

class FusionModule(nn.Module):
    """
    Fuses various input features:
       - apperance features from the backbone (DINO)
       - depth features from the depth wrapper (VDA)
       - intra motion fetures (2D or 3D  HoD)
       - inter motion features (HoD)

    Fusion strategies:
    - concat
    - add
    """

    def __init__(
        self,
        fusion_type,
        semantic_feat_dim,
        use_depth=False,
        depth_emb_dim=32,
        use_hod_motion_module=True,
        hod_motion_feat_dim=16,
        use_cross_motion_module=True,
        cross_motion_feat_dim=16,
        output_dim=None,
    ):
        """ Feature fusion.
        Args:
            semantic_feat_dim (int): Dimension of visual features [D in feat_to_use]
            depth_embed_dim (int): Dimension for depth embedding (default: 32)
            use_hod_motion_module (bool): Whether to use HoD motion module
            hod_motion_feat_dim (int): Dimension of HoD motion features (default: 16)
            use_cross_motion_module (bool): Whether to use cross motion module
            cross_motion_feat_dim (int): Dimension of cross motion features (default: 16)
            fusion_type (str): Type of fusion - 'concat', 'add', 'attention', 'weighted'
            output_dim (int): Output dimension. If None, determined by fusion type.
        """
        super().__init__()

        self.visual_feat_dim = semantic_feat_dim
        self.use_depth = use_depth
        self.depth_embed_dim = depth_emb_dim
        self.use_hod_motion_module = use_hod_motion_module
        self.hod_motion_feat_dim = hod_motion_feat_dim
        self.use_cross_motion_module = use_cross_motion_module
        self.cross_motion_feat_dim = cross_motion_feat_dim
        self.fusion_type = fusion_type

        if fusion_type == 'concat':
            self.output_dim = semantic_feat_dim
            if use_depth: self.output_dim += depth_emb_dim
            if use_hod_motion_module:self.output_dim += hod_motion_feat_dim
            if use_cross_motion_module:self.output_dim += cross_motion_feat_dim
        elif fusion_type == 'add':
            self.output_dim = semantic_feat_dim
        elif output_dim is not None:
            self.output_dim = output_dim
        else:
            raise ValueError("Output dim should not be None or use a valid fusion type")
        
        logger.debug(f"Initialized FusionModule: type={fusion_type}, output_dim={self.output_dim}, "
                     f"use_depth={use_depth}, use_hod_motion={use_hod_motion_module}, "
                     f"use_cross_motion={use_cross_motion_module}")
            
    def forward(self, semantic_feat, depth_feat=None, hod_motion_feat=None, cross_motion_feat=None):
        if self.fusion_type == 'concat':
            return self._concat_fusion(semantic_feat, depth_feat, hod_motion_feat, cross_motion_feat)
        elif self.fusion_type == 'add':
            return self._add_fusion(semantic_feat, depth_feat, hod_motion_feat, cross_motion_feat)
        else:
            raise ValueError(f"Unsupported fusion type: {self.fusion_type}")
        
    def _add_fusion(self, semantic_feat, depth_feat=None, hod_motion_feat=None, cross_motion_feat=None):
        fused_feature = semantic_feat
        fusion_info = []
        if self.use_depth and depth_feat is not None:
            fused_feature = fused_feature + depth_feat
            fusion_info.append("depth")
        if self.use_hod_motion_module and hod_motion_feat is not None:
            fused_feature = fused_feature + hod_motion_feat
            fusion_info.append("hod_motion")
        if self.use_cross_motion_module and cross_motion_feat is not None:
            fused_feature = fused_feature + cross_motion_feat
            fusion_info.append("cross_motion")
        
        if fusion_info:
            logger.debug(f"Fusion (ADD): combined {', '.join(fusion_info)} with semantic features. Output shape: {fused_feature.shape}")
        
        return fused_feature

    def _concat_fusion(self, semantic_feat, depth_feat=None, hod_motion_feat=None, cross_motion_feat=None):
        features = [semantic_feat]
        if self.use_depth and depth_feat is not None:
            features.append(depth_feat)
        if self.use_hod_motion_module and hod_motion_feat is not None:
            features.append(hod_motion_feat)
        if self.use_cross_motion_module and cross_motion_feat is not None:
            features.append(cross_motion_feat)
        return torch.cat(features, dim=-1)
