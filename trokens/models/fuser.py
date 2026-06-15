import torch
import torch.nn as nn
from einops import rearrange

import trokens.utils.logging as logging
from trokens.models.fusion.attention import (
    SelfAttention, 
    CrossAttentionEncoderLayer,
    CrossAttentionTransformerEncoder
)
from trokens.models.fusion.positional_encoding import (
    FixedPositionalEncoding,
    LearnedPositionalEncoding,
)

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
    - self-attenion 
    - cross-attention (one vs rest)
    - hierarchical cross-attention (one modality K, and Q,V sequentially from other modalities)
    - gated fusion
    - self-attention + cross-attention
    - self-attention + cross-attention + gated fusion

    optionally applies FFN blocks inside each cross-attention layer
    """

    def __init__(
        self,
        fusion_type,
        semantic_feat_dim,
        use_depth=False,
        depth_emb_dim=32,
        use_hod_motion_module=True,
        hod_motion_feat_dim=16,
        self_attention_num_heads=4,
        self_attention_dropout_rate=0,
        self_attention_use_ffn=False,
        self_attention_use_pos_encoding=False,
        self_attention_pos_encoding_type='fixed',  # 'fixed' or 'learned'
        self_attention_across_dim = "spatial", # options "spatial", "temporal"
        self_attention_pos_encoding_across_dim = "same", # options "same", "spatial", "temporal", "both"
        use_cross_motion_module=True,
        cross_motion_feat_dim=16,
        output_dim=None,
        cross_attention_num_heads = 4,
        cross_attention_num_layers = 2,
        cross_attention_use_ffn = False,
        cross_attention_along_dim = "spatial", # options "spatial", "temporal", "both"
        gated_fusion_hidden_dim = 512,
        gated_fusion_output_dim = 768,
        final_fusion_type = 'concat', # 'concat' or 'gated_softmax_fusion', works only for self_cross_attention fusion type
        self_cross_attention_use_ffn = False,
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
        self.final_fusion_type = final_fusion_type

        if fusion_type == 'concat':
            self.output_dim = semantic_feat_dim
            if use_depth: self.output_dim += depth_emb_dim
            if use_hod_motion_module:self.output_dim += hod_motion_feat_dim
            if use_cross_motion_module:self.output_dim += cross_motion_feat_dim
        elif fusion_type == 'add':
            self.output_dim = semantic_feat_dim
        elif fusion_type == 'self_attention':
            if final_fusion_type == 'concat' or final_fusion_type is None:
                self.output_dim = semantic_feat_dim
                if use_depth: 
                    self.output_dim += depth_emb_dim
                if use_hod_motion_module:
                    self.output_dim += hod_motion_feat_dim
                if use_cross_motion_module:
                    self.output_dim += cross_motion_feat_dim
            elif final_fusion_type == 'gated_softmax_fusion':
                self._init_gated_softmax_fusion(semantic_feat_dim, depth_emb_dim, hod_motion_feat_dim, cross_motion_feat_dim, gated_fusion_hidden_dim, gated_fusion_output_dim)
                self.output_dim = gated_fusion_output_dim
            self._init_self_attention(
                semantic_feat_dim=semantic_feat_dim,
                depth_emb_dim=depth_emb_dim,
                hod_motion_feat_dim=hod_motion_feat_dim,
                cross_motion_feat_dim=cross_motion_feat_dim,
                self_attention_num_heads=self_attention_num_heads,
                self_attention_use_ffn=self_attention_use_ffn,
                self_attention_use_pos_encoding=self_attention_use_pos_encoding,
                self_attention_pos_encoding_type=self_attention_pos_encoding_type,
                self_attention_dropout_rate=self_attention_dropout_rate,
                self_attention_across_dim=self_attention_across_dim,
                self_attention_pos_encoding_across_dim=self_attention_pos_encoding_across_dim
            )
            
        elif fusion_type == 'cross_attention':
            self.output_dim = semantic_feat_dim
            if use_depth: 
                self.output_dim += semantic_feat_dim  # since depth is projected to semantic dim for attention, we use semantic_feat_dim here to calculate output dim after concat
            if use_hod_motion_module:
                self.output_dim += hod_motion_feat_dim
            if use_cross_motion_module:
                self.output_dim += cross_motion_feat_dim

            self.depth_to_semantic = (
                nn.Linear(depth_emb_dim, semantic_feat_dim)
                if use_depth and depth_emb_dim != semantic_feat_dim
                else nn.Identity()
            )
            self._init_attention_transformer(
                semantic_feat_out_emb=semantic_feat_dim,
                depth_feat_out_emb=semantic_feat_dim,  # project depth to semantic dim for attention
                hod_motion_emb=hod_motion_feat_dim,
                cross_motion_emb=cross_motion_feat_dim,
                cross_attention_num_heads=cross_attention_num_heads,
                cross_attention_num_layers=cross_attention_num_layers,
                cross_attention_use_ffn = cross_attention_use_ffn,
                cross_attention_along_dim = cross_attention_along_dim,
            )
        elif fusion_type == 'gated_softmax_fusion':
            self._init_gated_softmax_fusion(semantic_feat_dim, depth_emb_dim, hod_motion_feat_dim, cross_motion_feat_dim, gated_fusion_hidden_dim, gated_fusion_output_dim)
            self.output_dim = gated_fusion_output_dim
        elif fusion_type == 'gated_cross_attention':
            self.depth_to_semantic = (
                nn.Linear(depth_emb_dim, semantic_feat_dim)
                if use_depth and depth_emb_dim != semantic_feat_dim
                else nn.Identity()
            )
            self._init_attention_transformer(
                semantic_feat_out_emb=semantic_feat_dim,
                depth_feat_out_emb=semantic_feat_dim,  # project depth to semantic dim for attention
                hod_motion_emb=hod_motion_feat_dim,
                cross_motion_emb=cross_motion_feat_dim,
                cross_attention_num_heads=cross_attention_num_heads,
                cross_attention_num_layers=cross_attention_num_layers,
                cross_attention_use_ffn = cross_attention_use_ffn,
                cross_attention_along_dim = cross_attention_along_dim,
            )
            self._init_gated_softmax_fusion(semantic_feat_dim, semantic_feat_dim, hod_motion_feat_dim, cross_motion_feat_dim, gated_fusion_hidden_dim, gated_fusion_output_dim)
            self.output_dim = gated_fusion_output_dim
        elif fusion_type == 'self_cross_attention':
            if self.final_fusion_type == 'concat' or self.final_fusion_type is None:
                self.output_dim = semantic_feat_dim
                if use_depth: 
                    self.output_dim += semantic_feat_dim  # since depth is projected to semantic dim for attention, we use semantic_feat_dim here to calculate output dim after concat
                if use_hod_motion_module:
                    self.output_dim += hod_motion_feat_dim
                if use_cross_motion_module:
                    self.output_dim += cross_motion_feat_dim
            elif self.final_fusion_type == 'add':
                self.output_dim = semantic_feat_dim
            elif self.final_fusion_type == 'gated_softmax_fusion':
                self._init_gated_softmax_fusion(semantic_feat_dim, semantic_feat_dim, hod_motion_feat_dim, cross_motion_feat_dim, gated_fusion_hidden_dim, gated_fusion_output_dim)
                self.output_dim = gated_fusion_output_dim

            self.depth_to_semantic = (
                nn.Linear(depth_emb_dim, semantic_feat_dim)
                if use_depth and depth_emb_dim != semantic_feat_dim
                else nn.Identity()
            )
            self._init_self_attention(
                semantic_feat_dim=semantic_feat_dim,
                depth_emb_dim=depth_emb_dim,
                hod_motion_feat_dim=hod_motion_feat_dim,
                cross_motion_feat_dim=cross_motion_feat_dim,
                self_attention_num_heads=self_attention_num_heads,
                self_attention_use_ffn=self_attention_use_ffn,
                self_attention_use_pos_encoding=self_attention_use_pos_encoding,
                self_attention_pos_encoding_type=self_attention_pos_encoding_type,
                self_attention_dropout_rate=self_attention_dropout_rate,
                self_attention_across_dim=self_attention_across_dim,
                self_attention_pos_encoding_across_dim=self_attention_pos_encoding_across_dim
            )
            self._init_attention_transformer(
                semantic_feat_out_emb=semantic_feat_dim,
                depth_feat_out_emb=depth_emb_dim,
                hod_motion_emb=hod_motion_feat_dim,
                cross_motion_emb=cross_motion_feat_dim,
                cross_attention_num_heads=cross_attention_num_heads,
                cross_attention_num_layers=cross_attention_num_layers,
                cross_attention_use_ffn=self_cross_attention_use_ffn,
                cross_attention_along_dim=cross_attention_along_dim,
            )
        elif output_dim is not None:
            self.output_dim = output_dim
        else:
            raise ValueError("Output dim should not be None or use a valid fusion type")
        
        logger.info(f"Initialized FusionModule: type={fusion_type}, output_dim={self.output_dim}, "
                     f"use_depth={use_depth}, use_hod_motion={use_hod_motion_module}, "
                     f"use_cross_motion={use_cross_motion_module}")
            
    def forward(self, semantic_feat, depth_feat=None, hod_motion_feat=None, cross_motion_feat=None):
        if self.fusion_type == 'concat':
            return self._concat_fusion(semantic_feat, depth_feat, hod_motion_feat, cross_motion_feat)
        elif self.fusion_type == 'add':
            return self._add_fusion(semantic_feat, depth_feat, hod_motion_feat, cross_motion_feat)
        elif self.fusion_type == 'self_attention':
            return self._self_attention_fusion(semantic_feat, depth_feat, hod_motion_feat, cross_motion_feat)
        elif self.fusion_type == 'cross_attention':
            return self._cross_attention(semantic_feat, depth_feat, hod_motion_feat, cross_motion_feat)
        elif self.fusion_type == 'gated_softmax_fusion':
            return self._gated_softmax_fusion(semantic_feat, depth_feat, hod_motion_feat, cross_motion_feat)
        elif self.fusion_type == 'gated_cross_attention':
            return self._gated_cross_attention(semantic_feat, depth_feat, hod_motion_feat, cross_motion_feat)
        elif self.fusion_type == 'self_cross_attention':
            return self._self_cross_attention(semantic_feat, depth_feat, hod_motion_feat, cross_motion_feat)
        
    def _init_self_attention(self, semantic_feat_dim=768, depth_emb_dim=768, hod_motion_feat_dim=768, cross_motion_feat_dim=768, self_attention_num_heads=4, self_attention_use_ffn=False, self_attention_use_pos_encoding=False, self_attention_pos_encoding_type='fixed', self_attention_dropout_rate=0.1, self_attention_across_dim="spatial", self_attention_pos_encoding_across_dim="same"):
        if self_attention_across_dim not in {"spatial", "temporal"}:
            raise ValueError(
                "self_attention_across_dim must be one of: 'spatial', 'temporal'"
            )
        if self_attention_pos_encoding_across_dim == "same":
            self_attention_pos_encoding_across_dim = self_attention_across_dim
        if self_attention_pos_encoding_across_dim not in {"spatial", "temporal", "both"}:
            raise ValueError(
                "self_attention_pos_encoding_across_dim must be one of: 'same', 'spatial', 'temporal', 'both'"
            )
        self.self_attention_across_dim = self_attention_across_dim
        self.self_attention_use_pos_encoding = self_attention_use_pos_encoding
        self.self_attention_pos_encoding_across_dim = self_attention_pos_encoding_across_dim

        self.semantic_attn = SelfAttention(
            dim=semantic_feat_dim,
            heads=self_attention_num_heads,
            dropout_rate=self_attention_dropout_rate,
            use_ffn=self_attention_use_ffn,
            use_pos_encoding=False,
        )
        
        self.depth_attn = SelfAttention(
            dim=depth_emb_dim,
            heads=self_attention_num_heads,
            dropout_rate=self_attention_dropout_rate,
            use_ffn=self_attention_use_ffn,
            use_pos_encoding=False,
        ) if self.use_depth else None
        
        self.hod_motion_attn = SelfAttention(
            dim=hod_motion_feat_dim,
            heads=self_attention_num_heads,
            dropout_rate=self_attention_dropout_rate,
            use_ffn=self_attention_use_ffn,
            use_pos_encoding=False,
        ) if self.use_hod_motion_module else None
        
        self.cross_motion_attn = SelfAttention(
            dim=cross_motion_feat_dim,
            heads=self_attention_num_heads,
            dropout_rate=self_attention_dropout_rate,
            use_ffn=self_attention_use_ffn,
            use_pos_encoding=False,
        ) if self.use_cross_motion_module else None

        self.self_attention_pos_encodings = nn.ModuleDict()
        if self_attention_use_pos_encoding:
            self.self_attention_pos_encodings["semantic"] = self._get_positional_encoding(
                semantic_feat_dim, self_attention_pos_encoding_type
            )
            if self.use_depth:
                self.self_attention_pos_encodings["depth"] = self._get_positional_encoding(
                    depth_emb_dim, self_attention_pos_encoding_type
                )
            if self.use_hod_motion_module:
                self.self_attention_pos_encodings["hod_motion"] = self._get_positional_encoding(
                    hod_motion_feat_dim, self_attention_pos_encoding_type
                )
            if self.use_cross_motion_module:
                self.self_attention_pos_encodings["cross_motion"] = self._get_positional_encoding(
                    cross_motion_feat_dim, self_attention_pos_encoding_type
                )

    def _get_positional_encoding(self, dim, pos_encoding_type):
        if self.self_attention_pos_encoding_across_dim == "both":
            axes = ("spatial", "temporal")
        elif self.self_attention_pos_encoding_across_dim in ["spatial", "temporal"]:
            axes = (self.self_attention_pos_encoding_across_dim,)

        pos_enc = nn.ModuleDict()
        for axis in axes:
            if pos_encoding_type == "fixed":
                pos_enc[axis] = FixedPositionalEncoding(dim, max_length=5000)
            elif pos_encoding_type == "learned":
                pos_enc[axis] = LearnedPositionalEncoding(
                    max_position_embeddings=1024,
                    embedding_dim=dim,
                    seq_length=1024,
                )
        return pos_enc

    def _init_attention_transformer(self, semantic_feat_out_emb=768, depth_feat_out_emb=768, hod_motion_emb=768, cross_motion_emb=768, cross_attention_num_heads = 4, cross_attention_num_layers = 2,
                                    cross_attention_use_ffn = False,     cross_attention_along_dim = "spatial"
        ):
        # if cross_attention_along_dim is both, two times the number of layers are applied, once along spatial dimension and once along temporal dimension
        self.cross_attention_along_dim = cross_attention_along_dim
        self.cross_attention_use_ffn = cross_attention_use_ffn

        if depth_feat_out_emb != semantic_feat_out_emb:
            depth_feat_out_emb = semantic_feat_out_emb

        active_dims = {"semantic": semantic_feat_out_emb}
        if self.use_depth:
            active_dims["depth"] = depth_feat_out_emb
        if self.use_hod_motion_module:
            active_dims["hod_motion"] = hod_motion_emb
        if self.use_cross_motion_module:
            active_dims["cross_motion"] = cross_motion_emb
        if len(active_dims) < 2:
            raise ValueError(
                "Cross-attention requires at least two active modalities."
            )

        if self.cross_attention_along_dim in ["spatial", "both"]:
            self.semantic_spatial_enc_layer = CrossAttentionEncoderLayer(
                d_model=semantic_feat_out_emb,
                nhead=cross_attention_num_heads,
                use_ffn=cross_attention_use_ffn,
            )
            self.semantic_spatial_transformer = CrossAttentionTransformerEncoder(
                self.semantic_spatial_enc_layer, num_layers=cross_attention_num_layers
            )

            self.depth_spatial_enc_layer = CrossAttentionEncoderLayer(
                d_model=depth_feat_out_emb,
                nhead=cross_attention_num_heads,
                use_ffn=cross_attention_use_ffn,
            )
            self.depth_spatial_transformer = CrossAttentionTransformerEncoder(
                self.depth_spatial_enc_layer, num_layers=cross_attention_num_layers
            )

            self.hod_spatial_enc_layer = CrossAttentionEncoderLayer(
                d_model=hod_motion_emb,
                nhead=cross_attention_num_heads,
                use_ffn=cross_attention_use_ffn,
            )
            self.hod_spatial_transformer = CrossAttentionTransformerEncoder(
                self.hod_spatial_enc_layer, num_layers=cross_attention_num_layers
            )

            self.motion_spatial_enc_layer = CrossAttentionEncoderLayer(
                d_model=cross_motion_emb,
                nhead=cross_attention_num_heads,
                use_ffn=cross_attention_use_ffn,
            )
            self.motion_spatial_transformer = CrossAttentionTransformerEncoder(
                self.motion_spatial_enc_layer, num_layers=cross_attention_num_layers
            )

        if self.cross_attention_along_dim in ["temporal", "both"]:
            self.semantic_temporal_enc_layer = CrossAttentionEncoderLayer(
                d_model=semantic_feat_out_emb,
                nhead=cross_attention_num_heads,
                use_ffn=cross_attention_use_ffn,
            )
            self.semantic_temporal_transformer = CrossAttentionTransformerEncoder(
                self.semantic_temporal_enc_layer, num_layers=cross_attention_num_layers
            )

            self.depth_temporal_enc_layer = CrossAttentionEncoderLayer(
                d_model=depth_feat_out_emb,
                nhead=cross_attention_num_heads,
                use_ffn=cross_attention_use_ffn,
            )
            self.depth_temporal_transformer = CrossAttentionTransformerEncoder(
                self.depth_temporal_enc_layer, num_layers=cross_attention_num_layers
            )

            self.hod_temporal_enc_layer = CrossAttentionEncoderLayer(
                d_model=hod_motion_emb,
                nhead=cross_attention_num_heads,
                use_ffn=cross_attention_use_ffn,
            )
            self.hod_temporal_transformer = CrossAttentionTransformerEncoder(
                self.hod_temporal_enc_layer, num_layers=cross_attention_num_layers
            )

            self.motion_temporal_enc_layer = CrossAttentionEncoderLayer(
                d_model=cross_motion_emb,
                nhead=cross_attention_num_heads,
                use_ffn=cross_attention_use_ffn,
            )
            self.motion_temporal_transformer = CrossAttentionTransformerEncoder(
                self.motion_temporal_enc_layer, num_layers=cross_attention_num_layers
            )

        if self.cross_attention_along_dim == "temporal":
            # if not applying along both dimensions, we still need to initialize the transformers for the modalities, but they won't be used
            self.semantic_spatial_transformer = None
            self.depth_spatial_transformer = None
            self.hod_spatial_transformer = None
            self.motion_spatial_transformer = None
        elif self.cross_attention_along_dim == "spatial":
            self.semantic_temporal_transformer = None
            self.depth_temporal_transformer = None
            self.hod_temporal_transformer = None
            self.motion_temporal_transformer = None

    def _init_gated_softmax_fusion(self, semantic_feat_dim=768, depth_emb_dim=768, hod_motion_feat_dim=768, cross_motion_feat_dim=768, gated_fusion_hidden_dim=64, gated_fusion_output_dim=768):
        self.gated_modalities = ["semantic"]
        self.gated_dims = [semantic_feat_dim]

        if self.use_depth:
            self.gated_modalities.append("depth")
            self.gated_dims.append(depth_emb_dim)
        if self.use_hod_motion_module:
            self.gated_modalities.append("hod_motion")
            self.gated_dims.append(hod_motion_feat_dim)
        if self.use_cross_motion_module:
            self.gated_modalities.append("cross_motion")
            self.gated_dims.append(cross_motion_feat_dim)

        self.gated_value_projs = nn.ModuleList([
            nn.Linear(dim, gated_fusion_output_dim) for dim in self.gated_dims
        ]) # each dim gets a linear layer, input is modality dim, which is mapped to a common gated fusion dim
        
        total_input_dim = sum(self.gated_dims)
        self.gated_gate = nn.Sequential(
            nn.LayerNorm(total_input_dim),
            nn.Linear(total_input_dim, gated_fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(gated_fusion_hidden_dim, len(self.gated_modalities))
        ) # logit per modality for softmax gating

        self.gated_softmax = nn.Softmax(dim=-1)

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

    def _apply_self_attention_along_dim(self, feat, attn, along_dim, b, t, p):
        if along_dim == "spatial":
            feat = rearrange(feat, "b t p d -> (b t) p d")
            feat = attn(feat)
            return rearrange(feat, "(b t) p d -> b t p d", b=b, t=t)
        if along_dim == "temporal":
            feat = rearrange(feat, "b t p d -> (b p) t d")
            feat = attn(feat)
            return rearrange(feat, "(b p) t d -> b t p d", b=b, p=p)

    def _apply_pos_encoding_along_dim(self, feat, pos_encoding, along_dim, b, t, p):
        if along_dim == "spatial":
            feat = rearrange(feat, "b t p d -> (b t) p d")
            feat = pos_encoding(feat)
            return rearrange(feat, "(b t) p d -> b t p d", b=b, t=t)
        if along_dim == "temporal":
            feat = rearrange(feat, "b t p d -> (b p) t d")
            feat = pos_encoding(feat)
            return rearrange(feat, "(b p) t d -> b t p d", b=b, p=p)

    def _apply_self_attention_pos_encoding(self, modality, feat, b, t, p):
        if not self.self_attention_use_pos_encoding:
            return feat
        if modality not in self.self_attention_pos_encodings:
            return feat
        
        # can be temporal, spatial or both, and the positional encoding will be applied accordingly
        pos_encodings = self.self_attention_pos_encodings[modality]
        for axis, pos_encoding in pos_encodings.items():
            feat = self._apply_pos_encoding_along_dim(feat, pos_encoding, axis, b, t, p)

        return feat

    def _apply_self_attention(self, modality, feat, attn, b, t, p):
        feat = self._apply_self_attention_pos_encoding(modality, feat, b, t, p)
        return self._apply_self_attention_along_dim(
            feat, attn, self.self_attention_across_dim, b, t, p
        )

    def _self_attention_fusion(self, semantic_feat, depth_feat=None, hod_motion_feat=None, cross_motion_feat=None, return_per_modality=False):
        b, t, p, d = semantic_feat.shape
        
        semantic_attended = self._apply_self_attention(
            "semantic", semantic_feat, self.semantic_attn, b, t, p
        )
        features = {"semantic": semantic_attended}
        
        if self.depth_attn is not None and depth_feat is not None:
            depth_attended = self._apply_self_attention(
                "depth", depth_feat, self.depth_attn, b, t, p
            )
            features["depth"] = depth_attended
        else:
            depth_attended = None
        
        if self.hod_motion_attn is not None and hod_motion_feat is not None:
            hod_attended = self._apply_self_attention(
                "hod_motion", hod_motion_feat, self.hod_motion_attn, b, t, p
            )
            features["hod_motion"] = hod_attended
        else:
            hod_attended = None
        
        if self.cross_motion_attn is not None and cross_motion_feat is not None:
            cross_attended = self._apply_self_attention(
                "cross_motion", cross_motion_feat, self.cross_motion_attn, b, t, p
            )
            features["cross_motion"] = cross_attended
        else:
            cross_attended = None
            
        fused = list(features.values())
        
        if return_per_modality:
            return fused, list(features.keys())
        
        if self.final_fusion_type == 'concat' or self.final_fusion_type is None:
            return self._concat_fusion(
                semantic_attended, 
                depth_attended, 
                hod_attended, 
                cross_attended
            )
        elif self.final_fusion_type == 'gated_softmax_fusion':
            return self._gated_softmax_fusion(
                semantic_attended, 
                depth_attended, 
                hod_attended, 
                cross_attended
            )
        else:
            return self._concat_fusion(
                semantic_attended, 
                depth_attended, 
                hod_attended, 
                cross_attended
            )

    def _run_cross_attention_pass(self, features, transformers, along_dim, b, t, p):
        if along_dim == "spatial":
            seq_features = {
                name: rearrange(feat, "b t p d -> (b t) p d")
                for name, feat in features.items()
            }
        elif along_dim == "temporal":
            seq_features = {
                name: rearrange(feat, "b t p d -> (b p) t d")
                for name, feat in features.items()
            }

        attended = {}
        for modality, modality_feat in seq_features.items():
            memory = torch.cat(
                [feat for other, feat in seq_features.items() if other != modality],
                dim=1,
            )
            attended[modality] = transformers[modality][along_dim](modality_feat, memory)

        if along_dim == "spatial":
            return {
                name: rearrange(feat, "(b t) p d -> b t p d", b=b, t=t)
                for name, feat in attended.items()
            }
        return {
            name: rearrange(feat, "(b p) t d -> b t p d", b=b, p=p)
            for name, feat in attended.items()
        }

    def _cross_attention(self, semantic_feat, depth_feat, hod_motion_feat, cross_motion_feat, return_per_modality=False):
        b, t, p, d = semantic_feat.shape

        features = {"semantic": semantic_feat}
        transformers = {"semantic": {"spatial": self.semantic_spatial_transformer, "temporal": self.semantic_temporal_transformer}}

        if self.use_depth:
            features["depth"] = depth_feat
            transformers["depth"] = {"spatial": self.depth_spatial_transformer, "temporal": self.depth_temporal_transformer}
        if self.use_hod_motion_module:
            features["hod_motion"] = hod_motion_feat
            transformers["hod_motion"] = {"spatial": self.hod_spatial_transformer, "temporal": self.hod_temporal_transformer}
        if self.use_cross_motion_module:
            features["cross_motion"] = cross_motion_feat
            transformers["cross_motion"] = {"spatial": self.motion_spatial_transformer, "temporal": self.motion_temporal_transformer}

        if "depth" in features:
            features["depth"] = self.depth_to_semantic(features["depth"])

        if self.cross_attention_along_dim == "both":
            features = self._run_cross_attention_pass(features, transformers, "spatial", b, t, p)
            features = self._run_cross_attention_pass(features, transformers, "temporal", b, t, p)
        else:
            features = self._run_cross_attention_pass(
                features, transformers, self.cross_attention_along_dim, b, t, p
            )

        fused = list(features.values())
        if return_per_modality:
            return fused, list(features.keys())
        return torch.cat(fused, dim=-1)

    def _gated_softmax_fusion(self, semantic_feat, depth_feat, hod_motion_feat, cross_motion_feat):
        feats = [semantic_feat]
        if self.use_depth:
            feats.append(depth_feat)
        if self.use_hod_motion_module:
            feats.append(hod_motion_feat)
        if self.use_cross_motion_module:
            feats.append(cross_motion_feat)

        gate_logits = self.gated_gate(torch.cat(feats, dim=-1))
        gates = self.gated_softmax(gate_logits)

        values = torch.stack(
            [proj(feat) for proj, feat in zip(self.gated_value_projs, feats)], dim=-2
        ) # [B, T, P, M, D_out]

        return (gates.unsqueeze(-1) * values).sum(dim=-2) # [B, T, P, D_out]
        
    def _gated_cross_attention(self, semantic_feat, depth_feat, hod_motion_feat, cross_motion_feat):
        # first do cross attention, then gated fusion
        cross_attended, modalities = self._cross_attention(
            semantic_feat, depth_feat, hod_motion_feat, cross_motion_feat, return_per_modality=True
        )
        modality_to_feat = {modality: feat for modality, feat in zip(modalities, cross_attended)}
        
        return self._gated_softmax_fusion(
            semantic_feat=modality_to_feat.get("semantic", None),
            depth_feat=modality_to_feat.get("depth", None),
            hod_motion_feat=modality_to_feat.get("hod_motion", None),
            cross_motion_feat=modality_to_feat.get("cross_motion", None)
        )
    
    def _self_cross_attention(self, semantic_feat, depth_feat, hod_motion_feat, cross_motion_feat):
        self_attended, modalities = self._self_attention_fusion(semantic_feat, depth_feat, hod_motion_feat, cross_motion_feat, True)
        
        modality_to_feat = {modality: feat for modality, feat in zip(modalities, self_attended)}
        
        self_cross_attended, modalities = self._cross_attention(
            modality_to_feat.get("semantic", None), 
            modality_to_feat.get("depth", None), 
            modality_to_feat.get("hod_motion", None), 
            modality_to_feat.get("cross_motion", None),
            return_per_modality=True
        )
        
        modality_to_cross_attended = {modality: feat for modality, feat in zip(modalities, self_cross_attended)}
        
        if self.final_fusion_type == 'concat':
            return self._concat_fusion(
                modality_to_cross_attended.get("semantic", None),
                modality_to_cross_attended.get("depth", None),
                modality_to_cross_attended.get("hod_motion", None),
                modality_to_cross_attended.get("cross_motion", None)
            )
        elif self.final_fusion_type == 'gated_softmax_fusion':
            return self._gated_softmax_fusion(
                modality_to_cross_attended.get("semantic", None),
                modality_to_cross_attended.get("depth", None),
                modality_to_cross_attended.get("hod_motion", None),
                modality_to_cross_attended.get("cross_motion", None)
            )
        elif self.final_fusion_type == 'add':
            return self._add_fusion(
                modality_to_cross_attended.get("semantic", None),
                modality_to_cross_attended.get("depth", None),
                modality_to_cross_attended.get("hod_motion", None),
                modality_to_cross_attended.get("cross_motion", None)
            )
