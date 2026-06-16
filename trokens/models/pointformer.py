"""Pointformer model."""
import os
from functools import partial
from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from sympy import divisors
import numpy as np
from torch.nn.init import trunc_normal_

from trokens.models.attention import TrajectoryAttentionBlock
from trokens.models.branches.motion_blocks import (
    CrossMotionModule,
    HODMotionModule,
    DepthAwareInnerMotionModule,
    DepthAwareInterMotionModule,
)
from trokens.datasets.hod import get_orientation_hist
from trokens.models.depth_wrapper import DepthWrapper, DepthEmbedder
from trokens.models.fuser import FusionModule
from trokens.utils.depth_utils import sample_depth_at_tracks_patch_version, sample_depth_at_tracks
from .build import MODEL_REGISTRY


def _get_hod_base_dim(cfg):
    """Return the base HoD feature dimension for the configured orientation_hist_type."""
    num_bins = cfg.POINT_INFO.HOD.NUM_BINS
    hist_type = cfg.POINT_INFO.HOD_ORIENTATION_HIST_TYPE
    if hist_type == '3d_interplane':
        return num_bins * 3
    elif hist_type == '3d_spherical':
        return num_bins * num_bins
    elif hist_type == '3d_spatio_temporal':
        return num_bins * num_bins * 2
    return num_bins

# pylint: disable=unused-argument,redefined-builtin

@MODEL_REGISTRY.register()
class Pointformer(nn.Module):
    """ Main model for point tracking based transformer model.
    """
    def __init__(self, cfg):
        super().__init__()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.img_size = cfg.DATA.TRAIN_CROP_SIZE
        # self.patch_size = cfg.MF.PATCH_SIZE
        if cfg.MODEL.FEAT_EXTRACTOR == "dino":
            dino_config  = cfg.MODEL.DINO_CONFIG
            vit_mode = dino_config.split("_")[1]
            if 'vits' in vit_mode:
                vit_type = 'vits'
                self.embed_dim = self.dino_feat_size = 384
            elif 'vitb' in vit_mode:
                vit_type = 'vitb'
                self.embed_dim = self.dino_feat_size = 768
            elif 'vitl' in vit_mode:
                vit_type = 'vitl'
                self.embed_dim = self.dino_feat_size = 1024

            else:
                raise NotImplementedError("Only supports ViT-B and ViT-S for DINO")
            self.patch_size = int(vit_mode.replace(vit_type, ""))
        else:
            raise NotImplementedError('Feature extractor not implemented')

        self.in_chans = cfg.MF.CHANNELS
        if cfg.TRAIN.DATASET == "epickitchens" and cfg.TASK == 'classification':
            self.num_classes = [97, 300]
        else:
            self.num_classes = cfg.MODEL.NUM_CLASSES

        # MF options
        self.depth = cfg.MF.DEPTH # Depth of transformer
        self.num_heads = cfg.MF.NUM_HEADS
        self.mlp_ratio = cfg.MF.MLP_RATIO
        self.qkv_bias = cfg.MF.QKV_BIAS
        self.drop_rate = cfg.MF.DROP
        self.drop_path_rate = cfg.MF.DROP_PATH
        self.head_dropout = cfg.MF.HEAD_DROPOUT
        self.video_input = cfg.MF.VIDEO_INPUT
        self.temporal_resolution = cfg.DATA.NUM_FRAMES
        self.use_mlp = cfg.MF.USE_MLP
        self.num_features = self.embed_dim
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.attn_drop_rate = cfg.MF.ATTN_DROPOUT
        self.head_act = cfg.MF.HEAD_ACT
        self.cfg = cfg
        self.use_precomputed_depth = cfg.MODEL.USE_PRECOMPUTED_DEPTH
        self.inner_module_type = cfg.MODEL.MOTION_MODULE.INNER_MODULE_TYPE
        self.inter_module_type = cfg.MODEL.MOTION_MODULE.INTER_MODULE_TYPE
        self.num_patches = (224 // self.patch_size) ** 2
        if cfg.POINT_INFO.ENABLE:
            self.point_grid_size = self.get_point_grid_size()
        else:
            self.point_grid_size = int(self.num_patches ** 0.5)

        # fusion module logic
        if (cfg.MODEL.MOTION_MODULE.USE_HOD_MOTION_MODULE
            and self.inner_module_type == "hod"):
            if cfg.POINT_INFO.HOD.TEMPORAL_PYRAMID:
                feat_dim = _get_hod_base_dim(cfg) * 7
            else:
                feat_dim = _get_hod_base_dim(cfg)
        else:
            feat_dim = 0

        # =============================================================================
        self.motion_out_dim = (
            cfg.MODEL.MOTION_MODULE.OUT_FEATURE_DIM or self.embed_dim
        )
        self.semantic_fusion_dim = (
            cfg.MODEL.FUSION.SEMANTIC_FUSION_DIM or self.dino_feat_size
        )
        if self.semantic_fusion_dim != self.dino_feat_size:
            self.semantic_proj = nn.Sequential(
                nn.LayerNorm(self.dino_feat_size),
                nn.Linear(self.dino_feat_size, self.semantic_fusion_dim),
                nn.GELU(),
            )
        else:
            self.semantic_proj = nn.Identity()
        # =============================================================================
        
        self.fusion_module = FusionModule(
            fusion_type= cfg.MODEL.FUSION.TYPE,
            semantic_feat_dim = self.semantic_fusion_dim
            use_depth = cfg.MODEL.USE_DEPTH,
            depth_emb_dim= cfg.MODEL.DEPTH_EMBEDDER.OUTPUT_DEPTH_EMBED_DIM,
            use_hod_motion_module= cfg.MODEL.MOTION_MODULE.USE_HOD_MOTION_MODULE,
            hod_motion_feat_dim= self.motion_out_dim,
            use_cross_motion_module= cfg.MODEL.MOTION_MODULE.USE_CROSS_MOTION_MODULE,
            cross_motion_feat_dim= self.motion_out_dim,
            output_dim= cfg.MODEL.FUSION.OUTPUT_DIM,
            self_attention_num_heads=cfg.MODEL.FUSION.SELF_ATTENTION_NUM_HEADS,
            self_attention_dropout_rate=cfg.MODEL.FUSION.SELF_ATTENTION_DROPOUT_RATE,
            self_attention_use_ffn=cfg.MODEL.FUSION.SELF_ATTENTION_USE_FFN,
            self_attention_use_pos_encoding=cfg.MODEL.FUSION.SELF_ATTENTION_USE_POS_ENCODING,
            self_attention_pos_encoding_type=cfg.MODEL.FUSION.SELF_ATTENTION_POS_ENCODING_TYPE,
            self_attention_across_dim=cfg.MODEL.FUSION.SELF_ATTENTION_ACROSS_DIM,
            self_attention_pos_encoding_across_dim=cfg.MODEL.FUSION.SELF_ATTENTION_POS_ENCODING_ACROSS_DIM,
            cross_attention_num_heads=cfg.MODEL.FUSION.CROSS_ATTENTION_NUM_HEADS,
            cross_attention_num_layers=cfg.MODEL.FUSION.CROSS_ATTENTION_NUM_LAYERS,
            cross_attention_use_ffn=cfg.MODEL.FUSION.CROSS_ATTENTION_USE_FFN,
            cross_attention_along_dim=cfg.MODEL.FUSION.CROSS_ATTENTION_ALONG_DIM,
            gated_fusion_hidden_dim=cfg.MODEL.FUSION.GATED_FUSION_HIDDEN_DIM,
            gated_fusion_output_dim=cfg.MODEL.FUSION.GATED_FUSION_OUTPUT_DIM,
            final_fusion_type=cfg.MODEL.FUSION.FINAL_FUSION_TYPE,
            self_cross_attention_use_ffn=cfg.MODEL.FUSION.SELF_CROSS_ATTENTION_USE_FFN,
        ).to(device)

        print(
            f"Semantic fusion dim: {self.semantic_fusion_dim}, "
            f"Motion out dim: {self.motion_out_dim}, "
            f"trajectory dim: {self.fusion_module.output_dim}"
        )

        # CLS token
        if cfg.MODEL.USE_CLS_TOKEN:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.fusion_module.output_dim))
            trunc_normal_(self.cls_token, std=.02)
        else:
            self.cls_token = nn.Identity()

        # # Positional embedding
        self.pos_drop = nn.Dropout(p=cfg.MF.POS_DROPOUT)

        dpr = [x.item() for x in torch.linspace(
            0, self.drop_path_rate, self.depth)]
        ##
        blocks = []
        for i in range(self.depth):
            # pt_attention is introduced, for now its just space-time attention
            _block = TrajectoryAttentionBlock(
                cfg = cfg,
                dim=self.fusion_module.output_dim,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=self.qkv_bias,
                drop=self.drop_rate,
                attn_drop=self.attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                pt_attention=cfg.MF.PT_ATTENTION,
                use_pt_visibility=cfg.MF.USE_PT_VISIBILITY or cfg.POINT_INFO.USE_PT_QUERY_MASK,
                num_mlp_layers=cfg.MF.NUM_MLP_LAYERS,
            )

            blocks.append(_block)
        self.blocks = nn.ModuleList(blocks)
        self.norm = norm_layer(self.fusion_module.output_dim)
        if self.cfg.MODEL.APPEARANCE_MODULE_DISABLE:
            assert (
            self.cfg.MODEL.MOTION_MODULE.USE_CROSS_MOTION_MODULE or
            self.cfg.MODEL.MOTION_MODULE.USE_HOD_MOTION_MODULE), "One motion module must be enabled"

        # MLP head
        if self.use_mlp:
            hidden_dim = self.embed_dim
            if self.head_act == 'tanh':
                print("Using TanH activation in MLP")
                act = nn.Tanh()
            elif self.head_act == 'gelu':
                print("Using GELU activation in MLP")
                act = nn.GELU()
            else:
                print("Using ReLU activation in MLP")
                act = nn.ReLU()
            self.pre_logits = nn.Sequential(OrderedDict([
                ('fc', nn.Linear(self.fusion_module.output_dim, hidden_dim)),
                ('act', act),
            ]))
        else:
            self.pre_logits = nn.Identity()
            self.agg_cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
            trunc_normal_(self.agg_cls_token, std=.02)


        # Classifier Head
        self.head_drop = nn.Dropout(p=self.head_dropout)
        if isinstance(self.num_classes, (list,)) and len(self.num_classes) > 1:
            for a, i in enumerate(range(len(self.num_classes))):
                setattr(self, f'head{a}', nn.Linear(
                                        self.embed_dim, self.num_classes[i]))
        else:
            self.head = (nn.Linear(self.embed_dim, self.num_classes)
                if self.num_classes > 0 else nn.Identity())

        # ==============================================================================================================
        self.traj_reweight_enable = cfg.FEW_SHOT.TRAJ_REWEIGHT.ENABLE # True in default
        self.traj_reweight_sim_cls_source = cfg.FEW_SHOT.TRAJ_REWEIGHT.SIM_CLS_SOURCE.lower() # "fusion" in default
        self.traj_reweight_fusion_alpha = cfg.FEW_SHOT.TRAJ_REWEIGHT.FUSION_ALPHA # 0.6 in default
        self.traj_reweight_temperature = cfg.FEW_SHOT.TRAJ_REWEIGHT.TEMPERATURE # 0.5 in default 
        self.traj_reweight_threshold = cfg.FEW_SHOT.TRAJ_REWEIGHT.THRESHOLD # 0.0 in default 
        self.traj_reweight_min_weight = cfg.FEW_SHOT.TRAJ_REWEIGHT.MIN_WEIGHT # 0.1 in default 
        self.traj_reweight_use_visibility_mask = cfg.FEW_SHOT.TRAJ_REWEIGHT.USE_VISIBILITY_MASK # True in default 
        self.sim_video_cls_proj = nn.Identity()
        if self.dino_feat_size == self.fusion_module.output_dim:
            self.sim_dino_cls_proj = nn.Identity()
        else:
            self.sim_dino_cls_proj = nn.Linear(self.dino_feat_size, self.fusion_module.output_dim)
        # ==============================================================================================================

        self.dino_num_patch_side = 224 // self.patch_size
        self.spatial_pos_embed = nn.Parameter(
            torch.zeros(1, self.embed_dim, self.dino_num_patch_side,
                                                        self.dino_num_patch_side))

        trunc_normal_(self.spatial_pos_embed, std=.02)
        if cfg.MODEL.FEAT_EXTRACTOR == 'resnet':
            #TODO(pulkit): Remove hard coding
            self.space_pos_embed = nn.Parameter(torch.zeros(1,49, self.embed_dim))
        else:
            self.space_pos_embed = nn.Parameter(
                                torch.zeros(1,self.num_patches, self.embed_dim))

        self.time_pos_embed = nn.Parameter(
                        torch.zeros(1,self.cfg.DATA.NUM_FRAMES, self.embed_dim))
        trunc_normal_(self.space_pos_embed, std=.02)
        trunc_normal_(self.time_pos_embed, std=.02)
        self.space_pos_drop = nn.Dropout(p=cfg.MF.POS_DROPOUT)
        self.time_pos_drop = nn.Dropout(p=cfg.MF.POS_DROPOUT)

        self.spatial_pos_embed_drop = nn.Dropout(p=cfg.MF.POS_DROPOUT)
        self.layer_to_use = None

        # Initialize weights
        self.init_weights()
        self.apply(self._init_weights)
        if cfg.MODEL.FEAT_EXTRACTOR == "dino":
            dino_config  = cfg.MODEL.DINO_CONFIG
            # Set default TORCH_HOME if not already set
            if 'TORCH_HOME' not in os.environ:
                os.environ['TORCH_HOME'] = os.path.expanduser('~/.cache/torch')
                
            local_path = os.path.join(os.environ['TORCH_HOME'], 'hub')
            if 'v2' in dino_config:
                hub_repo = 'facebookresearch_dinov2_main'
            else:
                hub_repo = 'facebookresearch_dino_main'
                
            local_path = os.path.join(local_path, hub_repo)
               
            # Try to load from local path first, fallback to github if not found
            try:
                if os.path.exists(local_path):
                    self.dino = torch.hub.load(local_path, dino_config, source='local')
                else:
                    # Fallback to github source which will download automatically
                    if 'v2' in dino_config:
                        self.dino = torch.hub.load('facebookresearch/dinov2', dino_config)
                    else:
                        self.dino = torch.hub.load('facebookresearch/dino:main', dino_config)
            except Exception as e:
                raise RuntimeError(f"Failed to load DINO model '{dino_config}' from local path '{local_path}' "
                                 f"and from GitHub. Error: {str(e)}")
            
            if 'v2' not in dino_config and hasattr(self.dino, 'num_register_tokens'):
                self.dino.num_register_tokens = 0
                
            self.feat_dict = dict()
            #output of last norm to be taken.
            layer = self.dino.norm
            self.hook = layer.register_forward_hook(self.hook_fn(self.feat_dict, 'dino'))

            self.dino = self.dino.to(device=device, dtype=torch.float32)
            # Set all DINO parameters to not require gradients
            for param in self.dino.parameters():
                param.requires_grad = False

        else:
            raise NotImplementedError('Feature extractor not implemented')

        if cfg.MODEL.USE_DEPTH and not self.use_precomputed_depth:
            print("Initializing depth wrapper")
            self.depth_wrapper = DepthWrapper(cfg.MODEL.DEPTH)
            self.depth_feat_dict = dict()
            if cfg.MODEL.DEPTH.MODEL == "dpt":
                self.depth_wrapper.depth_neck.float()
                self.depth_wrapper.depth_head.float()
                self.depth_wrapper.depth_neck.eval()
                self.depth_wrapper.depth_head.eval()
            else:
                self.depth_wrapper.video_depth_anything.eval()
                self.depth_wrapper.video_depth_anything = self.depth_wrapper.video_depth_anything.to(device)
        else:
            self.depth_wrapper = None

        if cfg.MODEL.USE_DEPTH:
            self.depth_embedder = DepthEmbedder(
                cfg.MODEL.DEPTH_EMBEDDER,
                dino_dim=self.dino_feat_size,
                project_to_dino_dim=cfg.MODEL.FUSION.TYPE=='add',
            ).to(device)
        else:
            self.depth_embedder = None
              
        if cfg.MODEL.MOTION_MODULE.USE_CROSS_MOTION_MODULE:
            if self.inter_module_type == "legacy_cross":
                self.cross_motion_module = CrossMotionModule(
                    out_feature_dim=self.motion_out_dim,
                    num_patches=self.num_patches,
                    in_fea_dim_crossmotion=self.cfg.POINT_INFO.POINT_DIM * self.cfg.POINT_INFO.NUM_POINTS_TO_SAMPLE,
                )
            elif self.inter_module_type == "depth_relation":
                self.cross_motion_module = DepthAwareInterMotionModule(
                    out_feature_dim=self.motion_out_dim,
                    node_feature_dim=self.motion_out_dim,
                    edge_hidden_dim=cfg.MODEL.MOTION_MODULE.INTER_HIDDEN_DIM,
                    edge_input_dim=12,
                    k_neighbors=cfg.MODEL.MOTION_MODULE.K_NEIGHBORS,
                    dropout=cfg.MODEL.MOTION_MODULE.DROPOUT,
                )
            else:
                raise ValueError(f"Unsupported inter trajectory module type: {self.inter_module_type}")

        if cfg.MODEL.MOTION_MODULE.USE_HOD_MOTION_MODULE:
            if self.inner_module_type == "hod":
                if cfg.POINT_INFO.HOD.TEMPORAL_PYRAMID:
                    assert cfg.POINT_INFO.HOD.TEMPORAL_PYRAMID_LEVELS == 3, 'hard coded for now'
                    feat_dim = _get_hod_base_dim(cfg) * 7
                else:
                    feat_dim = _get_hod_base_dim(cfg)
                self.hod_motion_module = HODMotionModule(
                    in_feature_dim=feat_dim,
                    out_feature_dim=self.motion_out_dim,
                    num_patches=self.num_patches,
                )
            elif self.inner_module_type == "depth_state_tcn":
                self.hod_motion_module = DepthAwareInnerMotionModule(
                    out_feature_dim=self.motion_out_dim,
                    hidden_dim=cfg.MODEL.MOTION_MODULE.INNER_HIDDEN_DIM,
                    input_dim=13,
                    kernel_size=cfg.MODEL.MOTION_MODULE.INNER_KERNEL_SIZE,
                    dropout=cfg.MODEL.MOTION_MODULE.DROPOUT,
                    smooth_z=cfg.MODEL.MOTION_MODULE.SMOOTH_Z,
                )
            else:
                raise ValueError(f"Unsupported inner trajectory module type: {self.inner_module_type}")

    def hook_fn(self, feat_dict, layer_name):
        """Hook function to extract features of specific layers"""
        def hook(module, input, output):
            # Store the extracted features as an attribute of the model
            feat_dict[layer_name] = output
        return hook

    def backward_hook_fn(self, feat_dict, layer_name):
        """Backward hook function for extracting gradients"""
        def hook(module, grad_inputs, grad_outputs):
            # Store the extracted features as an attribute of the model
            grad_out_norm = np.mean([torch.norm(grad_output).item()
                                        for grad_output in grad_outputs])
            grad_in_norm = np.mean([torch.norm(grad_input).item()
                                        for grad_input in grad_inputs])
            feat_dict[layer_name] = {
                'grad_out': np.around(grad_out_norm, 3),
                'grad_in': np.around(grad_in_norm, 3)
            }
        return hook

    def init_weights(self):
        """Initialize weights"""
        for _, p in self.named_parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _init_weights(self, m):
        """Initialize weights"""
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        """No weight decay params"""
        if self.cfg.MF.POS_EMBED == "joint":
            return {'pos_embed', 'cls_token', 'st_embed'}
        else:
            return {'pos_embed', 'cls_token', 'temp_embed'}

    def get_classifier(self):
        """Get classifier"""
        return self.head

    def get_point_grid_size(self):
        """Get point grid size"""
        all_divisors = divisors(self.cfg.POINT_INFO.NUM_POINTS_TO_SAMPLE)
        return all_divisors[len(all_divisors) // 2]

    def _resolve_point_depth_features(self, metadata, depth_maps, device):
        """Get per-point depth features from cached metadata or depth maps."""
        depth_features = metadata.get("depth_features", None)
        if depth_features is not None:
            return depth_features.to(device).float()

        depth_maps_meta = metadata.get("depth_maps", None)
        if depth_maps_meta is None:
            depth_maps_meta = depth_maps

        if depth_maps_meta is None:
            return None

        sampled_depth = []
        for batch_idx in range(depth_maps_meta.shape[0]):
            curr_depth_map = depth_maps_meta[batch_idx].to(device).float() if torch.is_tensor(depth_maps_meta) else torch.as_tensor(
                depth_maps_meta[batch_idx], dtype=torch.float32, device=device
            )
            sampled_depth.append(sample_depth_at_tracks(
                curr_depth_map,
                metadata['pred_tracks'][batch_idx],
                metadata['pred_visibility'][batch_idx],
                device=device,
            ))
        depth_features = torch.stack(sampled_depth, dim=0)
        metadata['depth_features'] = depth_features
        return depth_features

    @staticmethod
    def _remap_depth_to_motion_range(depth_features):
        """Remap depth features from [0, 1] to [-1, 1] for motion encoding."""
        if depth_features is None:
            return None
        return 2.0 * depth_features - 1.0
    
    def _gem_pool_tokens(self, tokens, dim=1, normalize=False, eps=1e-6):
        """GeM pooling over a token dimension."""
        p = self.cfg.MODEL.GEM_POOLING_P
        if p <= 0:
            raise ValueError("MODEL.GEM_POOLING_P must be > 0.")
        pooled_abs = tokens.abs().clamp(min=eps).pow(p).mean(dim=dim).pow(1.0 / p)
        pooled_sign = tokens.sign().mean(dim=dim).sign()
        pooled = pooled_abs * pooled_sign
        if normalize:
            pooled = F.normalize(pooled, p=2, dim=-1)
        return pooled
    
    # ============================================================================================
    def get_dino_outputs(self, x, return_depth_layers=False, return_cls_token=False):
        """Run DINO once and optionally return intermediate layers for DPT."""
        self.dino.eval()
        batch_size, num_frames, channel, height, width = x.shape
        x = x.view(-1, channel, height, width)
        dino_device = next(self.dino.parameters()).device
        x = x.to(device=dino_device, dtype=torch.float32)
        need_cls_token = return_depth_layers or return_cls_token
        with torch.autocast('cuda', enabled=False):
            if self.cfg.MODEL.TRAIN_BACKBONE:
                dino_outputs = self.dino.get_intermediate_layers(
                    x,
                    n=[2, 5, 8, 11] if return_depth_layers else [11],
                    return_class_token=need_cls_token,
                )
            else:
                with torch.no_grad():
                    dino_outputs = self.dino.get_intermediate_layers(
                        x,
                        n=[2, 5, 8, 11] if return_depth_layers else [11],
                        return_class_token=need_cls_token,
                    )
        if need_cls_token: # True
            if return_depth_layers: # True
                hidden_states_for_dpt = [patch_tokens for patch_tokens, _ in dino_outputs]
                feat = hidden_states_for_dpt[-1]
                if not self.cfg.MODEL.GEM_POOLING_AS_CLS:
                    cls_token_per_frame = dino_outputs[-1][1].to(dino_device)
                else:
                    cls_token_per_frame = self._gem_pool_tokens(
                        feat,
                        dim=1,
                        normalize=True,
                    ).to(dino_device)
            else:
                hidden_states_for_dpt = None
                feat, cls_token_per_frame = dino_outputs[-1]
            cls_token = cls_token_per_frame.unsqueeze(1).to(dino_device) if return_depth_layers else None
            dino_video_cls = cls_token_per_frame.view(batch_size, num_frames, -1).mean(dim=1)
        else:
            hidden_states_for_dpt = None
            cls_token = None
            dino_video_cls = None
            feat = dino_outputs[-1]

        feat_size = feat.shape[-1]
        feat = feat.view(batch_size, num_frames, self.dino_num_patch_side,
                         self.dino_num_patch_side, feat_size)
        model_device = next(self.parameters()).device
        feat = feat.to(model_device)
        if dino_video_cls is not None:
            dino_video_cls = dino_video_cls.to(model_device)
            
        # "cls token" is Dinov2 last layer cls token, which is used for later Dinov2 depth estimation;
        # "dino_video_cls" is the temporal-averaging "cls token", which is used for later few-shot trajectory reweighting.
        return feat, cls_token, hidden_states_for_dpt, dino_video_cls

    def get_dino_features(self, x):
        """Get final-layer DINO features for appearance branch only."""
        feat, _, _, _ = self.get_dino_outputs(x, return_depth_layers=False)
        return feat
    # ============================================================================================
    
    def _get_similarity_cls_token(self, cls_x_raw, dino_video_cls):
        """Select cls token source used for trajectory similarity reweighting."""
        source = self.traj_reweight_sim_cls_source
        if source == "video":
            return self.sim_video_cls_proj(cls_x_raw)
        if source == "dino":
            if dino_video_cls is None:
                raise ValueError("DINO cls token is required when SIM_CLS_SOURCE='dino'.")
            return self.sim_dino_cls_proj(dino_video_cls)
        if source in {"fusion", "fused"}:
            if dino_video_cls is None:
                raise ValueError("DINO cls token is required when SIM_CLS_SOURCE='fusion'.")
            video_cls = self.sim_video_cls_proj(cls_x_raw)
            dino_cls = self.sim_dino_cls_proj(dino_video_cls)
            alpha = self.traj_reweight_fusion_alpha
            return alpha * video_cls + (1.0 - alpha) * dino_cls # linear fusion of video-level and dino-level cls tokens
        raise ValueError(f"Unsupported SIM_CLS_SOURCE={source}")

    def _apply_traj_similarity_reweight(self, patch_x, metadata, cls_x_raw, dino_video_cls):
        """Reweight trajectory tokens by similarity to selected cls token."""
        if patch_x.ndim != 4:
            return patch_x, None

        if self.traj_reweight_use_visibility_mask and "pred_visibility" in metadata:
            visibility = metadata["pred_visibility"].float().to(patch_x.device).unsqueeze(-1)
            denom = visibility.sum(dim=1, keepdim=False).clamp_min(1e-6)
            traj_repr = (patch_x * visibility).sum(dim=1) / denom
        else:
            traj_repr = patch_x.mean(dim=1)

        sim_cls = self._get_similarity_cls_token(cls_x_raw, dino_video_cls)
        sim_cls = F.normalize(sim_cls, dim=-1)
        traj_repr = F.normalize(traj_repr, dim=-1)
        sim = torch.einsum("bd,bnd->bn", sim_cls, traj_repr)

        temperature = max(self.traj_reweight_temperature, 1e-6)
        weights = torch.sigmoid((sim - self.traj_reweight_threshold) / temperature)
        if self.traj_reweight_min_weight > 0.0: # min_weight default sets to 0.1
            weights = self.traj_reweight_min_weight + (1.0 - self.traj_reweight_min_weight) * weights

        patch_x = patch_x * weights.unsqueeze(1).unsqueeze(-1)
        return patch_x, weights

    
    def pt_forward(self, x, metadata):
        """ Forward pass for point tracking based transformer model.

        Args:
            x (torch.Tensor): Input features of shape [BS, T, N, D]
            metadata (dict): Metadata containing prediction masks

        Returns:
            torch.Tensor: Class token features
            torch.Tensor: Patch token features
        """
        if self.cfg.POINT_INFO.USE_PT_QUERY_MASK:
            pt_mask = metadata['pred_query_mask'] # [BS, T, N]
        else:
            pt_mask = metadata['pred_visibility'] # [BS, T, N]

        bs, temporal_dim, num_points, _ = x.shape
        # reshaping the input according to the attention block
        x = rearrange(x, 'b t n d -> b n t d')
        pt_mask = rearrange(pt_mask, 'b t n -> b n t')
        x = rearrange(x, 'b n t d -> b (n t) d')
        pt_mask = rearrange(pt_mask, 'b n t -> b (n t)')
        if self.cfg.MODEL.USE_CLS_TOKEN:
            cls_tokens = self.cls_token.expand(bs, -1, -1) # [BS, 1, dim]
            x = torch.cat((cls_tokens, x), dim=1) # [BS, N, dim]
            cls_token_mask = torch.ones(bs, 1).bool().to(x.device)
            pt_mask = torch.cat((cls_token_mask, pt_mask), dim=1) # [BS, N, dim]
        # Apply positional dropout
        x = self.pos_drop(x) # [BS, N, dim]
        # Encoding using transformer layers
        thw = [self.temporal_resolution, self.point_grid_size,
            int(num_points / self.point_grid_size)]
        for _, blk in enumerate(self.blocks):
            x, _ = blk(
                x,
                thw,
                pt_mask
            )
        if self.cfg.MODEL.ADAPOOLING.ENABLE:
            if self.cfg.MODEL.ADAPOOLING.TYPE == 'temporal_spatial':
                extra_cls_token =  self.agg_cls_token.expand(bs * num_points, -1, -1)
                cls_x_raw, patch_x = self.adaptive_pooling(x, extra_cls_token)
                patch_x = rearrange(patch_x, 'b n d -> b 1 n d')

            elif self.cfg.MODEL.ADAPOOLING.TYPE == 'spatial_temporal':
                extra_cls_token = self.agg_cls_token.expand(bs * temporal_dim, -1, -1)
                cls_x_raw, patch_x = self.adaptive_pooling(x, extra_cls_token)
                patch_x = rearrange(patch_x, 'b t d -> b t 1 d')
            cls_x = self.pre_logits(cls_x_raw)

        else:
            x = self.norm(x)
            if self.cfg.MODEL.USE_CLS_TOKEN:
                cls_x_raw, patch_x = x[:, 0], x[:, 1:]
                if self.cfg.MODEL.USE_PATCH_AS_CLS:
                    cls_x_raw = patch_x.mean(dim=1)
            else:
                # If cls token is not ued, for now using global average pooling
                cls_x_raw = x.mean(dim=1)
                patch_x = x

            if self.cfg.MODEL.GEM_POOLING_AS_CLS:
                cls_x_raw = self._gem_pool_tokens(patch_x, dim=1)
            elif self.cfg.MODEL.USE_PATCH_AS_CLS:
                cls_x_raw = patch_x.mean(dim=1)

            cls_x = self.pre_logits(cls_x_raw)
            # Taking the patch tokens back to the input shape
            patch_x = rearrange(patch_x, 'b (n t) d -> b t n d', t=temporal_dim)
        if not torch.isfinite(x).all():
            print("WARNING: nan in features out")
        return cls_x, patch_x, cls_x_raw

    def add_st_pos_embeddings(self, x):
        """ Add spatial and temporal positional embeddings to the input features.

        Args:
            x (torch.Tensor): Input features of shape [BS, T, P, Q, D]

        Returns:
            torch.Tensor: Output features of shape [BS, T, P, Q, D]
        """
        _, _, sp_dim_1, sp_dim_2, _ = x.shape
        # reshaping the input according to the attention block
        x = rearrange(x, 'b t p q d -> b t (p q) d')
        x = x + self.space_pos_embed.unsqueeze(0)
        x = self.space_pos_drop(x)
        x = rearrange(x, 'b t p d -> b p t d')
        x = x + self.time_pos_embed.unsqueeze(0)
        x = self.time_pos_drop(x)
        x = rearrange(x, 'b (p q) t d -> b t p q d', p=sp_dim_1, q=sp_dim_2)
        return x

    def forward(self, input_to_use):
        """Forward pass of the model"""
        x = input_to_use['video']
        metadata = input_to_use['metadata']

        if 'skip_feat_extractor' in input_to_use:
            skip_feat_extractor = input_to_use['skip_feat_extractor']
        else:
            skip_feat_extractor = False
            
        if 'skip_depth_extractor' in input_to_use:
            skip_depth_extractor = input_to_use['skip_depth_extractor']
        else:
            skip_depth_extractor = False

        depth_maps = None
        depth_features = None
        cls_token = None # Dino cls token for depth estimation
        dino_video_cls = None # Temporal-averaged Dino cls token for trajectory-reweighting
        hidden_states_for_dpt = None
            
        hod_motion_feat = None
        cross_motion_feat = None

        if not self.cfg.MODEL.APPEARANCE_MODULE_DISABLE:
            if skip_feat_extractor:
                embed_dim = self.embed_dim
                batch_size, num_frames = x.shape[:2]
                feat_to_use = torch.randn(
                    batch_size, num_frames,
                    int(self.num_patches**0.5),
                    int(self.num_patches**0.5),
                    embed_dim
                ).to(x.device)
            else:
                if self.cfg.MODEL.FEAT_EXTRACTOR == "dino":

                    # ============================================================================================
                    use_online_dpt = (
                        self.cfg.MODEL.USE_DEPTH
                        and not skip_depth_extractor
                        and self.depth_wrapper is not None
                        and self.cfg.MODEL.DEPTH.MODEL == "dpt"
                    )
                    need_dino_cls_for_reweight = (
                        self.traj_reweight_enable
                        and self.cfg.TASK == "few_shot"
                        and self.traj_reweight_sim_cls_source in {"dino", "fusion", "fused"}
                    )
                    feat_to_use, cls_token, hidden_states_for_dpt, dino_video_cls = self.get_dino_outputs(
                        x,
                        return_depth_layers=use_online_dpt,
                        return_cls_token=need_dino_cls_for_reweight,
                    )
                    # ============================================================================================

                    if self.cfg.POINT_INFO.USE_CORRELATION:
                        # for ablation study without point tracking module
                        new_metadata = get_points_using_correlation(self.cfg, feat_to_use)
                        metadata.update(new_metadata)

                else:
                    raise NotImplementedError('Feature extractor not implemented')
            
            if self.cfg.MODEL.USE_DEPTH:
                if skip_depth_extractor:
                    batch_size, num_frames, _, height, width = x.shape
                    depth_maps = torch.randn(
                        batch_size,
                        num_frames,
                        height,
                        width,
                        device=x.device,
                    )
                elif 'depth_maps' in metadata and self.use_precomputed_depth:
                    depth_maps = metadata['depth_maps'].to(x.device).float()
                    depth_features = metadata['depth_features'].to(x.device).float() if 'depth_features' in metadata else None
                elif self.depth_wrapper is not None and self.cfg.MODEL.DEPTH.MODEL == "dpt":
                # ============================================================================================
                    if hidden_states_for_dpt is None or cls_token is None:
                        raise ValueError(
                            "Online DPT depth requires DINO intermediate layers from the appearance extractor."
                        )
                    batch_size, num_frames, _, H, W = x.shape
                    hidden_states_for_dpt = [h.detach().float() for h in hidden_states_for_dpt]
                    cls_token = cls_token.detach().float()
                # ============================================================================================
                    with torch.autocast("cuda", enabled=False):
                        depth_maps = self.depth_wrapper.get_dino_depth(
                            hidden_states_for_dpt,
                            cls_token,
                            target_size=(H, W),
                        )
                    depth_maps = depth_maps.reshape(batch_size, num_frames, H, W).detach()
                    hidden_states_for_dpt = None
                    cls_token = None
                elif self.depth_wrapper is not None:
                    depth_maps, _ = self.depth_wrapper.generate_depth_map_batch(x, disparity_to_depth=True)
                else:
                    raise ValueError(
                        "USE_DEPTH=True requires depth_maps in metadata or depth_wrapper to be provided."
                    )
            
            if self.cfg.MF.USE_BASE_POS_EMBED:
                feat_to_use = self.add_st_pos_embeddings(feat_to_use)
                # ? does depth need positional embedding?

            if self.cfg.POINT_INFO.ENABLE:
                # obtaining semantic features at the tracked point locations using grid sampling
                bs, num_frames = feat_to_use.shape[:2]
                feat_to_use = rearrange(feat_to_use, 'b t p q d -> (b t) p q d')
                feat_to_use = rearrange(feat_to_use, 'b p q d -> b d p q') 
                num_x, num_y = feat_to_use.shape[-2:]
                assert self.num_patches == num_x * num_y, "Number of patches mismatch"
                pred_tracks = metadata['pred_tracks']
                pred_tracks = pred_tracks.view(bs * num_frames, -1,1,2)
                spatial_pos_embed = self.spatial_pos_embed.repeat(bs * num_frames, 1, 1, 1)
                # here they sample per frame in the batch,  with D-channel feature maps over the P x Q patch grid
                sampled_feat = F.grid_sample(
                    feat_to_use,
                    pred_tracks,
                    align_corners=True,
                    mode=self.cfg.MODEL.FEAT_EXTRACT_MODE,
                )
                if (self.cfg.MF.USE_PT_SPACE_POS_EMBED and self.cfg.FEW_SHOT.USE_MODEL
                    and not self.cfg.MF.USE_BASE_POS_EMBED):
                    sample_pos_embedding = F.grid_sample(
                        spatial_pos_embed,
                        pred_tracks,
                        align_corners=True,
                        mode='bilinear',
                    )
                    sampled_feat = sampled_feat + sample_pos_embedding
                sampled_feat = rearrange(sampled_feat, 'b d p q -> b p q d')
                #Removing the extra added dim
                sampled_feat = sampled_feat.squeeze(-2)
                sampled_feat = rearrange(sampled_feat, '(b t) p d -> b t p d', t=num_frames)
            else:
                sampled_feat = rearrange(feat_to_use, 'b t p q d -> b t (p q) d')
                self.point_grid_size = int(sampled_feat.shape[2] ** 0.5)
                
            if self.cfg.POINT_INFO.ENABLE and self.cfg.MODEL.USE_DEPTH:
                if depth_maps is None:
                    raise ValueError(
                        "USE_DEPTH=True requires depth_maps for appearance depth fusion."
                    )
                depth_device = next(self.depth_embedder.parameters()).device
                sampled_depth_feat = sample_depth_at_tracks_patch_version(
                    depth_maps,
                    metadata['pred_tracks'],
                    feat_extract_mode=self.cfg.MODEL.DEPTH.FEAT_EXTRACT_MODE,
                    dino_patch_size=self.patch_size,
                    device=depth_device,
                )
                sampled_depth_feat = sampled_depth_feat.to(depth_device)
                sampled_depth_feat = self.depth_embedder(sampled_depth_feat) # [BS, T, N, D]
            else:
                sampled_depth_feat = None 
        else:
            sampled_feat = 0
            sampled_depth_feat = 0             

        # For on-the-fly depth with POINT_DIM=3: sample depth at tracks and recompute 3D HOD
        if (self.cfg.POINT_INFO.POINT_DIM == 3
            and self.cfg.MODEL.USE_DEPTH
            and not self.use_precomputed_depth
            and depth_maps is not None):
            # Sample depth at tracked point locations: [BS, T, N, 1]
            _batch_depth_feats = []
            bs_dm = depth_maps.shape[0]
            for b in range(bs_dm):
                df = sample_depth_at_tracks(
                    depth_maps[b],                  # [T, H, W]
                    metadata['pred_tracks'][b],      # [T, N, 2]
                    metadata['pred_visibility'][b],  # [T, N]
                    device=x.device,
                )
                _batch_depth_feats.append(df)
            depth_features = torch.stack(_batch_depth_feats, dim=0)  # [BS, T, N, 1]

            # Normalize depth to [0, 1] per sample
            for b in range(depth_features.shape[0]):
                df_b = depth_features[b]
                d_min, d_max = df_b.min(), df_b.max()
                if d_max - d_min > 1e-6:
                    depth_features[b] = (df_b - d_min) / (d_max - d_min)
                else:
                    depth_features[b] = torch.zeros_like(df_b)

            metadata['depth_features'] = depth_features

             # Recompute 3D HOD with actual depth (replaces dataset placeholder)
            if (self.cfg.MODEL.MOTION_MODULE.USE_HOD_MOTION_MODULE
                and self.inner_module_type == "hod"):
                preserve_temporal = (self.cfg.POINT_INFO.HOD.PRESERVE_TEMPORAL or
                                     self.cfg.POINT_INFO.HOD.TEMPORAL_PYRAMID)
                pred_tracks_cpu = metadata['pred_tracks'].cpu().numpy()   # [BS, T, N, 2]
                depth_cpu = depth_features.cpu().detach().numpy()         # [BS, T, N, 1]
                depth_cpu = 2.0 * depth_cpu - 1.0  # remap [0,1] → [-1,1] to match xy range

                hod_feats_batch = []
                for b in range(pred_tracks_cpu.shape[0]):
                    pts_2d = np.transpose(pred_tracks_cpu[b], (1, 0, 2))   # [N, T, 2]
                    depth_z = np.transpose(depth_cpu[b], (1, 0, 2))        # [N, T, 1]
                    pts_3d = np.concatenate([pts_2d, depth_z], axis=2)      # [N, T, 3]

                    hod = get_orientation_hist(
                        pts_3d,
                        self.cfg.POINT_INFO.HOD.NUM_BINS,
                        preserve_temporal=preserve_temporal,
                        orientation_hist_type=self.cfg.POINT_INFO.HOD_ORIENTATION_HIST_TYPE,
                    )
                    hod_feats_batch.append(torch.tensor(hod, dtype=torch.float32).unsqueeze(0))

                metadata['hod_feat'] = torch.cat(hod_feats_batch, dim=0).to(x.device)

        point_coords_for_motion = metadata['pred_tracks'].float()
        if self.cfg.POINT_INFO.POINT_DIM == 3:
            if self.cfg.MODEL.USE_DEPTH:
                depth_features = self._resolve_point_depth_features(metadata, depth_maps, x.device)
                if depth_features is not None:
                    depth_features_for_motion = self._remap_depth_to_motion_range(depth_features.float())
                    point_coords_for_motion = torch.cat(
                        [metadata['pred_tracks'].float(), depth_features_for_motion], dim=-1
                    )
                else:
                    zeros = torch.zeros_like(metadata['pred_tracks'][..., :1], device=x.device)
                    point_coords_for_motion = torch.cat(
                        [metadata['pred_tracks'].float(), zeros], dim=-1
                    )
            else:
                zeros = torch.zeros_like(metadata['pred_tracks'][..., :1], device=x.device)
                point_coords_for_motion = torch.cat(
                    [metadata['pred_tracks'].float(), zeros], dim=-1
                )
                
        if self.cfg.MODEL.MOTION_MODULE.USE_HOD_MOTION_MODULE:
            if self.inner_module_type == "hod":
                hod_motion_feat = self.hod_motion_module(metadata['hod_feat'].float())
            else:
                hod_motion_feat = self.hod_motion_module(
                    point_coords_for_motion,
                    metadata['pred_visibility'],
                )

        if self.cfg.MODEL.MOTION_MODULE.USE_CROSS_MOTION_MODULE:
            if self.inter_module_type == "legacy_cross" and self.cfg.POINT_INFO.POINT_DIM == 2:
                cross_motion_feat = self.cross_motion_module(
                    metadata['pred_tracks'], 
                    metadata['pred_visibility']
                    )
            elif self.inter_module_type == "legacy_cross" and self.cfg.POINT_INFO.POINT_DIM == 3:
                # Keep legacy_cross 3D behavior aligned with trokens-depth:
                # use raw depth_features for z (without remapping to [-1, 1]).
                depth_features_for_legacy = depth_features
                if depth_features_for_legacy is None:
                    depth_features_for_legacy = self._resolve_point_depth_features(
                        metadata,
                        depth_maps,
                        x.device,
                    )
                if depth_features_for_legacy is None:
                    raise ValueError(
                        "POINT_DIM=3 requires depth_features in metadata or depth_maps in metadata "
                        "when using legacy_cross motion."
                    )
                point_coords_for_legacy_cross = torch.cat(
                    [metadata['pred_tracks'].float(), depth_features_for_legacy.float()], dim=-1
                )
                cross_motion_feat = self.cross_motion_module(
                    point_coords_for_legacy_cross, metadata['pred_visibility'])
            else:
                node_feat = hod_motion_feat if torch.is_tensor(hod_motion_feat) else None
                cross_motion_feat = self.cross_motion_module(
                    point_coords_for_motion,
                    metadata['pred_visibility'],
                    node_feat,
                )

        model_device = next(self.parameters()).device
        if torch.is_tensor(sampled_feat):
            sampled_feat = sampled_feat.to(model_device)
        if torch.is_tensor(sampled_depth_feat):
            sampled_depth_feat = sampled_depth_feat.to(model_device)
        if torch.is_tensor(hod_motion_feat):
            hod_motion_feat = hod_motion_feat.to(model_device)
        if torch.is_tensor(cross_motion_feat):
            cross_motion_feat = cross_motion_feat.to(model_device)

        sampled_feat = self.semantic_proj(sampled_feat)
        sampled_feat = self.fusion_module(
            semantic_feat=sampled_feat,
            depth_feat=sampled_depth_feat if self.cfg.MODEL.USE_DEPTH else None,
            hod_motion_feat=hod_motion_feat if self.cfg.MODEL.MOTION_MODULE.USE_HOD_MOTION_MODULE else None,
            cross_motion_feat=cross_motion_feat if self.cfg.MODEL.MOTION_MODULE.USE_CROSS_MOTION_MODULE else None,
        )
        
        cls_x, patch_x, cls_x_raw = self.pt_forward(sampled_feat, metadata)
        if self.traj_reweight_enable and self.cfg.TASK == 'few_shot':
            requires_dino_cls = self.traj_reweight_sim_cls_source in {"dino", "fusion", "fused"}
            if requires_dino_cls and dino_video_cls is None:
                # FLOPs/activation tracing may call forward with skip_feat_extractor=True.
                # In that path DINO cls is unavailable, so skip reweighting safely.
                metadata["traj_similarity_weights"] = None
            else:
                patch_x, similarity_weights = self._apply_traj_similarity_reweight(
                    patch_x=patch_x,
                    metadata=metadata,
                    cls_x_raw=cls_x_raw,
                    dino_video_cls=dino_video_cls,
                )
                metadata["traj_similarity_weights"] = similarity_weights
        x = self.head_drop(cls_x)
        x = self.head(x)
        if self.cfg.TASK == 'few_shot':
            return x, patch_x
        return x


def compute_correlation_map(features):
    """
    Compute correlation map between consecutive frames
    Args:
        features: Tensor of shape [bs, num_frames, num_patches, d]
    Returns:
        correlation: Tensor of shape [bs, num_frames-1, num_patches, num_patches]
    """
    bs, num_frames, num_patches, d = features.shape

    # Get features for all frames except last one
    feat1 = features[:, :-1]  # [bs, num_frames-1, num_patches, d]

    # Get features for all frames except first one
    feat2 = features[:, 1:]   # [bs, num_frames-1, num_patches, d]

    # Normalize the features
    feat1_norm = F.normalize(feat1, p=2, dim=-1)
    feat2_norm = F.normalize(feat2, p=2, dim=-1)

    # Compute correlation through matrix multiplication
    # Reshape for batch matrix multiplication
    feat1_reshaped = feat1_norm.view(bs * (num_frames-1), num_patches, d)
    feat2_reshaped = feat2_norm.view(bs * (num_frames-1), num_patches, d)

    # Compute correlation [bs*(num_frames-1), num_patches, num_patches]
    correlation = torch.bmm(feat1_reshaped, feat2_reshaped.transpose(1, 2))

    # Reshape back to [bs, num_frames-1, num_patches, num_patches]
    correlation = correlation.view(bs, num_frames-1, num_patches, num_patches)

    return correlation


def get_points_using_correlation(cfg, features):
    """
    Get points using correlation
    Args:
        cfg (dict): Configuration dictionary
        features (torch.Tensor): Features of shape [BS, T, P, Q, D]

    Returns:
        dict: Metadata containing prediction tracks and visibility
    """
    features = rearrange(features, 'b t p q d -> b t (p q) d')
    bs, num_frames, num_patches, _ = features.shape

    # Compute basic correlation first
    correlation = compute_correlation_map(features)

    # Apply mutual matching
    corr_b = correlation.view(bs*(num_frames-1), num_patches, num_patches)
    corr_a = corr_b

    # Get max values
    corr_b_max, _ = torch.max(corr_b, dim=1, keepdim=True)
    corr_a_max, _ = torch.max(corr_a, dim=2, keepdim=True)

    # Normalize by max values
    eps = 1e-5
    corr_b = corr_b / (corr_b_max + eps)
    corr_a = corr_a / (corr_a_max + eps)

    # Compute mutual correlation
    mutual_correlation = correlation * (corr_a.view_as(correlation) * corr_b.view_as(correlation))
    _, max_indices = torch.max(mutual_correlation, dim=-1)
    extra_indices = torch.arange(max_indices.shape[-1]).to(max_indices.device)
    extra_indices = extra_indices.unsqueeze(0).unsqueeze(0).expand(max_indices.shape[0], -1, -1)
    max_indices = torch.cat([extra_indices, max_indices], dim=1)
    if cfg.MODEL.DINO_CONFIG=="dinov2_vitb14":
        grid_points = create_normalized_grid(image_size=224, grid_size=16)
    else:
        raise NotImplementedError(f'Grid points dim not set for {cfg.MODEL.DINO_CONFIG}')
    grid_points = grid_points.to(max_indices.device)
    grid_points = rearrange(grid_points, 'n d -> 1 1 n d')
    grid_points = repeat(grid_points, '1 1 n d -> b t n d', b=bs, t=num_frames)
    new_metadata = sample_grid_points_with_indices(cfg, grid_points, max_indices)

    return new_metadata

def create_normalized_grid(image_size=224, grid_size=16):
    """
    Create a normalized grid of points from an image
    Args:
        image_size (int): Size of the image (assuming square image)
        grid_size (int): Size of the grid (e.g., 16 for 16x16 grid)
    Returns:
        grid_points: Tensor of shape [grid_size*grid_size, 2] containing normalized x,y coordinates
    """ 
    # Create linear spaces for x and y coordinates
    grid_step = image_size // grid_size
    points = torch.arange(grid_step // 2, image_size, grid_step)

    # Create meshgrid
    y, x = torch.meshgrid(points, points, indexing='ij')

    # Reshape to [N, 2] where N = grid_size * grid_size
    grid_points = torch.stack([x, y], dim=-1).reshape(-1, 2)
    # Normalize to [-1, 1]
    grid_points = 2 * (grid_points / (image_size - 1)) - 1
    return grid_points


def sample_grid_points_with_indices(cfg, grid_points, max_indices):
    """
    Sample grid points using max correlation indices
    Args:
        grid_points: Tensor of shape [bs, num_frames, num_patches, 2]
        max_indices: Tensor of shape [bs, num_frames, num_patches]
    Returns:
        sampled_points: Tensor of shape [bs, num_frames, num_patches, 2]
    """
    bs, num_frames, num_patches, _ = grid_points.shape

    # Create batch indices for gathering
    batch_indices = torch.arange(bs).view(-1, 1, 1).expand(-1, num_frames, num_patches)
    frame_indices = torch.arange(num_frames).view(1, -1, 1).expand(bs, -1, num_patches)

    # Gather points using indices
    sampled_points = grid_points[batch_indices, frame_indices, max_indices]
    new_metadata = {}
    if cfg.POINT_INFO.HOD.GET_FEAT:
        sampled_points_for_hod = rearrange(sampled_points, 'b t n d -> b n t d')
        hod_feats = []
        for i in range(bs):
            hod_feat = torch.tensor(get_orientation_hist(
                                        sampled_points_for_hod[i].cpu().numpy(),
                                        cfg.POINT_INFO.HOD.NUM_BINS,
                                        preserve_temporal=True,
                                        orientation_hist_type=cfg.POINT_INFO.HOD_ORIENTATION_HIST_TYPE))
            hod_feats.append(hod_feat.unsqueeze(0))
        hod_feats = torch.cat(hod_feats, dim=0).to(grid_points.device)
        new_metadata['hod_feat'] = hod_feats
    new_metadata['pred_tracks'] = sampled_points
    new_metadata['pred_visibility'] = torch.ones_like(
                            sampled_points).bool()[...,0].to(grid_points.device)
    new_metadata['pred_query_mask'] = torch.ones_like(
                            sampled_points).bool()[...,0].to(grid_points.device)


    return new_metadata
