"""Motion blocks"""
from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# pylint: disable=redefined-builtin
class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""
    def forward(self, input: torch.Tensor):
        """Forward pass for LayerNorm"""
        orig_type = input.dtype
        ret = super().forward(input.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    """QuickGELU activation function"""
    def forward(self, x: torch.Tensor):
        """Forward pass for QuickGELU"""
        return x * torch.sigmoid(1.702 * x)


def cross_patch_motion_v1_allneighbors(point_trajs_gt_coord, point_trajs_visibility_mask):
    """
    Computes cross-patch motion features for each spatio-temporal tokens.

    Args:
        point_trajs_gt_coord: Tensor of shape (B, M, T, point_dim) -> M trajectories
                                point coordinates, normalized between [-1, 1]
        point_trajs_visibility_mask: Tensor of shape (B, M, T) -> 1, Point visibility

    Returns:
        cross_path_motion_feature: Tensor of shape (B, T, M, D), D = M*point_dim for all neighbors

    """
    batch_size, num_points, temporal_len, point_dim = point_trajs_gt_coord.shape
    assert point_trajs_visibility_mask.shape == (batch_size, num_points, temporal_len)

    # Find indices where NaNs occur in point_trajs_gt_coord
    check_nan_all_dims = False
    if check_nan_all_dims:
        nan_indices = torch.isnan(point_trajs_gt_coord).any(dim=-1)  # NaN in any coordinate (x, y or z)
    else:
        nan_indices = torch.isnan(point_trajs_gt_coord)  # NaN in any coordinate (x, y or z)

    # Set NaN values in point_trajs_gt_coord to 0
    point_trajs_gt_coord = torch.nan_to_num(point_trajs_gt_coord, nan=0.0)

    # Set corresponding entries in point_trajs_visibility_mask to 0
    # Only need to check one coordinate for NaN
    if check_nan_all_dims:
        point_trajs_visibility_mask[nan_indices] = 0
    else:
        point_trajs_visibility_mask[nan_indices[..., 0]] = 0

    # (B, M, T, point_dim) -> (B, M, T, 1, point_dim)
    tensor_centers = point_trajs_gt_coord.unsqueeze(3)

    tensor_neighbors = point_trajs_gt_coord.permute(0, 2, 1, 3).unsqueeze(1)

    # (B, M, T, M, point_dim)
    distances_relative = tensor_centers - tensor_neighbors

    # Create a visibility mask for each pair
    vis_mask_centers = point_trajs_visibility_mask.unsqueeze(3)
    vis_mask_neighbors = point_trajs_visibility_mask.permute(0, 2, 1).unsqueeze(1)
    vis_mask_pair = vis_mask_centers * vis_mask_neighbors

    # Apply the mask to the relative distances
    # (B, M, T, M, point_dim)
    distances_relative = distances_relative * vis_mask_pair.unsqueeze(-1)

    # (B, M, T, M, point_dim) -> (B, M, T, D)
    feature_dim = num_points * point_dim
    cross_path_motion_fea = distances_relative.reshape(batch_size, num_points,
                                                        temporal_len, feature_dim)

    return cross_path_motion_fea





# ========================================================================================================
#                            1. Legacy HoD and CrossMotion modules    
# ========================================================================================================

class CrossMotionModule(nn.Module):
    """Cross motion module"""
    def __init__(
        self,
        out_feature_dim =768,
        num_patches = 256,
        in_fea_dim_crossmotion = 256,

    ):
        super().__init__()
        self.num_patches = num_patches # we don't need cls token

        self.ln2 = LayerNorm(out_feature_dim)

        self.fc2 =nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(in_fea_dim_crossmotion, 4*out_feature_dim)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(4*out_feature_dim, out_feature_dim))
        ]))

        #self.fc2 =nn.Linear(in_fea_dim_crossmotion, out_feature_dim)


        print('verbose...CrossMotionModules')


    def forward(self, point_trajs_gt_coord, point_trajs_visibility_mask):
        '''
        Args:
        point_trajs_gt_coord: Tensor of shape (B, T, M, point_dim) -> M trajectories point coordinates,
                                normalized between [-1, 1]
        point_trajs_visibility_mask: Tensor of shape (B, T, M) -> Point visibility mask
        Returns:
            cross_path_motion_feature: Tensor of shape (B, T, M, D), D = M*point_dim for all neighbors

        '''

        point_trajs_gt_coord = rearrange(point_trajs_gt_coord, 'b t m d -> b m t d')
        batch_size, num_points, temporal_len, point_dim = point_trajs_gt_coord.shape
        point_trajs_visibility_mask = rearrange(point_trajs_visibility_mask, 'b t m -> b m t')
        assert point_trajs_visibility_mask.shape == (batch_size, num_points, temporal_len)

        #### range assertion
        # Check if all values are between 0 and 1, inclusive
        assert (point_trajs_visibility_mask.max() <= 1.0 and \
            point_trajs_visibility_mask.min() >= 0.0), "Tensor values outside the range [0, 1]."

        ######### handle NAN here
        check_nan_all_dims = False
        
        # Find indices where NaNs occur in point_trajs_gt_coord
        if check_nan_all_dims:
            nan_indices = torch.isnan(point_trajs_gt_coord).any(dim=-1)  # NaN in any coordinate (x, y or z)
        else:
            nan_indices = torch.isnan(point_trajs_gt_coord)  # NaN in any coordinate (x, y or z)

        # Set NaN values in point_trajs_gt_coord to 0
        point_trajs_gt_coord = torch.nan_to_num(point_trajs_gt_coord, nan=0.0)

        # Set corresponding entries in point_trajs_visibility_mask to 0
        # Only need to check one coordinate (x or y) for NaN 0
        if check_nan_all_dims:
            point_trajs_visibility_mask[nan_indices] = 0
        else:
            point_trajs_visibility_mask[nan_indices[..., 0]] = 0

      ########## self motion delta within a trajectory
        point_trajs_delta_coords_full = cross_patch_motion_v1_allneighbors(
            point_trajs_gt_coord, point_trajs_visibility_mask)
        selfmotion_feas = self.ln2(
                    self.fc2(point_trajs_delta_coords_full))
        motion_out_feas = rearrange(selfmotion_feas, 'b m t d -> b t m d')

        return motion_out_feas


class HODMotionModule(nn.Module):
    """HOD motion module"""
    def __init__(
        self,
        out_feature_dim =768,
        num_patches = 256,
        in_feature_dim = 32,
    ):
        super().__init__()
        self.num_patches = num_patches 

        self.ln2 = LayerNorm(out_feature_dim)

        self.fc2 =nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(in_feature_dim, 4*out_feature_dim)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(4*out_feature_dim, out_feature_dim))
        ]))

        print('verbose...HODMotionModule')


    def forward(self, hod_feat):
        '''
        Args:
        hod_feat: (B, M, T, C), C = num_bins
        Returns:
            (B, T, M, D)

        '''
      ########## self motion delta within a trajectory
        hod_motion_feas = self.ln2(self.fc2(hod_feat)) #  # (B, M, T, D4)
        motion_out_feas = hod_motion_feas.permute(0, 2, 1, 3)  # (B, T, M, D4)

        return motion_out_feas



# ========================================================================================================
#                                        2.  ZhiqiMotionModelling     
# ========================================================================================================


def _masked_diff(x, visibility_mask):
    """Finite difference with visibility-aware masking."""
    if x.shape[1] <= 1:
        return torch.zeros_like(x)
    diff = x[:, 1:] - x[:, :-1]
    valid = (visibility_mask[:, 1:] * visibility_mask[:, :-1]).unsqueeze(-1).to(diff.dtype)
    diff = diff * valid
    zero_pad = torch.zeros_like(diff[:, :1])
    return torch.cat([zero_pad, diff], dim=1)


def _temporal_smooth(x, kernel_size=3):
    """Apply lightweight temporal smoothing along the frame dimension."""
    if kernel_size <= 1 or x.shape[1] <= 1:
        return x
    batch_size, temporal_len, num_points, channels = x.shape
    x = rearrange(x, 'b t n c -> (b n c) 1 t')
    x = F.avg_pool1d(x, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    x = rearrange(x, '(b n c) 1 t -> b t n c', b=batch_size, n=num_points, c=channels)
    return x


# Inner motion modeling module
class DepthAwareInnerMotionModule(nn.Module):
    """Depth-aware inner-trajectory encoding based on trajectory states."""

    def __init__(
        self,
        out_feature_dim=768,
        hidden_dim=128,
        input_dim=13,
        kernel_size=3,
        dropout=0.1,
        smooth_z=True,
    ):
        super().__init__()
        self.smooth_z = smooth_z
        self.hidden_dim = hidden_dim

        self.input_proj = nn.Sequential(OrderedDict([
            ("proj", nn.Linear(input_dim, hidden_dim)),
            ("gelu", QuickGELU()),
            ("norm", LayerNorm(hidden_dim)),
        ]))
        self.temporal_conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size,
                                        padding=kernel_size // 2)
        self.temporal_conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size,
                                        padding=kernel_size // 2)
        self.output_proj = nn.Sequential(OrderedDict([
            ("proj", nn.Linear(hidden_dim, out_feature_dim)),
            ("gelu", QuickGELU()),
            ("norm", LayerNorm(out_feature_dim)),
            ("drop", nn.Dropout(dropout)),
        ]))

    def build_motion_features(self, point_trajs_gt_coord, point_trajs_visibility_mask):
        """Build per-point trajectory state features."""
        coords = point_trajs_gt_coord.float()
        visibility_mask = point_trajs_visibility_mask.float()

        if coords.shape[-1] == 2:
            zeros = torch.zeros_like(coords[..., :1])
            coords = torch.cat([coords, zeros], dim=-1)

        if self.smooth_z and coords.shape[-1] >= 3:
            coords = coords.clone()
            coords[..., 2:3] = _temporal_smooth(coords[..., 2:3], kernel_size=3)

        velocity = _masked_diff(coords, visibility_mask)
        acceleration = _masked_diff(velocity, visibility_mask)
        speed_xy = torch.norm(velocity[..., :2], dim=-1, keepdim=True)
        speed_3d = torch.norm(velocity, dim=-1, keepdim=True)
        delta_z = velocity[..., 2:3]
        visibility_feat = visibility_mask.unsqueeze(-1)

        return torch.cat(
            [coords, velocity, acceleration, speed_xy, speed_3d, delta_z, visibility_feat],
            dim=-1
        )

    def forward(self, point_trajs_gt_coord, point_trajs_visibility_mask):
        """Encode per-point 3D motion states."""
        batch_size, temporal_len, num_points, _ = point_trajs_gt_coord.shape
        motion_feat = self.build_motion_features(point_trajs_gt_coord, point_trajs_visibility_mask)
        motion_feat = self.input_proj(motion_feat)
        motion_feat = rearrange(motion_feat, 'b t n d -> (b n) d t')
        residual = motion_feat
        motion_feat = self.temporal_conv1(motion_feat)
        motion_feat = F.gelu(motion_feat)
        motion_feat = self.temporal_conv2(motion_feat)
        motion_feat = F.gelu(motion_feat)
        motion_feat = motion_feat + residual
        motion_feat = rearrange(motion_feat, '(b n) d t -> b t n d',
                                b=batch_size, n=num_points, t=temporal_len)
        return self.output_proj(motion_feat)



# Inter(cross) motion modeling module
class DepthAwareInterMotionModule(nn.Module):
    """Depth-aware inter-trajectory relation encoding over local neighbors."""

    def __init__(
        self,
        out_feature_dim=768,
        node_feature_dim=768,
        edge_hidden_dim=128,
        edge_input_dim=12,
        k_neighbors=8,
        dropout=0.1,
    ):
        super().__init__()
        self.k_neighbors = k_neighbors
        self.node_feature_dim = node_feature_dim

        self.node_fallback_proj = nn.Sequential(OrderedDict([
            ("proj", nn.Linear(6, node_feature_dim)),
            ("gelu", QuickGELU()),
            ("norm", LayerNorm(node_feature_dim)),
        ]))
        self.edge_mlp = nn.Sequential(OrderedDict([
            ("fc1", nn.Linear(edge_input_dim, edge_hidden_dim)),
            ("gelu1", QuickGELU()),
            ("norm1", LayerNorm(edge_hidden_dim)),
            ("fc2", nn.Linear(edge_hidden_dim, edge_hidden_dim)),
            ("gelu2", QuickGELU()),
        ]))
        self.attn_score = nn.Sequential(OrderedDict([
            ("fc1", nn.Linear(node_feature_dim + edge_hidden_dim, edge_hidden_dim)),
            ("gelu", QuickGELU()),
            ("fc2", nn.Linear(edge_hidden_dim, 1)),
        ]))
        self.output_proj = nn.Sequential(OrderedDict([
            ("proj", nn.Linear(edge_hidden_dim, out_feature_dim)),
            ("gelu", QuickGELU()),
            ("norm", LayerNorm(out_feature_dim)),
            ("drop", nn.Dropout(dropout)),
        ]))

    def _compute_knn_indices(self, coords, visibility_mask):
        """Find neighbors using visibility-aware mean point position over time.
        """
        vis = visibility_mask.unsqueeze(-1).float()
        visible_count = vis.sum(dim=1).clamp_min(1.0) 
        center = (coords * vis).sum(dim=1) / visible_count
        invisible_points = (vis.sum(dim=1) == 0).expand_as(center)
        mean_center = coords.mean(dim=1)
        center = torch.where(invisible_points, mean_center, center) 
        num_points = center.shape[1]
        if num_points <= 1:
            return torch.zeros(center.shape[0], num_points, 1, dtype=torch.long, device=center.device)
        k_neighbors = min(self.k_neighbors, num_points - 1)
        pairwise_dist = torch.cdist(center, center) # [B, N, N]
        knn = pairwise_dist.topk(k=k_neighbors + 1, dim=-1, largest=False).indices[..., 1:] # [B, N, K+1]
        return knn # neighbors index

    @staticmethod
    def _gather_neighbors(x, knn_idx):
        """Gather per-point neighbor features.
        """
        batch_size, temporal_len, num_points, channels = x.shape
        num_neighbors = knn_idx.shape[-1]
        idx = knn_idx[:, None, :, :, None].expand(batch_size, temporal_len, num_points, num_neighbors, channels)
        expanded = x[:, :, None, :, :].expand(batch_size, temporal_len, num_points, num_points, channels)
        return torch.gather(expanded, 3, idx) # [B, T, N, K, C]

    def forward(self, point_trajs_gt_coord, point_trajs_visibility_mask, node_feat=None):
        """Encode local depth-aware point relations."""
        coords = point_trajs_gt_coord.float()
        visibility_mask = point_trajs_visibility_mask.float()
        if coords.shape[-1] == 2:
            zeros = torch.zeros_like(coords[..., :1])
            coords = torch.cat([coords, zeros], dim=-1)

        velocity = _masked_diff(coords, visibility_mask)
        knn_idx = self._compute_knn_indices(coords, visibility_mask)
        num_neighbors = knn_idx.shape[-1]

        nbr_coords = self._gather_neighbors(coords, knn_idx)
        nbr_velocity = self._gather_neighbors(velocity, knn_idx)
        nbr_visibility = self._gather_neighbors(visibility_mask.unsqueeze(-1), knn_idx).squeeze(-1)

        center_coords = coords.unsqueeze(3)
        center_velocity = velocity.unsqueeze(3)
        center_visibility = visibility_mask.unsqueeze(-1).unsqueeze(3)

        rel_pos = nbr_coords - center_coords 
        rel_vel = nbr_velocity - center_velocity 
        dist_xy = torch.norm(rel_pos[..., :2], dim=-1, keepdim=True) 
        dist_3d = torch.norm(rel_pos, dim=-1, keepdim=True) 
        delta_dist_3d = torch.zeros_like(dist_3d) 
        if dist_3d.shape[1] > 1:
            delta_dist_3d[:, 1:] = dist_3d[:, 1:] - dist_3d[:, :-1] 
        delta_z = rel_pos[..., 2:3] 
        depth_order = torch.sign(delta_z) 
        pair_visibility = center_visibility * nbr_visibility.unsqueeze(-1) 
        edge_feat = torch.cat(
            [rel_pos, rel_vel, dist_xy, dist_3d, delta_dist_3d, delta_z, depth_order, pair_visibility],
            dim=-1,
        )
        edge_feat = self.edge_mlp(edge_feat)

        if node_feat is None:
            node_feat = self.node_fallback_proj(torch.cat([coords, velocity], dim=-1))

        center_node = node_feat.unsqueeze(3).expand(-1, -1, -1, num_neighbors, -1)
        attn_input = torch.cat([center_node, edge_feat], dim=-1)
        attn = self.attn_score(attn_input).squeeze(-1)

        invalid_mask = pair_visibility.squeeze(-1) < 0.5
        attn = attn.masked_fill(invalid_mask, -1e4)
        attn = torch.softmax(attn, dim=-1)
        attn = attn * (~invalid_mask).float()
        attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-6)

        relation_feat = (attn.unsqueeze(-1) * edge_feat).sum(dim=3)
        return self.output_proj(relation_feat)







