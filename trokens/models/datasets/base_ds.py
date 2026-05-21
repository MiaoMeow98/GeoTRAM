#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# pylint: disable=no-member,bare-except
"""Base dataset class for all datasets."""
import os
import random
import pickle
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from torchvision import transforms
from einops import rearrange
import pandas as pd
import trokens.utils.logging as logging

from .build import DATASET_REGISTRY

from . import utils

from .point_sampler import point_sampler, get_point_query_mask, temp_seed
from . import autoaugment
from .hod import get_orientation_hist, compute_temporal_pyramid
from trokens.utils.depth_utils import sample_depth_at_tracks

logger = logging.get_logger(__name__)


@DATASET_REGISTRY.register()
class BaseDataset(torch.utils.data.Dataset):
    """
    Something-Something v2 (SSV2) video loader. Construct the SSV2 video loader,
    then sample clips from the videos. For training and validation, a single
    clip is randomly sampled from every video with random cropping, scaling, and
    flipping. For testing, multiple clips are uniformaly sampled from every
    video with uniform cropping. For uniform cropping, we take the left, center,
    and right crop if the width is larger than height, or take top, center, and
    bottom crop if the height is larger than the width.
    """

    def __init__(self, cfg, mode, num_retries=10, sure=False):
        """
        Load Something-Something V2 data (frame paths, labels, etc. ) to a given
        Dataset object. The dataset could be downloaded from Something-Something
        official website (https://20bn.com/datasets/something-something).
        Please see datasets/DATASET.md for more information about the data format.
        Args:
            cfg (CfgNode): configs.
            mode (string): Options includes `train`, `val`, or `test` mode.
                For the train and val mode, the data loader will take data
                from the train or val set, and sample one clip per video.
                For the test mode, the data loader will take data from test set,
                and sample multiple clips per video.
            num_retries (int): number of retries for reading frames from disk.
        """

        self.cfg = cfg
        self.mode = mode
        self.use_depth = cfg.MODEL.USE_DEPTH
        self.use_precomputed_depth = cfg.MODEL.USE_PRECOMPUTED_DEPTH
        self.point_dim = cfg.POINT_INFO.POINT_DIM
        
        self._video_meta = {}
        self._num_retries = num_retries
        # For training or validation mode, one single clip is sampled from every
        # video. For testing, NUM_ENSEMBLE_VIEWS clips are sampled from every
        # video. For every clip, NUM_SPATIAL_CROPS is cropped spatially from
        # the frames.
        self._num_clips = 1

        logger.info("Constructing %s dataset...", mode)
        self.sure = sure
        self.splits_root = os.path.join(self.cfg.DATA.PATH_TO_TROKEN_PT_DATA,
                                        "few_shot_info")
        dataset_name = self.cfg.TRAIN.DATASET.lower()
        self.base_feature_path = os.path.join(
            self.cfg.DATA.PATH_TO_TROKEN_PT_DATA,
            self.cfg.POINT_INFO.NAME,
            dataset_name,
            "feat_dump"
        )
        self._construct_loader()

        self.aug = False
        self.rand_erase = False
        if self.mode == "train" and self.cfg.AUG.ENABLE:
            self.aug = True
            if self.cfg.AUG.RE_PROB > 0:
                self.rand_erase = True
        if self.cfg.MODEL.FEAT_EXTRACTOR in ['dino', 'resnet', 'vit', 'conv']:
            self.data_mean = [ 0.48145466, 0.4578275, 0.40821073]
            self.data_std = [0.26862954, 0.26130258, 0.27577711]
            self.data_transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                        transforms.Normalize(
                    mean=self.data_mean, std=self.data_std) ])
        else:
            raise NotImplementedError('Model not supported')

        self.depth_manifest = None
        self.depth_pkl_map = {}
        # if self.use_depth:
        #     self._load_depth_manifest()
        #     if self.depth_manifest is None:
        #         logger.warning("USE_DEPTH is True but no precomputed depth manifest found. Run precompute_depth_maps.py to generate depths.")
        #         self.depth_manifest = None
        #         self.depth_pkl_map = {}
        #         return

    def _construct_loader(self):
        """
        Construct the video loader.
        """
        raise NotImplementedError('BaseDataset is not implemented')

    def _load_depth_manifest(self):
        """ Try to load precomputed depth manifest CSV.
        Looks for depth_precompute_manifest.csv in the precomputed depth directory. The manifest should have columns: 'video', 'depth_pkl', 'status'
        """
        try:
            possible_paths = [
                os.path.join(self.cfg.DATA.PATH_TO_TROKEN_PT_DATA, 'depth_precompute', 'depth_precompute_manifest.csv'),
                os.path.join(self.cfg.DATA.PATH_TO_DATA_DIR, '..', 'depth_precompute', 'depth_precompute_manifest.csv'),
                './depth_precompute/depth_precompute_manifest.csv',
            ]

            manifest_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    manifest_path = path
                    break

            if manifest_path is None:
                logger.info("No depth precompute manifest found. Will use on-the-fly depth computation if available.")
                return

            self.depth_manifest = pd.read_csv(manifest_path)
            successful = self.depth_manifest[self.depth_manifest['status'] == 'success']

            for _, row in successful.iterrows():
                video_name = row['video']
                depth_pkl = row['depth_pkl']
                self.depth_pkl_map[video_name] = depth_pkl

            logger.info(f"Loaded depth manifest with {len(self.depth_pkl_map)} precomputed videos from {manifest_path}")

        except Exception as e:
            logger.warning(f"Failed to load depth manifest: {e}. Will use on-the-fly computation.")
            self.depth_manifest = None
            self.depth_pkl_map = {}
            
    def get_seq_frames(self, video_length):
        """
        Given the video index, return the list of sampled frame indexes.
        Args:
            index (int): the video index.
        Returns:
            seq (list): the indexes of frames of sampled from the video.
        """
        num_frames = self.cfg.DATA.NUM_FRAMES

        seg_size = float(video_length) / num_frames
        seq = []
        for i in range(num_frames):
            start = int(np.round(seg_size * i))
            end = int(np.round(seg_size * (i + 1))) - 1
            if start >= end:
                end = start + 1
            if self.mode == "train":
                sampled_frame = random.randint(start, end)
                sampled_frame = min(sampled_frame, video_length - 1)
                seq.append(sampled_frame)
            else:
                seq.append((start + end) // 2)

        return seq


    def __getitem__(self, index, unsure=True):
        """
        Given the video index, return the list of frames, label, and video
        index if the video frames can be fetched.
        Args:
            index (int): the video index provided by the pytorch sampler.
        Returns:
            frames (tensor): the frames of sampled from the video. The dimension
                is `channel` x `num frames` x `height` x `width`.
            label (int): the label of the current video.
            index (int): the index of the video.
        """
        if self.cfg.TASK == 'few_shot':
            index, batch_label, sample_type = index
        else:
            sample_type = ''
            batch_label = 0
        vid_id = index // self._num_clips
        feat_path = self._feat_paths[index]
        pt_dict = pickle.load(open(feat_path, 'rb'))
        pred_tracks = pt_dict['pred_tracks'].squeeze(0)
        pred_visibility = pt_dict['pred_visibility'].squeeze(0)
        if 'per_point_queries' in pt_dict:
            per_point_queries = pt_dict['per_point_queries']
        else:
            per_point_queries = torch.zeros(pred_tracks.shape[1], dtype=torch.int64)

        # Selecting the frames for the current clip, currently only supports uniform sampling
        index_select = np.linspace(0, pred_tracks.shape[0] - 1,
                                    self.cfg.DATA.NUM_FRAMES).astype(int)

        metadata = {}

        video = utils.read_video(self._path_to_videos[index],
                                    total_frames=pred_tracks.shape[0],
                                    indices_to_take=index_select)

        if self.cfg.DATA.USE_RAND_AUGMENT and self.mode in ["train"]:
            # Transform to PIL Image
            frames = [transforms.ToPILImage()(frame) for frame in video]
            # Perform RandAugment
            auto_augment_desc = "rand-m20-mstd0.5-inc1"
            aa_params = dict(
                img_mean=tuple([min(255, round(255 * x)) for x in self.data_mean]),
            )
            seed = random.randint(0, 100000000)

            frames = [ autoaugment.rand_augment_transform(
                auto_augment_desc, aa_params, seed)(frame) for frame in frames]
            # To Tensor: T H W C
            frames = [np.array(frame) for frame in frames]
            video = np.stack(frames)

        video = torch.from_numpy(video)
        video = video.permute(0, 3, 1, 2) / 255 # [T, C, H, W]

        max_y, max_x = video.shape[-2:]
        # Transforming input video frames with corresponding transformations
        video = self.data_transform(video)

        num_points = pred_tracks.shape[1]
        need_depth_features = self.use_precomputed_depth or self.cfg.POINT_INFO.POINT_DIM == 3
        need_depth_maps = self.use_precomputed_depth and self.use_depth
        has_depth_features = False
        has_depth_maps = False
        depth_features = None
        depth_maps = None

        def _sample_depth_features(curr_depth_maps):
            pred_tracks_norm = pred_tracks.clone().float()
            pred_tracks_norm[..., 0] = (
                pred_tracks_norm[..., 0] / max(max_x - 1, 1)
            ) * 2.0 - 1.0
            pred_tracks_norm[..., 1] = (
                pred_tracks_norm[..., 1] / max(max_y - 1, 1)
            ) * 2.0 - 1.0

            if isinstance(curr_depth_maps, torch.Tensor):
                curr_depth_maps = curr_depth_maps.numpy()

            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            return sample_depth_at_tracks(
                curr_depth_maps,
                pred_tracks_norm.numpy(),
                pred_visibility.numpy(),
                device=device
            )  # [T, N, 1]

        if self.use_precomputed_depth and need_depth_features and 'depth_features' in pt_dict:
            depth_features = pt_dict['depth_features'].squeeze(0).float()  # [T, N, 1]
            has_depth_features = True

        if self.use_precomputed_depth and need_depth_maps and 'depth_maps' in pt_dict:
            depth_maps = pt_dict['depth_maps'].squeeze(0).float()  # [T, H, W]
            has_depth_maps = True

        if self.use_precomputed_depth and need_depth_features and not has_depth_features and 'depth_maps' in pt_dict:
            depth_features = _sample_depth_features(pt_dict['depth_maps'].squeeze(0))
            has_depth_features = True

        if self.use_precomputed_depth and (
            (need_depth_features and not has_depth_features) or
            (need_depth_maps and not has_depth_maps)
        ):
            logger.warning(
                "Precomputed depth requested but missing from point-tracking pickle: %s",
                feat_path,
            )
            
        if ((num_points > self.cfg.POINT_INFO.NUM_POINTS_TO_SAMPLE) or
            (self.cfg.POINT_INFO.PT_FIX_SAMPLING_TRAIN) or
            (self.cfg.POINT_INFO.PT_FIX_SAMPLING_TEST)):

            assert self.cfg.POINT_INFO.SAMPLING_TYPE != 'None'

            filtered_points, _ = point_sampler(
                self.cfg, pt_dict, pred_tracks.clone(),
                pred_visibility.clone(),
                points_to_sample=self.cfg.POINT_INFO.NUM_POINTS_TO_SAMPLE,
                sampling_type=self.cfg.POINT_INFO.SAMPLING_TYPE,
                index_select=index_select,
                split=self.mode,
                index_seed=index
            )

            pred_tracks_to_take = pred_tracks[:, filtered_points]
            pred_visibility_to_take = pred_visibility[:, filtered_points]
            per_point_queries_to_take = per_point_queries[filtered_points]
            if has_depth_features:
                depth_features_to_take = depth_features[:, filtered_points]
        else:
            pred_tracks_to_take = pred_tracks
            pred_visibility_to_take = pred_visibility
            per_point_queries_to_take = per_point_queries
            filtered_points = np.ones(num_points, dtype=bool)
            if has_depth_features:
                depth_features_to_take = depth_features

        if pred_tracks_to_take.shape[1] == self.cfg.POINT_INFO.NUM_POINTS_TO_SAMPLE:
            pred_tracks = pred_tracks_to_take
            pred_visibility = pred_visibility_to_take
            per_point_queries = per_point_queries_to_take
            if has_depth_features:
                depth_features = depth_features_to_take
        else:
            # Randomly sample points from the original points if not enough points are present
            all_indices = np.argwhere(filtered_points)[:,0]
            points_missing = self.cfg.POINT_INFO.NUM_POINTS_TO_SAMPLE - pred_tracks_to_take.shape[1]
            # randomly sample points from the original points
            set_seed = vid_id if self.mode == 'test' else None
            with temp_seed(set_seed):
                try:
                    random_indices = np.random.choice(all_indices, points_missing, replace=False)
                except:
                    random_indices = np.random.choice(all_indices, points_missing, replace=True)
            pred_tracks = torch.cat([pred_tracks_to_take, pred_tracks[:, random_indices]], dim=1)
            pred_visibility = torch.cat([pred_visibility_to_take,
                                        pred_visibility[:, random_indices]],
                                        dim=1)
            per_point_queries = np.concatenate([per_point_queries_to_take,
                                                per_point_queries[random_indices]])
            if has_depth_features:
                depth_features = torch.cat([depth_features_to_take, depth_features[:, random_indices]], dim=1)

        pt_query_mask = torch.ones_like(pred_visibility, dtype=torch.bool)

        if self.cfg.POINT_INFO.USE_PT_QUERY_MASK:
            pt_query_mask = get_point_query_mask(per_point_queries, pt_query_mask)

        # Normalizing the points between -1 and 1

        # Match the align_corners=True normalization used elsewhere so the
        # right/bottom-most valid pixel maps exactly to 1 instead of drifting above it.
        div_factor = torch.tensor([max(max_x - 1, 1), max(max_y - 1, 1)]).view(1, 1, 2)
        pred_tracks = pred_tracks / div_factor
        pred_tracks = (pred_tracks - 0.5)/ 0.5
        # Selecting the points for the current clip
        pt_to_take = pred_tracks[index_select].float()
        pred_visibility = pred_visibility[index_select]
        pt_query_mask = pt_query_mask[index_select]
        
        # Select depth features for the current clip if available
        if has_depth_features:
            depth_features_to_use = depth_features[index_select]  # (T, N, 1)
            metadata['depth_features'] = depth_features_to_use
        if has_depth_maps:
            dm = depth_maps[index_select].float()  # [T, H, W]
            target_h, target_w = video.shape[-2], video.shape[-1]
            if dm.shape[-2] != target_h or dm.shape[-1] != target_w:
                dm = F.interpolate(
                    dm.unsqueeze(1),  # [T, 1, H, W]
                    size=(target_h, target_w),
                    mode='bilinear',
                    align_corners=True,
                ).squeeze(1)  # [T, target_h, target_w]
            metadata['depth_maps'] = dm

        use_legacy_hod_feat = (
            self.cfg.POINT_INFO.HOD.GET_FEAT and
            (
                not self.cfg.MODEL.MOTION_MODULE.USE_INNER_MOTION_MODULE
                or self.cfg.MODEL.MOTION_MODULE.INNER_MODULE_TYPE == 'hod'
            )
        )

        if use_legacy_hod_feat:
            if (self.cfg.POINT_INFO.HOD.TEMPORAL_PYRAMID or
                self.cfg.POINT_INFO.HOD.PRESERVE_TEMPORAL):
                preserve_temporal = True
            else:
                preserve_temporal = False
            pt_for_hod = rearrange(pt_to_take.numpy(), 't n d -> n t d')  # [N, T, 2]

            # Add depth as 3rd channel (z) if available
            if has_depth_features:
                depth_for_hod = rearrange(depth_features_to_use.numpy(), 't n c -> n t c')  # [N, T, 1]
                depth_for_hod = 2.0 * depth_for_hod - 1.0  # remap [0,1] → [-1,1] to match xy range
                pt_for_hod = np.concatenate([pt_for_hod, depth_for_hod], axis=2)  # [N, T, 3]
            
            if self.point_dim == 3 and not has_depth_features:
                # Depth not available (on-the-fly depth mode)
                N, T = pt_for_hod.shape[:2]
                num_bins = self.cfg.POINT_INFO.HOD.NUM_BINS
                hist_type = self.cfg.POINT_INFO.HOD_ORIENTATION_HIST_TYPE
                if hist_type == '3d_interplane':
                    hod_dim = num_bins * 3
                elif hist_type == '3d_spherical':
                    hod_dim = num_bins * num_bins
                elif hist_type == '3d_spatio_temporal':
                    hod_dim = num_bins * num_bins * 2
                else:
                    hod_dim = num_bins
                if preserve_temporal:
                    hod_feat = torch.zeros(N, T, hod_dim)
                else:
                    hod_feat = torch.zeros(N, hod_dim)
                metadata['hod_needs_depth_recompute'] = True
            else:
                z_scale = 1.0 # could be a scale factor for depth motion; although depth is normalized per video, the resulting dz may still have a different magnitude compared to dx,dy in HoD computation
                hod_feat = torch.tensor(
                    get_orientation_hist(
                        pt_for_hod,
                        self.cfg.POINT_INFO.HOD.NUM_BINS,
                        preserve_temporal=preserve_temporal,
                        orientation_hist_type=self.cfg.POINT_INFO.HOD_ORIENTATION_HIST_TYPE,
                        z_scale=z_scale
                    )
                )
            if self.cfg.POINT_INFO.HOD.TEMPORAL_PYRAMID:
                hod_feat = compute_temporal_pyramid(
                    hod_feat, self.cfg.POINT_INFO.HOD.TEMPORAL_PYRAMID_LEVELS)
            if (not self.cfg.POINT_INFO.HOD.PRESERVE_TEMPORAL or
                self.cfg.POINT_INFO.HOD.TEMPORAL_PYRAMID):
                # broadcast the hod_feat to the temporal dimension
                hod_feat = hod_feat.unsqueeze(1).repeat(1, self.cfg.DATA.NUM_FRAMES, 1)
            metadata['hod_feat'] = hod_feat

        metadata['pred_tracks'] = pt_to_take
        metadata['pred_visibility'] = pred_visibility
        metadata['pred_query_mask'] = pt_query_mask

        metadata['video_name'] = self._video_names[index]
        metadata['batch_label'] = batch_label
        metadata['sample_type'] = sample_type


        if self.cfg.DATA.BOTH_DIRECTION:
            if 'reverse' in self._feat_paths[index]:
                metadata['reverse'] = True
            else:
                metadata['reverse'] = False

        label = self._labels[index]
        vid_id = self.dict_vid_id[index // self._num_clips]
        # print("metadata keys: ", metadata.keys())

        return video, label, vid_id, metadata

    def __len__(self):
        """
        Returns:
            (int): the number of videos in the dataset.
        """
        return self.num_videos


    @property
    def num_videos(self):
        """
        Returns:
            (int): the number of videos in the dataset.
        """
        return len(self._path_to_videos)

    def get_frame_path(self, vid_name, frame_idx):
        """
        Load frame
        :param vid_name: video name
        :param frame_idx: index
        :return:
        """
        ppath = os.path.join(os.path.dirname(self.data_root), 'frames',
                                vid_name, f'{frame_idx + 1:04d}.jpg')
        ppath = os.path.join(self.data_root, 'frames', vid_name, f'{frame_idx + 1:04d}.jpg')
        return ppath

    def _frame_to_list_img(self, frames):
        img_list = [
            transforms.ToPILImage()(frames[i]) for i in range(frames.size(0))
        ]
        return img_list

    def _list_img_to_frames(self, img_list):
        img_list = [transforms.ToTensor()(img) for img in img_list]
        return torch.stack(img_list)
    # pylint: disable=no-member,attribute-defined-outside-init
    def _make_final_lists(self):
        self._path_to_videos_singles = self.split_df['video_path'].tolist()
        self._path_to_videos = []
        self._video_names_singles = self.split_df['vid_id'].tolist()
        self._video_names = []

        self._labels_singles = self.split_df['label_id'].tolist()
        self._labels = []
        self._feat_paths_singles = self.split_df['feat_path'].tolist()
        self._feat_paths = []
        self.dict_vid_id_singles = self.split_df['vid_id'].tolist()
        self.dict_vid_id = []
        self.spatial_temporal_index = []
        self._vid_id_to_name = {}
        for index, _ in enumerate(self._path_to_videos_singles):
            for clip_idx in range(self._num_clips):
                self._path_to_videos.append(self._path_to_videos_singles[index])
                self._video_names.append(self._video_names_singles[index])
                self._labels.append(self._labels_singles[index])
                self._feat_paths.append(self._feat_paths_singles[index])
                self.spatial_temporal_index.append(clip_idx)
            self.dict_vid_id.append(index)
            self._vid_id_to_name[index] = self._video_names_singles[index]
