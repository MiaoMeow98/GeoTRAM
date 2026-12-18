"""Kinetics400 dataset"""

import os
import pandas as pd
import geotram.utils.logging as logging
from .base_ds import BaseDataset
from .build import DATASET_REGISTRY

logger = logging.get_logger(__name__)


def _resolve_kinetics_video_path(data_root, row):
    """Pick the first existing relative path for a Kinetics clip."""
    split = row["split"]
    og_split = row.get("og_split", split)
    label = row.get("label_name", "")
    vid_name = row["vid_name"]
    vid_base = row.get("vid_base_path", "")

    candidates = [
        vid_base,
        f"{split}/{label}/{vid_name}",
        f"{og_split}/{label}/{vid_name}",
        f"{split}/{vid_name}",
        f"{og_split}/{vid_name}",
        f"train/{label}/{vid_name}",
        f"val/{label}/{vid_name}",
        f"test/{label}/{vid_name}",
    ]
    seen = set()
    for rel in candidates:
        rel = str(rel).strip()
        if not rel or rel in seen:
            continue
        seen.add(rel)
        full = os.path.join(data_root, rel)
        if os.path.isfile(full):
            return full
    return os.path.join(data_root, vid_base)


@DATASET_REGISTRY.register()
class K400(BaseDataset):
    """Kinetics400 dataset"""
    def __init__(self, cfg, mode):
        super(K400, self).__init__(cfg, mode)
    def _construct_loader(self):
        """Construct the video loader.
        """

        self.data_root = self.cfg.DATA.PATH_TO_DATA_DIR
        csv_name_to_use = 'kinetics100.csv'
        self.dataset_csv_path = os.path.join(self.splits_root, csv_name_to_use)
        self.dataset_df = pd.read_csv(self.dataset_csv_path)
        self.dataset_df['video_path'] = self.dataset_df.apply(
            lambda row: _resolve_kinetics_video_path(self.data_root, row),
            axis=1,
        )
        missing = (~self.dataset_df['video_path'].apply(os.path.isfile)).sum()
        if missing:
            logger.warning(
                "K400: %d / %d videos not found on disk after path resolution.",
                missing,
                len(self.dataset_df),
            )
        #video name might contain time info, so we only keep the first 11 characters
        # corresponding to the youtube id
        self.dataset_df['video_name'] = self.dataset_df['video_path'].apply(
                                lambda x: os.path.basename(x).split('.')[0][:11])
        self.dataset_df['feat_base_name'] = self.dataset_df['video_name'].apply(
                                lambda x: x + '.pkl')
        self.dataset_df['feat_path'] = self.dataset_df['feat_base_name'].apply(
                                lambda x: os.path.join(self.base_feature_path, x))
        valid = self.dataset_df['video_path'].apply(os.path.isfile) & self.dataset_df[
            'feat_path'
        ].apply(os.path.isfile)
        dropped = (~valid).sum()
        if dropped:
            logger.warning(
                "K400: dropping %d / %d clips with missing video or feat pkl.",
                dropped,
                len(self.dataset_df),
            )
            self.dataset_df = self.dataset_df[valid].reset_index(drop=True)
        self.split_df = self.dataset_df[
                            self.dataset_df['split'] == self.mode].reset_index(drop=True)
        self._path_to_videos = []
        self.split_df['feat_path'] = self.split_df['feat_base_name'].apply(
                                lambda x: os.path.join(self.base_feature_path, x))
        self._make_final_lists()
