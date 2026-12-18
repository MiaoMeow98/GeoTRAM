"""Data loader."""

import torch

from . import utils
from .build import build_dataset
from .custom_sampler import FewShotEpisodeSampler


def construct_loader(cfg, split, less_iters=False):
    """
    Constructs the few-shot episode data loader for the given dataset.
    Args:
        cfg (CfgNode): configs. Details can be found in
            geotram/config/defaults.py
        split (str): the split of the data loader. Options include `train`,
            `val`, and `test`.
        less_iters (bool): use fewer episodes (for validation during training).
    """
    assert split in ["train", "val", "test"]
    if split in ["train", "val"]:
        dataset_name = cfg.TRAIN.DATASET
    else:
        dataset_name = cfg.TEST.DATASET

    dataset = build_dataset(dataset_name, cfg, split)
    sampler = FewShotEpisodeSampler(dataset, cfg, split, less_iters)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=cfg.DATA_LOADER.NUM_WORKERS,
        pin_memory=cfg.DATA_LOADER.PIN_MEMORY,
        worker_init_fn=utils.loader_worker_init_fn(dataset),
    )
    return loader
