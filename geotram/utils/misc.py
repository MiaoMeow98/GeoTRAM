#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

import math
import numpy as np
import os
from datetime import datetime
import psutil
import torch
from fvcore.nn.activation_count import activation_count
from fvcore.nn.flop_count import flop_count
import time
from torch import nn

import geotram.utils.logging as logging

logger = logging.get_logger(__name__)


def check_nan_losses(loss):
    """
    Determine whether the loss is NaN (not a number).
    Args:
        loss (loss): loss to check whether is NaN.
    """
    if math.isnan(loss):
        raise RuntimeError("ERROR: Got NaN losses {}".format(datetime.now()))


def params_count(model, ignore_bn=False):
    """
    Compute the number of parameters.
    Args:
        model (model): model to count the number of parameters.
    Returns:
        total_params (int): total number of parameters
        trainable_params (int): number of trainable parameters
    """
    if not ignore_bn:
        total_params = np.sum([p.numel() for p in model.parameters()]).item()
        trainable_params = np.sum([p.numel() for p in model.parameters() if p.requires_grad]).item()
        return total_params, trainable_params
    else:
        total_count = 0
        trainable_count = 0
        for m in model.modules():
            if not isinstance(m, nn.BatchNorm3d):
                for p in m.parameters(recurse=False):
                    total_count += p.numel()
                    if p.requires_grad:
                        trainable_count += p.numel()
        return total_count, trainable_count


def gpu_mem_usage():
    """
    Compute the GPU memory usage for the current device (GB).
    """
    if torch.cuda.is_available():
        mem_usage_bytes = torch.cuda.max_memory_allocated()
    else:
        mem_usage_bytes = 0
    return mem_usage_bytes / 1024 ** 3


def cpu_mem_usage():
    """
    Compute the system memory (RAM) usage for the current device (GB).
    Returns:
        usage (float): used memory (GB).
        total (float): total memory (GB).
    """
    vram = psutil.virtual_memory()
    usage = (vram.total - vram.available) / 1024 ** 3
    total = vram.total / 1024 ** 3

    return usage, total


def get_input_for_flop_calc(cfg, loader, batch_size=1, device='cuda', skip_feat_extractor=False):
    video, _, _, metadata = loader.dataset.__getitem__((0,0,0))

    video = video.to(device).unsqueeze(0).repeat(batch_size,1,1,1,1)
    keep_keys = ['pred_tracks', 'pred_visibility', 'pred_query_mask', 'hod_feat',
                 'depth_features', 'depth_maps']
    new_metadata = {}
    for key, value in metadata.items():
        if key in keep_keys:
            if isinstance(value, torch.Tensor):
                new_metadata[key] = torch.stack([metadata[key]]*batch_size, dim=0).to(device)
            else:
                # concert to torch tensor and add batch dimension
                new_metadata[key] = torch.tensor(value).unsqueeze(0).repeat(batch_size,1, 1).to(device)

    input_to_use = {'video': video, 'metadata': new_metadata}
    if skip_feat_extractor:
        input_to_use['skip_feat_extractor'] = True
        input_to_use['skip_depth_extractor'] = True
    return input_to_use


def get_model_stats(model, cfg, mode, loader, skip_feat_extractor=False):
    """
    Compute statistics for the current model given the config.
    Args:
        model (model): model to perform analysis.
        cfg (CfgNode): configs. Details can be found in
            geotram/config/defaults.py
        mode (str): Options include `flop` or `activation`. Compute either flop
            (gflops) or activation count (mega).
        loader (DataLoader): loader to get the input for the model.

    Returns:
        float: the total number of count of the given model.
    """
    assert mode in [
        "flop",
        "activation",
    ], "'{}' not supported for model analysis".format(mode)
    if mode == "flop":
        model_stats_fun = flop_count
    elif mode == "activation":
        model_stats_fun = activation_count

    # Set model to evaluation mode for analysis.
    # Evaluation mode can avoid getting stuck with sync batchnorm.
    model_mode = model.training
    model.eval()
    inputs = get_input_for_flop_calc(cfg, loader, batch_size=1, skip_feat_extractor=skip_feat_extractor)
    count_dict, *_ = model_stats_fun(model, inputs)
    start_time = time.time()
    check = model(inputs)
    end_time = time.time()
    time_taken = end_time - start_time
    count = sum(count_dict.values())
    model.train(model_mode)
    return count, time_taken


def log_model_info(model, cfg, loader):
    """
    Log info, includes number of parameters, gpu usage, gflops and activation count.
        The model info is computed when the model is in validation mode.
    Args:
        model (model): model to log the info.
        cfg (CfgNode): configs. Details can be found in
            geotram/config/defaults.py
        loader (DataLoader): loader to get the input for the model.
    """
    logger.info("Model:\n{}".format(model))
    total_params, trainable_params = params_count(model)
    logger.info("Params: {:,}".format(total_params))
    logger.info("Trainable Params: {:,}".format(trainable_params))
    logger.info("Mem: {:,} MB".format(gpu_mem_usage()))
    try:
        total_flops, time_taken = get_model_stats(model, cfg, "flop", loader)
        logger.info(
            "Flops: {:,} G, Time taken: {:0.2f}s".format(
                total_flops, time_taken
            )
        )
    except RuntimeError as e:
        logger.warning("FLOPs counting failed (JIT tracing incompatible with model ops): {}".format(e))
        total_flops, time_taken = 0, 0
    try:
        flop_skip_feat_extractor, time_taken_skip_feat_extractor = get_model_stats(
            model, cfg, "flop", loader, skip_feat_extractor=True)
        logger.info(
            "Flops (skip feat extractor): {:,} G, Time taken: {:0.5f}s".format(
                flop_skip_feat_extractor, time_taken_skip_feat_extractor
        ))
    except RuntimeError as e:
        logger.warning("FLOPs counting (skip feat extractor) failed: {}".format(e))
        flop_skip_feat_extractor, time_taken_skip_feat_extractor = 0, 0

    try:
        logger.info(
            "Activations: {:,} M".format(
                get_model_stats(model, cfg, "activation", loader)[0]
            )
        )
    except RuntimeError as e:
        logger.warning("Activation counting failed: {}".format(e))
    logger.info("nvidia-smi")
    os.system("nvidia-smi")
    return_dict = {
        'total_flops': total_flops,
        'flops_no_feat_extractor': flop_skip_feat_extractor,
        'total_params': total_params,
        'trainable_params': trainable_params,
    }
    return return_dict


def is_eval_epoch(cfg, cur_epoch, multigrid_schedule):
    """
    Determine if the model should be evaluated at the current epoch.
    Args:
        cfg (CfgNode): configs. Details can be found in
            geotram/config/defaults.py
        cur_epoch (int): current epoch.
        multigrid_schedule (List): schedule for multigrid training.
    """
    if cfg.TRAIN.VAL_ONLY:
        return True
    if cur_epoch + 1 == cfg.SOLVER.MAX_EPOCH:
        return True
    if multigrid_schedule is not None:
        prev_epoch = 0
        for s in multigrid_schedule:
            if cur_epoch < s[-1]:
                period = max(
                    (s[-1] - prev_epoch) // cfg.MULTIGRID.EVAL_FREQ + 1, 1
                )
                return (s[-1] - 1 - cur_epoch) % period == 0
            prev_epoch = s[-1]

    return ((cur_epoch + 1) % cfg.TRAIN.EVAL_PERIOD == 0) or cfg.TRAIN.VAL_ONLY


def launch_job(cfg, init_method, func, daemon=False, new_dist_init=False, args=None, wandb_run=None):
    """
    Run 'func' on one or more GPUs, specified in cfg
    Args:
        cfg (CfgNode): configs. Details can be found in
            geotram/config/defaults.py
        init_method (str): initialization method to launch the job with multiple
            devices.
        func (function): job to run on GPU(s)
        daemon (bool): The spawned processes' daemon flag. If set to True,
            daemonic processes will be created
    """
    return func(cfg=cfg, args=args, wandb_run=wandb_run)


def iter_to_cuda(d):
    iter = []
    if isinstance(d, torch.Tensor):
        return d.cuda(non_blocking=True)
    elif isinstance(d, dict):
        iter = d.items( )
    elif isinstance(d, list):
        iter = enumerate(d)
    for k,v in iter:
        d[k] = iter_to_cuda(v)
    return d


def get_num_classes(cfg):
    if cfg.TRAIN.DATASET == 'epickitchens':
        return {'noun': 300, 'verb': 97}
    else:
        return cfg.MODEL.NUM_CLASSES

